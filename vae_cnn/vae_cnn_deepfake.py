# -------------------------------------------------------------------------------------------------
# Motion Style Transfer ("Deepfake") - Convolutional Variational Beta-Autoencoder
# Shared causal convolutional encoder, one convolutional decoder per dancer.
# Encoding dancer 1 and decoding with decoder 2 re-renders the motion in the style of dancer 2
# (and vice versa).
# Can be trained on 6D joint rotation representations and optionally on the root joint trajectory
# Includes temporal smoothness losses, linear upsampling, dense window overlap at inference
# and an optional Savitzky-Golay output filter to reduce stuttering.
# -------------------------------------------------------------------------------------------------

# -------------------------------------------------------------------------------------------------
# Imports
# -------------------------------------------------------------------------------------------------

import torch
import torch.nn.functional as nnF
from torch.utils.data import Dataset, DataLoader
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

import os, time
import numpy as np
import json
from scipy.signal import savgol_filter
from matplotlib import pyplot as plt

from common import utils
from common import bvh_tools as bvh
from common import fbx_tools as fbx
from common import npz_tools as npz
from common import mocap_tools as mocap
from common.pose_renderer import PoseRenderer

from common.rotation_utils_numpy import RotationUtilsNumpy as rot_np
from common.rotation_utils_torch import RotationUtilsTorch as rot_to

# -------------------------------------------------------------------------------------------------
# Compute Unit
# -------------------------------------------------------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using {device} device")

# -------------------------------------------------------------------------------------------------
# Mocap Settings
# -------------------------------------------------------------------------------------------------

mocap_file_path = "E:/Data/mocap/stocos/Duets/Amsterdam_2024/fbx_50hz/"

# one entry per take: [dancer1_file, dancer2_file]
mocap_files = [
    ["Jason_Take4.fbx", "Sherise_Take4.fbx"],
]
# valid time ranges in seconds per take (shared by both dancers)
mocap_valid_time_ranges = [
    [[9.8, 613.58]],
]
# only used for .npz files: [dancer1_topology, dancer2_topology] per take
mocap_topology_files = [
    [None, None],
]
mocap_pos_scale = 1.0
mocap_fps = 50

mocap_loss_weights_file = None
train_root_trajectory = False

# -------------------------------------------------------------------------------------------------
# Save Paths Settings
# -------------------------------------------------------------------------------------------------

save_path = "results/deepfake_cnn_jason_sherise/"
save_weights_path = os.path.join(save_path, "weights/")
save_history_path = os.path.join(save_path, "history/")
save_anims_path = os.path.join(save_path, "anims/")
save_anim_formats = ["gif", "fbx"]  # "gif", "bvh", "fbx", "npz"

os.makedirs(save_weights_path, exist_ok=True)
os.makedirs(save_history_path, exist_ok=True)
os.makedirs(save_anims_path, exist_ok=True)

# -------------------------------------------------------------------------------------------------
# Model Settings
# -------------------------------------------------------------------------------------------------

vae_latent_dim = 16
vae_conv_channel_counts = [128, 128, 128]
vae_conv_kernel_sizes = [3, 3, 3, 4]
vae_conv_strides = [2, 2, 2, 2]
vae_conv_dilations = [1, 2, 4, 1]
vae_upsample_mode = "linear"     # "nearest" reproduces the previous (blocky) behaviour

# -------------------------------------------------------------------------------------------------
# Training Settings
# -------------------------------------------------------------------------------------------------

mocap_window_length = 64      # must be divisible by the product of the conv strides
mocap_window_offset = 2
test_percentage = 0.1
batch_size = 128
epochs = 200
learning_rate = 1e-3
learning_rate_cycle_decay = 0.5
grad_clip_norm = 1.0

pos_rec_loss_scale = 0.1
rot_rec_loss_scale = 1.0
rot_vel_loss_scale = 0.5      # temporal smoothness of rotations
pos_vel_loss_scale = 0.1      # temporal smoothness of joint positions
traj_loss_scale = 0.1

target_beta = 0.25
target_beta_cycles = 4
target_beta_ratio = 0.5
kl_free_bits = 0.5

save_weights = True
save_weights_interval = 50
load_weights = False
load_weights_file = save_weights_path + "vae_weight_epoch_200.pt"

# -------------------------------------------------------------------------------------------------
# Inference Settings
# -------------------------------------------------------------------------------------------------

inference_window_overlap = 2        # hop between decoded windows (small hop = more cross-fading = smoother)
inference_sample_latent = False     # False: use mu, True: sample z

smooth_output = True                # Savitzky-Golay filter on the generated sequence
smooth_window = 9                   # frames, must be odd
smooth_poly = 3

# -------------------------------------------------------------------------------------------------
# Render Settings
# -------------------------------------------------------------------------------------------------

view_ele = 0.0
view_azi = -90.0
view_line_width = 1.0
view_size = 4.0

# -------------------------------------------------------------------------------------------------
# Load Mocap Data
# -------------------------------------------------------------------------------------------------

bvh_tools = bvh.BVH_Tools()
fbx_tools = fbx.FBX_Tools()
npz_tools = npz.NPZ_Tools()
mocap_tools = mocap.Mocap_Tools()

def load_segments(mocap_file, topology_file, valid_time_ranges):
    mocap_abs_path = os.path.join(mocap_file_path, mocap_file)
    file_ext = os.path.splitext(mocap_file)[1].lower()
    result = []

    if file_ext == ".bvh":
        bvh_data = bvh_tools.load(mocap_abs_path)
        mocap_data_raw = mocap_tools.bvh_to_mocap(bvh_data)
        segments = mocap_tools.resample_euler_mocap_data(mocap_data_raw, mocap_fps, valid_time_ranges)
        for segment in segments:
            segment["motion"]["rot_local"] = mocap_tools.euler_to_quat_bvh(
                segment["motion"]["rot_local_euler"], segment["rot_sequence"])
            result.append(segment)

    elif file_ext == ".fbx":
        fbx_data = fbx_tools.load(mocap_abs_path)
        mocap_data_raw = mocap_tools.fbx_to_mocap(fbx_data)[0]
        segments = mocap_tools.resample_euler_mocap_data(mocap_data_raw, mocap_fps, valid_time_ranges)
        for segment in segments:
            segment["motion"]["rot_local"] = mocap_tools.euler_to_quat(
                segment["motion"]["rot_local_euler"], segment["rot_sequence"])
            result.append(segment)

    elif file_ext == ".npz":
        if topology_file is None:
            raise ValueError(f"NPZ file '{mocap_file}' requires a topology JSON file path in mocap_topology_files")
        npz_data, topo_data = npz_tools.load(mocap_abs_path, topology_file)
        segments = mocap_tools.npz_to_mocap(npz_data, topo_data, mocap_fps)
        for segment in segments:
            result.append(segment)
    else:
        raise ValueError(f"Unsupported mocap format: {mocap_file}")

    return result

if len(mocap_valid_time_ranges) != len(mocap_files) or len(mocap_topology_files) != len(mocap_files):
    raise ValueError("mocap_valid_time_ranges and mocap_topology_files must have the same length as mocap_files")

all_mocap_data_dancer1 = []
all_mocap_data_dancer2 = []

for i, (file_dancer1, file_dancer2) in enumerate(mocap_files):
    print("process file for dancer 1 ", file_dancer1)
    segments_dancer1 = load_segments(file_dancer1, mocap_topology_files[i][0], mocap_valid_time_ranges[i])
    print("process file for dancer 2 ", file_dancer2)
    segments_dancer2 = load_segments(file_dancer2, mocap_topology_files[i][1], mocap_valid_time_ranges[i])

    if len(segments_dancer1) != len(segments_dancer2):
        raise ValueError("Dancer 1 and dancer 2 produced a different number of segments for take " + str(i))

    all_mocap_data_dancer1.extend(segments_dancer1)
    all_mocap_data_dancer2.extend(segments_dancer2)

for mocap_data in all_mocap_data_dancer1 + all_mocap_data_dancer2:
    mocap_data["skeleton"]["offsets"] *= mocap_pos_scale
    mocap_data["motion"]["pos_local"] *= mocap_pos_scale

    if not train_root_trajectory:
        mocap_data["skeleton"]["offsets"][0, 0] = 0.0
        mocap_data["skeleton"]["offsets"][0, 2] = 0.0
        mocap_data["motion"]["pos_local"][:, 0, 0] = 0.0
        mocap_data["motion"]["pos_local"][:, 0, 2] = 0.0

    mocap_data["motion"]["rot_local"] = rot_np.quat_to_r6d(mocap_data["motion"]["rot_local"])

mocap_data_dancer1 = all_mocap_data_dancer1[0]
mocap_data_dancer2 = all_mocap_data_dancer2[0]
joint_count = mocap_data_dancer2["motion"]["rot_local"].shape[1]
if mocap_data_dancer1["motion"]["rot_local"].shape[1] != joint_count:
    raise ValueError("Both dancers must share the same joint count / topology")

joint_dim = 6
pose_dim = joint_count * joint_dim
vae_input_dim = pose_dim + 3 if train_root_trajectory else pose_dim

# each dancer keeps its own bone lengths (offsets); topology is shared
offsets_dancer1 = mocap_data_dancer1["skeleton"]["offsets"].astype(np.float32)
offsets_dancer2 = mocap_data_dancer2["skeleton"]["offsets"].astype(np.float32)
parents = mocap_data_dancer2["skeleton"]["parents"]
children = mocap_data_dancer2["skeleton"]["children"]

if list(mocap_data_dancer1["skeleton"]["parents"]) != list(parents):
    raise ValueError("Both dancers must have the same skeleton hierarchy")

def get_edge_list(children):
    edge_list = []
    for parent_joint_index in range(len(children)):
        for child_joint_index in children[parent_joint_index]:
            edge_list.append([parent_joint_index, child_joint_index])
    return edge_list

edge_list = get_edge_list(children)

# parents are always processed before their children
execution_order = []
_visited = set()

def _visit(jI):
    if jI in _visited: return
    p = parents[jI]
    if p != -1 and p not in _visited:
        _visit(p)
    execution_order.append(jI)
    _visited.add(jI)

for jI in range(joint_count):
    _visit(jI)

if mocap_loss_weights_file is not None:
    with open(mocap_loss_weights_file) as f:
        joint_loss_weights = json.load(f)["joint_loss_weights"]
else:
    joint_loss_weights = [1.0] * joint_count

# -------------------------------------------------------------------------------------------------
# Create Dataset
# -------------------------------------------------------------------------------------------------

def get_pose_sequence(mocap_data):
    pose_sequence = np.reshape(mocap_data["motion"]["rot_local"], (-1, pose_dim))
    if train_root_trajectory:
        root_positions = mocap_data["motion"]["pos_local"][:, 0, :]
        pose_sequence = np.concatenate((root_positions, pose_sequence), axis=1)
    return pose_sequence.astype(np.float32)

X_dancer1 = []
X_dancer2 = []

for mocap_data_d1, mocap_data_d2 in zip(all_mocap_data_dancer1, all_mocap_data_dancer2):
    pose_dancer1 = get_pose_sequence(mocap_data_d1)
    pose_dancer2 = get_pose_sequence(mocap_data_d2)

    frame_count = min(pose_dancer1.shape[0], pose_dancer2.shape[0])
    pose_dancer1 = pose_dancer1[:frame_count]
    pose_dancer2 = pose_dancer2[:frame_count]

    for pI in np.arange(0, frame_count - mocap_window_length + 1, mocap_window_offset):
        X_dancer1.append(pose_dancer1[pI:pI + mocap_window_length])
        X_dancer2.append(pose_dancer2[pI:pI + mocap_window_length])

X_dancer1 = np.array(X_dancer1, dtype=np.float32)
X_dancer2 = np.array(X_dancer2, dtype=np.float32)

# Shared root normalization over both dancers
if train_root_trajectory:
    combined_roots = np.concatenate((X_dancer1[:, :, :3].reshape(-1, 3), X_dancer2[:, :, :3].reshape(-1, 3)), axis=0)
    root_pos_mean = np.mean(combined_roots, axis=0, keepdims=True)
    root_pos_std = np.std(combined_roots, axis=0, keepdims=True)
    root_pos_std[root_pos_std == 0] = 1.0

    X_dancer1[:, :, :3] = (X_dancer1[:, :, :3] - root_pos_mean) / root_pos_std
    X_dancer2[:, :, :3] = (X_dancer2[:, :, :3] - root_pos_mean) / root_pos_std

    root_pos_mean_tensor = torch.from_numpy(root_pos_mean).unsqueeze(0).to(device)
    root_pos_std_tensor = torch.from_numpy(root_pos_std).unsqueeze(0).to(device)

    np.savez(save_path + "root_norm.npz", mean=root_pos_mean.reshape(3), std=root_pos_std.reshape(3),
             mocap_pos_scale=mocap_pos_scale)

X_dancer1 = torch.from_numpy(X_dancer1)
X_dancer2 = torch.from_numpy(X_dancer2)

class DuetDataset(Dataset):
    def __init__(self, dancer1_data, dancer2_data):
        self.dancer1_data = dancer1_data
        self.dancer2_data = dancer2_data
    def __len__(self):
        return self.dancer1_data.shape[0]
    def __getitem__(self, idx):
        return self.dancer1_data[idx, ...], self.dancer2_data[idx, ...]

# Temporal split (the last part of the data is the test set)
total_samples = len(X_dancer1)
test_size = int(test_percentage * total_samples)
train_size = total_samples - test_size

train_dataset = DuetDataset(X_dancer1[:train_size], X_dancer2[:train_size])
test_dataset = DuetDataset(X_dancer1[train_size:], X_dancer2[train_size:])

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# -------------------------------------------------------------------------------------------------
# Create Models
# -------------------------------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=0, dilation=dilation)

    def forward(self, x):
        x_padded = nnF.pad(x, (self.pad, 0), mode='replicate')
        return self.conv(x_padded)

class MotionEncoder(nn.Module):
    def __init__(self, in_channels, latent_channels, channel_counts, kernel_sizes, strides, dilations):
        super().__init__()
        layers = []
        current_channels = in_channels

        for i in range(len(kernel_sizes)):
            out_channels = channel_counts[i] if i < len(channel_counts) else latent_channels * 2
            layers.append(CausalConv1d(current_channels, out_channels, kernel_size=kernel_sizes[i],
                                       stride=strides[i], dilation=dilations[i]))
            if i < len(kernel_sizes) - 1:
                layers.append(nn.GELU())
            current_channels = out_channels

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class MotionDecoder(nn.Module):
    def __init__(self, out_channels, latent_channels, channel_counts, kernel_sizes, strides, dilations, upsample_mode="nearest"):
        super().__init__()
        layers = []
        current_channels = latent_channels

        for i in range(len(kernel_sizes)):
            if strides[i] > 1:
                if upsample_mode == "nearest":
                    layers.append(nn.Upsample(scale_factor=strides[i], mode="nearest"))
                else:
                    layers.append(nn.Upsample(scale_factor=strides[i], mode=upsample_mode, align_corners=False))

            next_channels = channel_counts[i] if i < len(channel_counts) else out_channels
            layers.append(CausalConv1d(current_channels, next_channels, kernel_size=kernel_sizes[i],
                                       stride=1, dilation=dilations[i]))
            if i < len(kernel_sizes) - 1:
                layers.append(nn.GELU())
            current_channels = next_channels

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class DeepfakeMotionVAE(nn.Module):
    # one shared encoder, one decoder per dancer
    def __init__(self, input_dim, latent_dim, conv_channel_counts, conv_kernel_sizes, conv_strides, conv_dilations,
                 upsample_mode="nearest"):
        super().__init__()
        self.input_dim = input_dim
        self.encoder = MotionEncoder(in_channels=input_dim, latent_channels=latent_dim, channel_counts=conv_channel_counts,
                                     kernel_sizes=conv_kernel_sizes, strides=conv_strides, dilations=conv_dilations)

        rev_channels = list(reversed(conv_channel_counts))
        rev_kernels = list(reversed(conv_kernel_sizes))
        rev_strides = list(reversed(conv_strides))
        rev_dilations = list(reversed(conv_dilations))

        self.decoder1 = MotionDecoder(out_channels=input_dim, latent_channels=latent_dim, channel_counts=rev_channels,
                                      kernel_sizes=rev_kernels, strides=rev_strides, dilations=rev_dilations,
                                      upsample_mode=upsample_mode)
        self.decoder2 = MotionDecoder(out_channels=input_dim, latent_channels=latent_dim, channel_counts=rev_channels,
                                      kernel_sizes=rev_kernels, strides=rev_strides, dilations=rev_dilations,
                                      upsample_mode=upsample_mode)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + torch.randn_like(std) * std
        return mu

    def encode(self, x):
        h = self.encoder(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
        return mu, logvar

    def decode(self, z, dancer):
        return self.decoder1(z) if dancer == 1 else self.decoder2(z)

stride_product = int(np.prod(vae_conv_strides))
if mocap_window_length % stride_product != 0:
    raise ValueError(f"mocap_window_length must be divisible by {stride_product}")

vae = DeepfakeMotionVAE(vae_input_dim, vae_latent_dim, vae_conv_channel_counts, vae_conv_kernel_sizes,
                        vae_conv_strides, vae_conv_dilations, upsample_mode=vae_upsample_mode).to(device)

if load_weights:
    vae.load_state_dict(torch.load(load_weights_file, map_location=device))

# shape check
_b1, _b2 = next(iter(train_dataloader))
_x1 = _b1.to(device).permute(0, 2, 1)
_mu, _logvar = vae.encode(_x1)
_rec1 = vae.decode(_mu, 1)
vae_latent_count = _mu.shape[-1]
print(f"input s : {_x1.shape}  mu s : {_mu.shape}  recon s : {_rec1.shape}")

# -------------------------------------------------------------------------------------------------
# Training Losses
# -------------------------------------------------------------------------------------------------

def create_beta_schedule(epochs, target_beta=4.0, cycles=4, ratio=0.5):
    schedule = []
    period = epochs / cycles
    for epoch in range(epochs):
        cycle_step = epoch % period
        phase = cycle_step / period
        beta = target_beta * (phase / ratio) if phase < ratio else target_beta
        schedule.append(beta)
    return schedule

beta_schedule = create_beta_schedule(epochs=epochs, target_beta=target_beta, cycles=target_beta_cycles, ratio=target_beta_ratio)
optimizer = torch.optim.AdamW(vae.parameters(), lr=learning_rate, weight_decay=1e-4)

cycle_length = epochs / target_beta_cycles
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=int(cycle_length), T_mult=1, eta_min=1e-6)

joint_loss_weights_t = torch.tensor(joint_loss_weights, dtype=torch.float32).reshape(1, 1, -1).to(device)
offsets_dancer1_t = torch.tensor(offsets_dancer1).to(device)
offsets_dancer2_t = torch.tensor(offsets_dancer2).to(device)

def kl_loss(mu, logvar, free_bits=0.5):
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    return kl_per_dim.mean()

def forward_kinematics(rotation_matrices, root_positions, offsets_t):
    expanded_offsets = offsets_t.expand(rotation_matrices.shape[0], rotation_matrices.shape[1],
                                        offsets_t.shape[0], offsets_t.shape[1])
    num_joints = offsets_t.shape[0]
    positions_world = [None] * num_joints
    rotations_world = [None] * num_joints

    for jI in execution_order:
        if parents[jI] == -1:
            positions_world[jI] = root_positions
            rotations_world[jI] = rotation_matrices[:, :, jI]
        else:
            parent_idx = parents[jI]
            parent_rot = rotations_world[parent_idx]
            parent_pos = positions_world[parent_idx]

            local_offset_row = expanded_offsets[:, :, jI].unsqueeze(2)
            rotated_offset = torch.matmul(local_offset_row, parent_rot).squeeze(2)
            positions_world[jI] = rotated_offset + parent_pos

            if len(children[jI]) > 0:
                rotations_world[jI] = torch.matmul(rotation_matrices[:, :, jI], parent_rot)
            else:
                rotations_world[jI] = parent_rot

    return torch.stack(positions_world, dim=2)

def split_pose(y):
    # y: (batch, time, dim)
    if train_root_trajectory:
        root = (y[:, :, :3] * root_pos_std_tensor) + root_pos_mean_tensor
        rot = y[:, :, 3:]
    else:
        root = torch.zeros((y.shape[0], y.shape[1], 3), device=y.device)
        rot = y
    return root, rot.reshape(y.shape[0], y.shape[1], joint_count, 6)

def ae_loss(y, yhat, mu, logvar, offsets_t, beta):
    # y, yhat: (batch, time, dim)
    y_root, y_rot_6d = split_pose(y)
    yhat_root, yhat_rot_6d = split_pose(yhat)
    y_mat = rot_to.r6d_to_mat(y_rot_6d)
    yhat_mat = rot_to.r6d_to_mat(yhat_rot_6d)

    y_pos = forward_kinematics(y_mat, y_root, offsets_t)
    yhat_pos = forward_kinematics(yhat_mat, yhat_root, offsets_t)

    pos_loss = torch.mean(torch.norm(y_pos - yhat_pos, dim=3) * joint_loss_weights_t)

    trace = torch.diagonal(torch.matmul(y_mat.transpose(-1, -2), yhat_mat), dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(torch.clamp((trace - 1) / 2, -0.9999, 0.9999))
    rot_loss = torch.mean(angle * joint_loss_weights_t)

    # temporal smoothness: match the frame-to-frame changes of the target
    rot_vel = torch.norm((yhat_mat[:, 1:] - yhat_mat[:, :-1]) - (y_mat[:, 1:] - y_mat[:, :-1]), dim=(3, 4))
    pos_vel = torch.norm((yhat_pos[:, 1:] - yhat_pos[:, :-1]) - (y_pos[:, 1:] - y_pos[:, :-1]), dim=3)
    vel_loss = (torch.mean(rot_vel * joint_loss_weights_t) * rot_vel_loss_scale
                + torch.mean(pos_vel * joint_loss_weights_t) * pos_vel_loss_scale)

    kld_loss = kl_loss(mu, logvar, kl_free_bits)

    total_loss = (pos_loss * pos_rec_loss_scale) + (rot_loss * rot_rec_loss_scale) + vel_loss + (kld_loss * beta)

    if train_root_trajectory:
        traj_mse = torch.mean((y[:, :, :3] - yhat[:, :, :3]) ** 2)
        total_loss = total_loss + (traj_mse * traj_loss_scale)

    return total_loss, pos_loss, rot_loss, vel_loss, kld_loss

def compute_losses(poses1, poses2, beta):
    # poses: (batch, time, dim) -> conv layout (batch, dim, time)
    x1 = poses1.permute(0, 2, 1)
    x2 = poses2.permute(0, 2, 1)

    mu1, logvar1 = vae.encode(x1)
    rec1 = vae.decode(vae.reparameterize(mu1, logvar1), 1).permute(0, 2, 1)
    mu2, logvar2 = vae.encode(x2)
    rec2 = vae.decode(vae.reparameterize(mu2, logvar2), 2).permute(0, 2, 1)

    l1 = ae_loss(poses1, rec1, mu1, logvar1, offsets_dancer1_t, beta)
    l2 = ae_loss(poses2, rec2, mu2, logvar2, offsets_dancer2_t, beta)
    return tuple(a + b for a, b in zip(l1, l2))

def vae_train_step(poses1, poses2, beta):
    vae.train()
    losses = compute_losses(poses1, poses2, beta)
    optimizer.zero_grad()
    losses[0].backward()
    torch.nn.utils.clip_grad_norm_(vae.parameters(), grad_clip_norm)
    optimizer.step()
    return losses

@torch.no_grad()
def vae_test_step(poses1, poses2, beta):
    vae.eval()
    return compute_losses(poses1, poses2, beta)

def train(train_dataloader, test_dataloader, epochs):
    loss_history = {"lr": [], "beta": [], "train": [], "test": [], "pos": [], "rot": [], "vel": [], "kl": []}

    for epoch in range(epochs):
        start = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        current_beta = beta_schedule[epoch] if epoch < len(beta_schedule) else beta_schedule[-1]

        loss_history["lr"].append(current_lr)
        loss_history["beta"].append(current_beta)

        train_losses = []
        for poses1, poses2 in train_dataloader:
            losses = vae_train_step(poses1.to(device), poses2.to(device), current_beta)
            train_losses.append([l.item() for l in losses])
        train_losses = np.mean(np.array(train_losses), axis=0)

        test_losses = []
        for poses1, poses2 in test_dataloader:
            losses = vae_test_step(poses1.to(device), poses2.to(device), current_beta)
            test_losses.append(losses[0].item())
        test_loss = np.mean(np.array(test_losses)) if len(test_losses) > 0 else 0.0

        if epoch % save_weights_interval == 0 and save_weights:
            torch.save(vae.state_dict(), f"{save_weights_path}vae_weight_epoch_{epoch}.pt")

        loss_history["train"].append(train_losses[0])
        loss_history["test"].append(test_loss)
        loss_history["pos"].append(train_losses[1])
        loss_history["rot"].append(train_losses[2])
        loss_history["vel"].append(train_losses[3])
        loss_history["kl"].append(train_losses[4])

        print(f"epoch: {epoch:03d} | train: {train_losses[0]:01.4f} | test: {test_loss:01.4f} | pos: {train_losses[1]:01.4f} | "
              f"rot: {train_losses[2]:01.4f} | vel: {train_losses[3]:01.4f} | kl: {train_losses[4]:01.4f} | time: {(time.time() - start):01.2f}")

        if epoch > 0 and epoch % int(cycle_length) == 0:
            scheduler.base_lrs = [base_lr * learning_rate_cycle_decay for base_lr in scheduler.base_lrs]
        scheduler.step()

    return loss_history

# -------------------------------------------------------------------------------------------------
# Plotting
# -------------------------------------------------------------------------------------------------

def plot_training_history(loss_history, file_name):
    epochs_count = len(loss_history["train"])
    x = np.arange(1, epochs_count + 1)

    fig, axs = plt.subplots(3, 2, figsize=(16, 12))
    fig.suptitle('Deepfake VAE Training History', fontsize=18, y=0.98)

    axs[0, 0].plot(x, loss_history["train"], label='Train Loss', color='#1f77b4', linewidth=2)
    axs[0, 0].plot(x, loss_history["test"], label='Test Loss', color='#ff7f0e', linewidth=2)
    axs[0, 0].set_title('Total Loss')
    axs[0, 0].legend()

    axs[0, 1].plot(x, loss_history["pos"], label='Pos Rec', color='#2ca02c')
    axs[0, 1].plot(x, loss_history["rot"], label='Rot Rec', color='#d62728')
    axs[0, 1].plot(x, loss_history["vel"], label='Smoothness', color='#9467bd')
    axs[0, 1].set_title('Reconstruction Losses')
    axs[0, 1].legend()

    axs[1, 0].plot(x, loss_history["kl"], label='KL Loss', color='#8c564b', linewidth=2)
    axs[1, 0].set_title('KL Divergence')
    axs[1, 0].legend()

    axs[1, 1].plot(x, loss_history["beta"], label='Beta Value', color='#e377c2', linewidth=2)
    axs[1, 1].set_title('Cyclical Beta Schedule')
    axs[1, 1].legend()

    axs[2, 0].plot(x, loss_history["lr"], label='Learning Rate', color='#17becf', linewidth=2)
    axs[2, 0].set_title('Learning Rate')
    axs[2, 0].legend()

    axs[2, 1].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    plt.close()

# -------------------------------------------------------------------------------------------------
# Export Helpers
# -------------------------------------------------------------------------------------------------

poseRenderer = PoseRenderer(edge_list)

def build_dataset(pose_sequence, template):
    # pose_sequence: (frames, vae_input_dim), root trajectory in original (de-normalized) units
    pose_count = pose_sequence.shape[0]
    if train_root_trajectory:
        root_trajectory = pose_sequence[:, :3]
        rot_sequence = pose_sequence[:, 3:]
    else:
        root_trajectory = None
        rot_sequence = pose_sequence

    dataset = {
        "frame_rate": template.get("frame_rate", mocap_fps),
        "rot_sequence": template.get("rot_sequence", [0, 1, 2]),
        "skeleton": template["skeleton"],
        "motion": {}
    }
    pos_local = np.repeat(np.expand_dims(template["skeleton"]["offsets"], axis=0), pose_count, axis=0)
    if root_trajectory is not None:
        pos_local[:, 0, :] = root_trajectory
    dataset["motion"]["pos_local"] = pos_local
    dataset["motion"]["rot_local"] = rot_np.r6d_to_quat(np.reshape(rot_sequence, (pose_count, joint_count, 6)))
    return dataset

def export_sequence_anim(pose_sequence, template, file_name):
    dataset = build_dataset(pose_sequence, template)
    pos_world, _ = mocap_tools.local_to_world(dataset["motion"]["rot_local"], dataset["motion"]["pos_local"], template["skeleton"])

    # Mocap Y-up to Matplotlib Z-up
    theta = np.radians(90.0)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot_x_mat = np.array([[1.0, 0.0, 0.0], [0.0, cos_t, -sin_t], [0.0, sin_t, cos_t]], dtype=np.float32)
    skel_sequence_vis = np.dot(pos_world, rot_x_mat.T)
    skel_sequence_vis[..., 0] *= -1.0

    view_min, view_max = utils.get_equal_mix_max_positions(skel_sequence_vis)
    skel_images = poseRenderer.create_pose_images(skel_sequence_vis, view_min, view_max, view_ele, view_azi,
                                                  view_line_width, view_size, view_size)
    skel_images[0].save(file_name, save_all=True, append_images=skel_images[1:], optimize=False,
                        duration=1000.0 / mocap_fps, loop=0)

def export_sequence_bvh(pose_sequence, template, file_name):
    dataset = build_dataset(pose_sequence, template)
    dataset["motion"]["rot_local_euler"] = mocap_tools.quat_to_euler_bvh(dataset["motion"]["rot_local"], dataset["rot_sequence"])
    bvh_tools.write(mocap_tools.mocap_to_bvh(dataset), file_name)

def export_sequence_fbx(pose_sequence, template, file_name):
    dataset = build_dataset(pose_sequence, template)
    dataset["motion"]["rot_local_euler"] = mocap_tools.quat_to_euler(dataset["motion"]["rot_local"], dataset["rot_sequence"])
    fbx_tools.write(mocap_tools.mocap_to_fbx([dataset]), file_name)

def export_sequence_npz(pose_sequence, template, file_name):
    dataset = build_dataset(pose_sequence, template)
    np.savez_compressed(file_name, **mocap_tools.mocap_to_npz([dataset]))

def export_sequence(pose_sequence, template, base_file_name, formats):
    for fmt in formats:
        if fmt == "gif":
            export_sequence_anim(pose_sequence, template, f"{base_file_name}.gif")
        elif fmt == "bvh":
            export_sequence_bvh(pose_sequence, template, f"{base_file_name}.bvh")
        elif fmt == "fbx":
            export_sequence_fbx(pose_sequence, template, f"{base_file_name}.fbx")
        elif fmt == "npz":
            export_sequence_npz(pose_sequence, template, f"{base_file_name}.npz")

# -------------------------------------------------------------------------------------------------
# Inference
# -------------------------------------------------------------------------------------------------

def extract_pose_sequence(mocap_data, start_pose_index, pose_count):
    return get_pose_sequence(mocap_data)[start_pose_index:start_pose_index + pose_count].copy()

def normalize_root(pose_sequence):
    if train_root_trajectory:
        pose_sequence[:, :3] = (pose_sequence[:, :3] - root_pos_mean) / root_pos_std
    return pose_sequence

def smooth_pose_sequence(pose_sequence):
    # Savitzky-Golay filter followed by re-orthonormalization of the 6D rotations
    n = pose_sequence.shape[0]
    if n <= smooth_window:
        return pose_sequence

    smoothed = savgol_filter(pose_sequence, smooth_window, smooth_poly, axis=0)

    if train_root_trajectory:
        root_part, rot_part = smoothed[:, :3], smoothed[:, 3:]
    else:
        rot_part = smoothed

    rot_mat = rot_to.r6d_to_mat(torch.from_numpy(rot_part.astype(np.float32)).reshape(n, joint_count, 6))
    rot_part = rot_to.mat_to_r6d(rot_mat).reshape(n, -1).numpy()

    if train_root_trajectory:
        return np.concatenate((root_part, rot_part), axis=1).astype(np.float32)
    return rot_part.astype(np.float32)

@torch.no_grad()
def translate_sequence(pose_sequence, target_dancer):
    # pose_sequence: (frames, vae_input_dim) with normalized root.
    # Windows are encoded with the shared encoder, decoded with the target dancer's decoder and
    # cross-faded (rotation matrices are averaged, root trajectory is averaged in normalized space).
    vae.eval()
    pose_count = pose_sequence.shape[0]
    if pose_count < mocap_window_length:
        raise ValueError("Sequence is shorter than the model's window length")

    starts = list(range(0, pose_count - mocap_window_length + 1, inference_window_overlap))
    if starts[-1] != pose_count - mocap_window_length:
        starts.append(pose_count - mocap_window_length)

    windows = np.stack([pose_sequence[s:s + mocap_window_length] for s in starts]).astype(np.float32)

    decoded = []
    for b in range(0, len(windows), batch_size):
        batch = torch.from_numpy(windows[b:b + batch_size]).to(device).permute(0, 2, 1)
        mu, logvar = vae.encode(batch)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if inference_sample_latent else mu
        decoded.append(vae.decode(z, target_dancer).permute(0, 2, 1).cpu())
    decoded = torch.cat(decoded, dim=0)   # (windows, time, dim)

    seq_env = np.hanning(mocap_window_length).astype(np.float32) + 0.01

    mat_accum = np.zeros((pose_count, joint_count, 3, 3), dtype=np.float32)
    weight_accum = np.zeros((pose_count, 1, 1), dtype=np.float32)
    if train_root_trajectory:
        root_accum = np.zeros((pose_count, 3), dtype=np.float32)
        root_weight_accum = np.zeros((pose_count, 1), dtype=np.float32)

    for w_I, start in enumerate(starts):
        excerpt = decoded[w_I]
        if train_root_trajectory:
            root_dec = excerpt[:, :3].numpy()
            excerpt = excerpt[:, 3:]
        matrices = rot_to.r6d_to_mat(excerpt.reshape(-1, joint_count, 6)).numpy()

        sl = slice(start, start + mocap_window_length)
        mat_accum[sl] += matrices * seq_env[:, None, None, None]
        weight_accum[sl] += seq_env[:, None, None]
        if train_root_trajectory:
            root_accum[sl] += root_dec * seq_env[:, None]
            root_weight_accum[sl] += seq_env[:, None]

    weight_accum[weight_accum == 0.0] = 1.0
    avg_matrices = mat_accum / np.expand_dims(weight_accum, axis=-1)

    x_avg = avg_matrices[..., :, 0]
    y_avg = avg_matrices[..., :, 1]
    rot_6d = np.concatenate((x_avg, y_avg), axis=-1).reshape(pose_count, -1)

    if train_root_trajectory:
        root_weight_accum[root_weight_accum == 0.0] = 1.0
        avg_root = root_accum / root_weight_accum
        avg_root = (avg_root * root_pos_std.flatten()) + root_pos_mean.flatten()
        out = np.concatenate((avg_root, rot_6d), axis=1).astype(np.float32)
    else:
        out = rot_6d.astype(np.float32)

    return smooth_pose_sequence(out) if smooth_output else out

def create_translated_sequence(source_data, target_data, target_dancer, start_pose_index, pose_count, base_file_name):
    seq = normalize_root(extract_pose_sequence(source_data, start_pose_index, pose_count))
    gen = translate_sequence(seq, target_dancer)
    export_sequence(gen, target_data, base_file_name, save_anim_formats)

def create_ref_sequence(mocap_data, start_pose_index, pose_count, base_file_name):
    seq = extract_pose_sequence(mocap_data, start_pose_index, pose_count)
    export_sequence(seq, mocap_data, base_file_name, save_anim_formats)

# -------------------------------------------------------------------------------------------------
# Run Training
# -------------------------------------------------------------------------------------------------

if save_weights:
    loss_history = train(train_dataloader, test_dataloader, epochs)
    utils.save_loss_as_csv(loss_history, f"{save_history_path}history_{epochs}.csv")
    plot_training_history(loss_history, f"{save_history_path}history_{epochs}.png")
    torch.save(vae.state_dict(), f"{save_weights_path}vae_weight_epoch_{epochs}.pt")

# -------------------------------------------------------------------------------------------------
# Run Inference and Export
# -------------------------------------------------------------------------------------------------

mocap_index = 0
start_pose_index = 1000
pose_count = 1000

data1 = all_mocap_data_dancer1[mocap_index]
data2 = all_mocap_data_dancer2[mocap_index]
start_pose_index = min(start_pose_index, max(0, len(data2["motion"]["rot_local"]) - pose_count))
tag = f"epoch_{epochs}_start_{start_pose_index}_count_{pose_count}"

create_ref_sequence(data1, start_pose_index, pose_count, f"{save_anims_path}orig_dancer1_{tag}")
create_ref_sequence(data2, start_pose_index, pose_count, f"{save_anims_path}orig_dancer2_{tag}")

# reconstructions and cross-dancer style transfer
create_translated_sequence(data1, data1, 1, start_pose_index, pose_count, f"{save_anims_path}pred_dancer1_to_dancer1_{tag}")
create_translated_sequence(data2, data2, 2, start_pose_index, pose_count, f"{save_anims_path}pred_dancer2_to_dancer2_{tag}")
create_translated_sequence(data1, data2, 2, start_pose_index, pose_count, f"{save_anims_path}pred_dancer1_to_dancer2_{tag}")
create_translated_sequence(data2, data1, 1, start_pose_index, pose_count, f"{save_anims_path}pred_dancer2_to_dancer1_{tag}")