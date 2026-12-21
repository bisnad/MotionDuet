# -------------------------------------------------------------------------------------------------
# Motion Translation Model (Duet) - Training Script
# Leader (dancer 1) -> Follower (dancer 2), Transformer Encoder-Decoder with MDN output head
# Uses 6D joint rotations, optional root trajectory, same loaders/exports as the motion continuation script
# -------------------------------------------------------------------------------------------------

# -------------------------------------------------------------------------------------------------
# Imports
# -------------------------------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as nnF
from torch.utils.data import Dataset, DataLoader

import numpy as np
import math
import time
import json
import os
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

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

# one entry per take: [leader_file, follower_file]
mocap_files = [
    ["Jason_Take3.fbx", "Sherise_Take3.fbx"],
    ["Jason_Take4.fbx", "Sherise_Take4.fbx"],
    ["Jason_Take5.fbx", "Sherise_Take5.fbx"],
]
# valid time ranges in seconds per take (shared by both dancers); old frame ranges / 50
mocap_valid_time_ranges = [
    [[10.0, 600.0]],
    [[9.8, 613.58]],
    [[10.0, 616.0]],
]
# only used for .npz files: [leader_topology, follower_topology] per take
mocap_topology_files = [
    [None, None],
    [None, None],
    [None, None],
]
mocap_pos_scale = 1.0
mocap_fps = 50

mocap_loss_weights_file = None
train_root_trajectory = False

# -------------------------------------------------------------------------------------------------
# Save Paths Settings
# -------------------------------------------------------------------------------------------------

save_path = "results/Jason_Sherise_Takes3-5_translation/"
save_weights_path = save_path + "weights/"
save_history_path = save_path + "history/"
save_anims_path = save_path + "anims/"
save_anim_formats = ["gif", "fbx"]  # "gif", "bvh", "fbx", "npz"

os.makedirs(save_weights_path, exist_ok=True)
os.makedirs(save_history_path, exist_ok=True)
os.makedirs(save_anims_path, exist_ok=True)

# -------------------------------------------------------------------------------------------------
# Model Settings
# -------------------------------------------------------------------------------------------------

mdn_num_mixtures = 20
encoder_layer_count = 3
decoder_layer_count = 3
transformer_head_count = 4
transformer_embed_dim = 256
transformer_ff_dim = 1024
transformer_dropout = 0.1
cross_attn_temperature = 3.0  # >1 biases the follower toward its own history

# -------------------------------------------------------------------------------------------------
# Training Settings
# -------------------------------------------------------------------------------------------------

batch_size = 32
test_percentage = 0.1

seq_input_length = 64    # context window for leader and follower
seq_output_length = 10   # number of free-running steps (non-teacher-forcing mode)
seq_offset = 1

pi_temperature = 1.0
learning_rate = 1e-4
pos_loss_scale = 1.0
rot_loss_scale = 1.0
rot_vel_loss_scale = 0.5
traj_loss_scale = 0.1
nll_loss_scale = 1.0
teacher_forcing_prob = 0.5
model_save_interval = 10

epochs = 200
save_history = True

save_weights = True
load_weights = False
transformer_weights_file = "results/Jason_Sherise_Takes3-5_translation/weights/transformer_weights_epoch_100.pth"

# Inference
smooth_prediction = True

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

all_mocap_data_leader = []
all_mocap_data_follower = []

for i, (file_leader, file_follower) in enumerate(mocap_files):
    print("process leader file ", file_leader)
    segments_leader = load_segments(file_leader, mocap_topology_files[i][0], mocap_valid_time_ranges[i])
    print("process follower file ", file_follower)
    segments_follower = load_segments(file_follower, mocap_topology_files[i][1], mocap_valid_time_ranges[i])

    if len(segments_leader) != len(segments_follower):
        raise ValueError("Leader and follower produced a different number of segments for take " + str(i))

    all_mocap_data_leader.extend(segments_leader)
    all_mocap_data_follower.extend(segments_follower)

for mocap_data in all_mocap_data_leader + all_mocap_data_follower:
    mocap_data["skeleton"]["offsets"] *= mocap_pos_scale
    mocap_data["motion"]["pos_local"] *= mocap_pos_scale

    if not train_root_trajectory:
        mocap_data["skeleton"]["offsets"][0, 0] = 0.0
        mocap_data["skeleton"]["offsets"][0, 2] = 0.0
        mocap_data["motion"]["pos_local"][:, 0, 0] = 0.0
        mocap_data["motion"]["pos_local"][:, 0, 2] = 0.0

    mocap_data["motion"]["rot_local"] = rot_np.quat_to_r6d(mocap_data["motion"]["rot_local"])

# Representative configs
mocap_data_leader = all_mocap_data_leader[0]
mocap_data_follower = all_mocap_data_follower[0]
joint_count = mocap_data_follower["motion"]["rot_local"].shape[1]
if mocap_data_leader["motion"]["rot_local"].shape[1] != joint_count:
    raise ValueError("Leader and follower must share the same joint count / topology")

joint_dim = 6
pose_dim = joint_count * joint_dim
input_dim = pose_dim + 3 if train_root_trajectory else pose_dim

# The loss is computed on the follower, so forward kinematics uses the follower skeleton
offsets = mocap_data_follower["skeleton"]["offsets"].astype(np.float32)
parents = mocap_data_follower["skeleton"]["parents"]
children = mocap_data_follower["skeleton"]["children"]

def get_edge_list(children):
    edge_list = []
    for parent_joint_index in range(len(children)):
        for child_joint_index in children[parent_joint_index]:
            edge_list.append([parent_joint_index, child_joint_index])
    return edge_list

edge_list = get_edge_list(children)

# Safe topological execution order so parents are always processed first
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

# Joint loss weights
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

# one window = seq_input_length context + seq_output_length steps + 1 (for the shifted target)
window_length = seq_input_length + seq_output_length + 1

X_leader = []
X_follower = []

for mocap_data_l, mocap_data_f in zip(all_mocap_data_leader, all_mocap_data_follower):
    pose_leader = get_pose_sequence(mocap_data_l)
    pose_follower = get_pose_sequence(mocap_data_f)

    frame_count = min(pose_leader.shape[0], pose_follower.shape[0])
    pose_leader = pose_leader[:frame_count]
    pose_follower = pose_follower[:frame_count]

    for pI in np.arange(0, frame_count - window_length + 1, seq_offset):
        X_leader.append(pose_leader[pI:pI + window_length])
        X_follower.append(pose_follower[pI:pI + window_length])

X_leader = np.array(X_leader, dtype=np.float32)
X_follower = np.array(X_follower, dtype=np.float32)

# Shared root normalization over both dancers
if train_root_trajectory:
    combined_roots = np.concatenate((X_leader[:, :, :3].reshape(-1, 3), X_follower[:, :, :3].reshape(-1, 3)), axis=0)
    root_pos_mean = np.mean(combined_roots, axis=0, keepdims=True)
    root_pos_std = np.std(combined_roots, axis=0, keepdims=True)
    root_pos_std[root_pos_std == 0] = 1.0

    X_leader[:, :, :3] = (X_leader[:, :, :3] - root_pos_mean) / root_pos_std
    X_follower[:, :, :3] = (X_follower[:, :, :3] - root_pos_mean) / root_pos_std

    np.savez(save_path + "root_norm.npz",
             mean=root_pos_mean.reshape(3), std=root_pos_std.reshape(3),
             mocap_pos_scale=mocap_pos_scale)

    root_pos_mean_tensor = torch.from_numpy(root_pos_mean).unsqueeze(0).to(device)
    root_pos_std_tensor = torch.from_numpy(root_pos_std).unsqueeze(0).to(device)

X_leader = torch.from_numpy(X_leader)
X_follower = torch.from_numpy(X_follower)

class DuetDataset(Dataset):
    def __init__(self, leader, follower):
        self.leader = leader
        self.follower = follower
    def __len__(self):
        return self.leader.shape[0]
    def __getitem__(self, idx):
        return self.leader[idx, ...], self.follower[idx, ...]

# Temporal split (last part of the data is the test set)
total_samples = len(X_leader)
test_size = int(test_percentage * total_samples)
train_size = total_samples - test_size

train_dataset = DuetDataset(X_leader[:train_size], X_follower[:train_size])
test_dataset = DuetDataset(X_leader[train_size:], X_follower[train_size:])

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# -------------------------------------------------------------------------------------------------
# Create Models
# -------------------------------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, dim_model, dropout_p, max_len):
        super().__init__()
        self.dropout = nn.Dropout(dropout_p)
        pos_encoding = torch.zeros(max_len, dim_model)
        positions_list = torch.arange(0, max_len, dtype=torch.float).view(-1, 1)
        division_term = torch.exp(torch.arange(0, dim_model, 2).float() * (-math.log(10000.0)) / dim_model)
        pos_encoding[:, 0::2] = torch.sin(positions_list * division_term)
        pos_encoding[:, 1::2] = torch.cos(positions_list * division_term)
        pos_encoding = pos_encoding.unsqueeze(0)
        self.register_buffer("pos_encoding", pos_encoding)

    def forward(self, token_embedding):
        seq_len = token_embedding.size(1)
        return self.dropout(token_embedding + self.pos_encoding[:, :seq_len, :])

class MDNLayer(nn.Module):
    def __init__(self, hidden_dim, out_dim, num_mixtures=5):
        super().__init__()
        self.num_mixtures = num_mixtures
        self.out_dim = out_dim
        self.pi_head = nn.Linear(hidden_dim, num_mixtures)
        self.mu_head = nn.Linear(hidden_dim, num_mixtures * out_dim)
        self.sigma_head = nn.Linear(hidden_dim, num_mixtures * out_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        log_pi = nnF.log_softmax(self.pi_head(x), dim=-1)
        mu = self.mu_head(x).view(batch_size, seq_len, self.num_mixtures, self.out_dim)
        sigma = self.sigma_head(x).view(batch_size, seq_len, self.num_mixtures, self.out_dim)
        sigma = nnF.elu(sigma) + 1.0 + 1e-6
        return log_pi, mu, sigma

class CustomTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, cross_attn_temp=1.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn_temp = cross_attn_temp

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_is_causal=False, memory_is_causal=False, **kwargs):

        # 1. Masked self attention (follower's own history)
        tgt2 = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = self.norm1(tgt + self.dropout1(tgt2))

        # 2. Cross attention to the leader (temperature trick on the query)
        scaled_query = tgt / self.cross_attn_temp
        tgt2 = self.multihead_attn(scaled_query, memory, memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        # 3. Feed forward
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout3(tgt2))
        return tgt

class TransformerTranslationMDN(nn.Module):
    def __init__(self, motion_dim, embed_dim, num_heads, num_encoder_layers, num_decoder_layers,
                 ff_dim, dropout_p, pos_encoding_max_length, num_mixtures=5, cross_attn_temp=1.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.leader2embed = nn.Linear(motion_dim, embed_dim)
        self.follower2embed = nn.Linear(motion_dim, embed_dim)
        self.positional_encoder = PositionalEncoding(embed_dim, dropout_p, pos_encoding_max_length * 2)

        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
                                                   dropout=dropout_p, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = CustomTransformerDecoderLayer(embed_dim, num_heads, ff_dim, dropout_p, cross_attn_temp)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.mdn = MDNLayer(embed_dim, motion_dim, num_mixtures)

    def forward(self, leader_data, follower_data, return_sequence=False):
        S = leader_data.size(1)
        T = follower_data.size(1)
        src_mask = nn.Transformer.generate_square_subsequent_mask(S, device=leader_data.device)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T, device=follower_data.device)
        # follower step t may only see leader steps <= t (same causality as at inference time)
        memory_mask = nn.Transformer.generate_square_subsequent_mask(T, device=follower_data.device) if S == T else None

        leader_emb = self.positional_encoder(self.leader2embed(leader_data) * math.sqrt(self.embed_dim))
        follower_emb = self.positional_encoder(self.follower2embed(follower_data) * math.sqrt(self.embed_dim))

        memory = self.encoder(leader_emb, mask=src_mask)
        decoder_out = self.decoder(follower_emb, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
        log_pi, mu, sigma = self.mdn(decoder_out)

        if return_sequence:
            return log_pi, mu, sigma
        return log_pi[:, -1:, :], mu[:, -1:, :, :], sigma[:, -1:, :, :]

transformer = TransformerTranslationMDN(
    motion_dim=input_dim,
    embed_dim=transformer_embed_dim,
    num_heads=transformer_head_count,
    num_encoder_layers=encoder_layer_count,
    num_decoder_layers=decoder_layer_count,
    ff_dim=transformer_ff_dim,
    dropout_p=transformer_dropout,
    pos_encoding_max_length=seq_input_length + seq_output_length,
    num_mixtures=mdn_num_mixtures,
    cross_attn_temp=cross_attn_temperature
).to(device)

if load_weights:
    transformer.load_state_dict(torch.load(transformer_weights_file, map_location=device))

# -------------------------------------------------------------------------------------------------
# Training Losses
# -------------------------------------------------------------------------------------------------

optimizer = torch.optim.Adam(transformer.parameters(), lr=learning_rate)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.336)

joint_loss_weights_t = torch.tensor(joint_loss_weights, dtype=torch.float32).reshape(1, 1, -1).to(device)

mdn_loss_weights = []
if train_root_trajectory:
    mdn_loss_weights.extend([1.0, 1.0, 1.0])
for w in joint_loss_weights:
    mdn_loss_weights.extend([w] * 6)
mdn_loss_weights_t = torch.tensor(mdn_loss_weights, dtype=torch.float32).view(1, 1, 1, -1).to(device)

offsets_t = torch.tensor(offsets).to(device)

def forward_kinematics(rotation_matrices, root_positions):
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
    if train_root_trajectory:
        root = (y[:, :, :3] * root_pos_std_tensor) + root_pos_mean_tensor
        rot = y[:, :, 3:]
    else:
        root = torch.zeros((y.shape[0], y.shape[1], 3), device=y.device)
        rot = y
    rot_6d = rot.reshape(y.shape[0], y.shape[1], joint_count, 6)
    return root, rot_6d

def pos_loss(y, yhat):
    y_root, y_rot_6d = split_pose(y)
    yhat_root, yhat_rot_6d = split_pose(yhat)
    y_pos = forward_kinematics(rot_to.r6d_to_mat(y_rot_6d), y_root)
    yhat_pos = forward_kinematics(rot_to.r6d_to_mat(yhat_rot_6d), yhat_root)
    pos_diff = torch.norm(y_pos - yhat_pos, dim=3)
    return torch.mean(pos_diff * joint_loss_weights_t)

def rot_loss(y, yhat):
    if train_root_trajectory:
        y = y[:, :, 3:]
        yhat = yhat[:, :, 3:]
    y_mat = rot_to.r6d_to_mat(y.reshape(y.shape[0], y.shape[1], joint_count, 6))
    yhat_mat = rot_to.r6d_to_mat(yhat.reshape(yhat.shape[0], yhat.shape[1], joint_count, 6))
    trace = torch.diagonal(torch.matmul(y_mat.transpose(-1, -2), yhat_mat), dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(torch.clamp((trace - 1) / 2, -0.9999, 0.9999))
    return torch.mean(angle * joint_loss_weights_t)

def rot_vel_loss(y, yhat):
    if train_root_trajectory:
        y = y[:, :, 3:]
        yhat = yhat[:, :, 3:]
    y_mat = rot_to.r6d_to_mat(y.reshape(y.shape[0], y.shape[1], joint_count, 6))
    yhat_mat = rot_to.r6d_to_mat(yhat.reshape(yhat.shape[0], yhat.shape[1], joint_count, 6))
    y_vel = y_mat[:, 1:] - y_mat[:, :-1]
    yhat_vel = yhat_mat[:, 1:] - yhat_mat[:, :-1]
    vel_diff = torch.norm(y_vel - yhat_vel, dim=(3, 4))
    return torch.mean(vel_diff * joint_loss_weights_t)

def mdn_nll_loss(log_pi, mu, sigma, target):
    target = target.unsqueeze(2)
    var = sigma ** 2
    log_normal = -0.5 * math.log(2 * math.pi) - torch.log(sigma) - 0.5 * ((target - mu) ** 2 / var)
    log_normal = log_normal * mdn_loss_weights_t
    log_normal = torch.sum(log_normal, dim=-1)
    log_mix = log_pi + log_normal
    return -torch.logsumexp(log_mix, dim=-1).mean()

def sample_mdn(log_pi, mu, sigma, gaussian_temp=0.2, pi_temperature=1.5, top_p=0.9):
    batch_size, seq_len, K = log_pi.shape

    pi_probs = nnF.softmax(log_pi / pi_temperature, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(pi_probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = torch.zeros_like(pi_probs, dtype=torch.bool)
        indices_to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
        pi_probs = pi_probs.masked_fill(indices_to_remove, 0.0)
        pi_probs = pi_probs / pi_probs.sum(dim=-1, keepdim=True)

    chosen_idx = torch.multinomial(pi_probs.reshape(-1, K), 1).view(batch_size, seq_len, 1, 1)
    idx_expanded = chosen_idx.expand(batch_size, seq_len, 1, mu.size(-1))

    chosen_mu = torch.gather(mu, 2, idx_expanded).squeeze(2)
    chosen_sigma = torch.gather(sigma, 2, idx_expanded).squeeze(2)

    sampled_pose = chosen_mu + chosen_sigma * torch.randn_like(chosen_mu) * gaussian_temp

    if train_root_trajectory:
        root_pred = sampled_pose[:, :, :3]
        rot_pred = sampled_pose[:, :, 3:]
    else:
        rot_pred = sampled_pose

    rot_mat = rot_to.r6d_to_mat(rot_pred.reshape(batch_size, seq_len, joint_count, 6))
    rot_pred_6d_norm = rot_to.mat_to_r6d(rot_mat).reshape(batch_size, seq_len, -1)

    if train_root_trajectory:
        return torch.cat((root_pred, rot_pred_6d_norm), dim=-1)
    return rot_pred_6d_norm

def loss(log_pi, mu, sigma, target_poses):
    _nll_loss = mdn_nll_loss(log_pi, mu, sigma, target_poses)
    pred_poses = sample_mdn(log_pi, mu, sigma, pi_temperature=pi_temperature)
    _pos_loss = pos_loss(target_poses, pred_poses)
    _rot_loss = rot_loss(target_poses, pred_poses)
    _rot_vel_loss = rot_vel_loss(target_poses, pred_poses)

    _total_loss = (_nll_loss * nll_loss_scale) + (_pos_loss * pos_loss_scale) \
                + (_rot_loss * rot_loss_scale) + (_rot_vel_loss * rot_vel_loss_scale)

    if train_root_trajectory:
        traj_mse = torch.mean((target_poses[:, :, :3] - pred_poses[:, :, :3]) ** 2)
        _total_loss = _total_loss + (traj_mse * traj_loss_scale)

    return _total_loss, _nll_loss, _pos_loss, _rot_loss, _rot_vel_loss

def compute_losses(leader, follower, teacher_forcing):
    L = seq_input_length
    n = seq_output_length

    if teacher_forcing:
        log_pi, mu, sigma = transformer(leader[:, :-1, :], follower[:, :-1, :], return_sequence=True)
        target = follower[:, 1:, :]
    else:
        context_follower = follower[:, :L, :]
        log_pi_list, mu_list, sigma_list = [], [], []

        for i in range(n):
            context_leader = leader[:, i:L + i, :]
            lp, m, s = transformer(context_leader, context_follower, return_sequence=False)
            log_pi_list.append(lp)
            mu_list.append(m)
            sigma_list.append(s)

            pred_pose = sample_mdn(lp, m, s, pi_temperature=pi_temperature).detach()
            context_follower = torch.cat((context_follower[:, 1:, :], pred_pose), dim=1)

        log_pi = torch.cat(log_pi_list, dim=1)
        mu = torch.cat(mu_list, dim=1)
        sigma = torch.cat(sigma_list, dim=1)
        target = follower[:, L:L + n, :]

    return loss(log_pi, mu, sigma, target)

def train_step(leader, follower, teacher_forcing):
    transformer.train()
    losses = compute_losses(leader, follower, teacher_forcing)
    optimizer.zero_grad()
    losses[0].backward()
    optimizer.step()
    return losses

@torch.no_grad()
def test_step(leader, follower, teacher_forcing):
    transformer.eval()
    return compute_losses(leader, follower, teacher_forcing)

def train(train_dataloader, test_dataloader, epochs):
    loss_history = {"train": [], "test": [], "nll": [], "pos": [], "rot": [], "rot_vel": []}

    for epoch in range(epochs):
        start = time.time()
        train_losses = []

        for leader_batch, follower_batch in train_dataloader:
            leader_batch = leader_batch.to(device)
            follower_batch = follower_batch.to(device)
            use_teacher_forcing = np.random.uniform() < teacher_forcing_prob
            losses = train_step(leader_batch, follower_batch, use_teacher_forcing)
            train_losses.append([l.item() for l in losses])

        train_losses = np.mean(np.array(train_losses), axis=0)

        test_losses = []
        for leader_batch, follower_batch in test_dataloader:
            leader_batch = leader_batch.to(device)
            follower_batch = follower_batch.to(device)
            use_teacher_forcing = np.random.uniform() < teacher_forcing_prob
            losses = test_step(leader_batch, follower_batch, use_teacher_forcing)
            test_losses.append(losses[0].item())
        test_loss = np.mean(np.array(test_losses)) if len(test_losses) > 0 else 0.0

        if epoch % model_save_interval == 0 and save_weights:
            torch.save(transformer.state_dict(), f"{save_weights_path}transformer_weights_epoch_{epoch}.pth")

        loss_history["train"].append(train_losses[0])
        loss_history["test"].append(test_loss)
        loss_history["nll"].append(train_losses[1])
        loss_history["pos"].append(train_losses[2])
        loss_history["rot"].append(train_losses[3])
        loss_history["rot_vel"].append(train_losses[4])

        scheduler.step()

        print('epoch {} : train: {:01.4f} test: {:01.4f} nll {:01.4f} pos {:01.4f} rot {:01.4f} rot_vel {:01.4f} time {:01.2f}'.format(
            epoch + 1, train_losses[0], test_loss, train_losses[1], train_losses[2], train_losses[3], train_losses[4],
            time.time() - start))

    return loss_history

# -------------------------------------------------------------------------------------------------
# Plotting
# -------------------------------------------------------------------------------------------------

def plot_training_history(loss_history, file_name):
    epochs_range = range(1, len(loss_history["train"]) + 1)
    fig, axes = plt.subplots(5, 1, figsize=(10, 18), sharex=True)
    fig.suptitle('Transformer Translation MDN Training History', fontsize=16, y=0.92)

    axes[0].plot(epochs_range, loss_history["train"], label='Train Total Loss', color='blue', linewidth=2)
    axes[0].plot(epochs_range, loss_history["test"], label='Test Total Loss', color='orange', linewidth=2, linestyle='--')
    axes[0].set_ylabel('Total Loss')
    axes[0].set_title('Total Overall Loss')

    axes[1].plot(epochs_range, loss_history["nll"], label='Train MDN NLL', color='purple', linewidth=2)
    axes[1].set_ylabel('NLL')
    axes[1].set_title('Negative Log-Likelihood')

    axes[2].plot(epochs_range, loss_history["pos"], label='Train Pos Loss', color='green', linewidth=2)
    axes[2].set_ylabel('Position Loss')
    axes[2].set_title('Positional Error')

    axes[3].plot(epochs_range, loss_history["rot"], label='Train Rot Loss', color='red', linewidth=2)
    axes[3].set_ylabel('Rotation Loss')
    axes[3].set_title('Rotational Error')

    axes[4].plot(epochs_range, loss_history["rot_vel"], label='Train Rot Vel Loss', color='brown', linewidth=2)
    axes[4].set_xlabel('Epochs')
    axes[4].set_ylabel('Rot Velocity Loss')
    axes[4].set_title('Rotational Velocity Error (Temporal Smoothness)')

    for ax in axes:
        ax.legend(loc='upper right')
        ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training history plot saved to {file_name}")

# -------------------------------------------------------------------------------------------------
# Export Helpers
# -------------------------------------------------------------------------------------------------

def split_sequence(pose_sequence):
    pose_count = pose_sequence.shape[0]
    if train_root_trajectory:
        return pose_sequence[:, :3], pose_sequence[:, 3:]
    return np.zeros((pose_count, 3), dtype=np.float32), pose_sequence

def build_dataset(pose_sequence, template):
    pose_count = pose_sequence.shape[0]
    root_trajectory, rot_sequence = split_sequence(pose_sequence)

    dataset = {
        "frame_rate": template.get("frame_rate", mocap_fps),
        "rot_sequence": template.get("rot_sequence", [0, 1, 2]),
        "skeleton": template["skeleton"],
        "motion": {}
    }
    pos_local = np.repeat(np.expand_dims(template["skeleton"]["offsets"], axis=0), pose_count, axis=0)
    if train_root_trajectory:
        pos_local[:, 0, :] = root_trajectory
    dataset["motion"]["pos_local"] = pos_local
    rot_seq_6d = np.reshape(rot_sequence, (pose_count, joint_count, 6))
    dataset["motion"]["rot_local"] = rot_np.r6d_to_quat(rot_seq_6d)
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
    skel_images[0].save(file_name, save_all=True, append_images=skel_images[1:], optimize=False, duration=33.0, loop=0)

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
    npz_dict = mocap_tools.mocap_to_npz([dataset])
    np.savez_compressed(file_name, **npz_dict)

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

def smooth_motion(pred_poses, window_length=9, poly_order=3):
    pose_count = pred_poses.shape[0]
    if pose_count <= window_length:
        return pred_poses

    pred_poses = savgol_filter(pred_poses, window_length, poly_order, axis=0)
    pred_poses_tensor = torch.from_numpy(pred_poses.astype(np.float32))

    if train_root_trajectory:
        root_smoothed = pred_poses_tensor[:, :3]
        rot_smoothed = pred_poses_tensor[:, 3:]
    else:
        rot_smoothed = pred_poses_tensor

    rot_mat = rot_to.r6d_to_mat(rot_smoothed.reshape(pose_count, joint_count, 6))
    rot_norm = rot_to.mat_to_r6d(rot_mat).reshape(pose_count, -1)

    if train_root_trajectory:
        return torch.cat((root_smoothed, rot_norm), dim=-1).numpy()
    return rot_norm.numpy()

# -------------------------------------------------------------------------------------------------
# Inference
# -------------------------------------------------------------------------------------------------

def extract_pose_sequence(mocap_data, start_pose_index, pose_count):
    return get_pose_sequence(mocap_data)[start_pose_index:start_pose_index + pose_count].copy()

def create_ref_sequences(mocap_index, start_pose_index, pose_count, base_file_name_leader, base_file_name_follower):
    template_l = all_mocap_data_leader[mocap_index]
    template_f = all_mocap_data_follower[mocap_index]
    seq_l = extract_pose_sequence(template_l, start_pose_index, pose_count)
    seq_f = extract_pose_sequence(template_f, start_pose_index, pose_count)
    export_sequence(seq_l, template_l, base_file_name_leader, save_anim_formats)
    export_sequence(seq_f, template_f, base_file_name_follower, save_anim_formats)

@torch.no_grad()
def create_pred_sequence(mocap_index, start_pose_index, pose_count, base_file_name):
    transformer.eval()

    template_l = all_mocap_data_leader[mocap_index]
    template_f = all_mocap_data_follower[mocap_index]

    seq_leader = extract_pose_sequence(template_l, start_pose_index, pose_count)
    seq_follower = extract_pose_sequence(template_f, start_pose_index, pose_count)

    if train_root_trajectory:
        seq_leader[:, :3] = (seq_leader[:, :3] - root_pos_mean) / root_pos_std
        seq_follower[:, :3] = (seq_follower[:, :3] - root_pos_mean) / root_pos_std

    leader_t = torch.from_numpy(seq_leader).to(device)
    seed_follower = torch.from_numpy(seq_follower[:seq_input_length]).to(device)
    context_follower = seed_follower.clone()

    gen_poses = []
    for pI in range(pose_count - seq_input_length):
        context_leader = leader_t[pI:pI + seq_input_length].unsqueeze(0)
        log_pi, mu, sigma = transformer(context_leader, context_follower.unsqueeze(0), return_sequence=False)
        pred_pose = sample_mdn(log_pi, mu, sigma, pi_temperature=pi_temperature).reshape(1, input_dim)
        gen_poses.append(pred_pose)
        context_follower = torch.cat((context_follower[1:, :], pred_pose), dim=0)

    gen_poses = torch.cat(gen_poses, dim=0).cpu().numpy()
    if smooth_prediction:
        gen_poses = smooth_motion(gen_poses)

    full_sequence = np.concatenate((seq_follower[:seq_input_length], gen_poses), axis=0)

    if train_root_trajectory:
        full_sequence[:, :3] = (full_sequence[:, :3] * root_pos_std) + root_pos_mean

    export_sequence(full_sequence, template_f, base_file_name, save_anim_formats)

# -------------------------------------------------------------------------------------------------
# Run Training
# -------------------------------------------------------------------------------------------------

if save_weights:
    loss_history = train(train_loader, test_loader, epochs)
    if save_history:
        utils.save_loss_as_csv(loss_history, f"{save_history_path}history_{epochs}.csv")
        plot_training_history(loss_history, f"{save_history_path}history_{epochs}.png")
    torch.save(transformer.state_dict(), f"{save_weights_path}transformer_weights_epoch_{epochs}.pth")

# -------------------------------------------------------------------------------------------------
# Run Inference and Export
# -------------------------------------------------------------------------------------------------

transformer.eval()
poseRenderer = PoseRenderer(edge_list)

mocap_index = 0
start_pose_index = 1000
pose_count = 1000

start_pose_index = min(start_pose_index, max(0, len(all_mocap_data_follower[mocap_index]["motion"]["rot_local"]) - pose_count))

ref_base_leader = f"{save_anims_path}ref_leader_mocap_{mocap_index}_start_{start_pose_index}_count_{pose_count}"
ref_base_follower = f"{save_anims_path}ref_follower_mocap_{mocap_index}_start_{start_pose_index}_count_{pose_count}"
pred_base = f"{save_anims_path}pred_follower_mocap_{mocap_index}_start_{start_pose_index}_count_{pose_count}_epoch_{epochs}"

create_ref_sequences(mocap_index, start_pose_index, pose_count, ref_base_leader, ref_base_follower)
create_pred_sequence(mocap_index, start_pose_index, pose_count, pred_base)