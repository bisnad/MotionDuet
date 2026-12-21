import torch
import torch.nn.functional as nnF
import numpy as np
from threading import Lock

from common import mocap_tools as mocap
from common.rotation_utils_numpy import RotationUtilsNumpy as rot_np
from common.rotation_utils_torch import RotationUtilsTorch as rot_to

config = {
    "skeleton": None,
    "rot_sequence": [0, 1, 2],
    "model_transformer": None,
    "device": "cuda",
    "seq_length": 64,
    "joint_count": 28,
    "train_root_trajectory": False,
    "root_pos_mean": None,        # np array (3,), from root_norm.npz
    "root_pos_std": None,         # np array (3,)
    "mocap_pos_scale": 1.0,
    "pi_temperature": 1.0,
    "gaussian_temperature": 0.2,
    "top_p": 0.9,
}

class MotionSynthesis():
    def __init__(self, config):
        self.skeleton = config["skeleton"]
        self.rot_sequence = config.get("rot_sequence", [0, 1, 2])
        self.model = config["model_transformer"]
        self.device = config["device"]
        self.seq_length = config["seq_length"]
        self.joint_count = config["joint_count"]
        self.train_root_trajectory = config["train_root_trajectory"]
        self.mocap_pos_scale = config["mocap_pos_scale"]
        self.pi_temperature = config["pi_temperature"]
        self.gaussian_temperature = config["gaussian_temperature"]
        self.top_p = config["top_p"]

        self.pose_dim = self.joint_count * 6
        self.input_dim = self.pose_dim + 3 if self.train_root_trajectory else self.pose_dim

        self.joint_offsets_orig = self.skeleton["offsets"].astype(np.float32)
        self.joint_offsets = self.joint_offsets_orig * self.mocap_pos_scale  # training scale
        self.joint_parents = self.skeleton["parents"]
        self.joint_children = self.skeleton["children"]

        # same kinematics path as the training export (mocap_tools.local_to_world)
        self.mocap_tools = mocap.Mocap_Tools()
        self.skeleton_scaled = dict(self.skeleton)
        self.skeleton_scaled["offsets"] = self.joint_offsets

        if self.train_root_trajectory:
            self.root_pos_mean = np.asarray(config["root_pos_mean"], dtype=np.float32).reshape(3)
            self.root_pos_std = np.asarray(config["root_pos_std"], dtype=np.float32).reshape(3)

        self.lock = Lock()
        self.leader_initialized = False
        self.live_pose_leader = None
        self.live_pose_changed = False

        self.synth_pose_wpos = None   # (J, 3) world positions, original units
        self.synth_pose_wrot = None   # (J, 4) world quaternions
        self.synth_pose_lrot = None   # (J, 4) local quaternions
        self.synth_pose_lpos = None   # (J, 3) local positions, original units

        self.reset()

    # ---------------------------------------------------------------------------------------------
    def _identity_pose(self):
        identity_6d = np.tile(np.array([1, 0, 0, 0, 1, 0], dtype=np.float32), self.joint_count)
        if self.train_root_trajectory:
            return np.concatenate((np.zeros(3, dtype=np.float32), identity_6d))  # 0 = dataset mean
        return identity_6d

    def reset(self):
        pose = torch.from_numpy(self._identity_pose()).to(self.device)
        self.leader_seq = pose.unsqueeze(0).repeat(self.seq_length, 1)
        self.follower_seq = pose.unsqueeze(0).repeat(self.seq_length, 1)
        self.leader_initialized = False
        self.live_pose_changed = False

    def _make_pose_vector(self, rot_6d, root_pos=None):
        # rot_6d: (J, 6), root_pos: (3,) in original units or None
        rot_flat = np.asarray(rot_6d, dtype=np.float32).reshape(-1)
        if not self.train_root_trajectory:
            return rot_flat
        if root_pos is None:
            root_norm = np.zeros(3, dtype=np.float32)
        else:
            root_norm = ((np.asarray(root_pos, dtype=np.float32) * self.mocap_pos_scale) - self.root_pos_mean) / self.root_pos_std
        return np.concatenate((root_norm.astype(np.float32), rot_flat))

    def setFollowerSeed(self, rot_quat_seq, root_pos_seq=None):
        # rot_quat_seq: (N, J, 4) real follower frames, N >= seq_length; the first seq_length frames are used
        frames = []
        for i in range(self.seq_length):
            rot_6d = rot_np.quat_to_r6d(np.asarray(rot_quat_seq[i], dtype=np.float32))
            root = None if root_pos_seq is None else root_pos_seq[i]
            frames.append(self._make_pose_vector(rot_6d, root))
        self.follower_seq = torch.tensor(np.array(frames), dtype=torch.float32).to(self.device)

    def setLiveSeq(self, rotLocal, rootPos=None):
        # rotLocal: flat local quaternions (J*4) from OSC; rootPos: optional (3,) in original units
        rotLocal = np.asarray(rotLocal, dtype=np.float32).reshape(self.joint_count, 4)
        rotLocal_6d = rot_np.quat_to_r6d(rotLocal)
        pose = self._make_pose_vector(rotLocal_6d, rootPos)
        with self.lock:
            self.live_pose_leader = torch.tensor(pose, dtype=torch.float32).to(self.device)
            self.live_pose_changed = True

    # ---------------------------------------------------------------------------------------------
    def sample_mdn(self, log_pi, mu, sigma):
        batch_size, seq_len, K = log_pi.shape
        pi_probs = nnF.softmax(log_pi / self.pi_temperature, dim=-1)

        if self.top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(pi_probs, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_sorted = cumulative_probs > self.top_p
            remove_sorted[..., 1:] = remove_sorted[..., :-1].clone()
            remove_sorted[..., 0] = 0
            remove = torch.zeros_like(pi_probs, dtype=torch.bool)
            remove.scatter_(dim=-1, index=sorted_indices, src=remove_sorted)
            pi_probs = pi_probs.masked_fill(remove, 0.0)
            pi_probs = pi_probs / pi_probs.sum(dim=-1, keepdim=True)

        chosen_idx = torch.multinomial(pi_probs.reshape(-1, K), 1).view(batch_size, seq_len, 1, 1)
        idx_expanded = chosen_idx.expand(batch_size, seq_len, 1, mu.size(-1))
        chosen_mu = torch.gather(mu, 2, idx_expanded).squeeze(2)
        chosen_sigma = torch.gather(sigma, 2, idx_expanded).squeeze(2)
        sampled = chosen_mu + chosen_sigma * torch.randn_like(chosen_mu) * self.gaussian_temperature

        if self.train_root_trajectory:
            root_pred = sampled[:, :, :3]
            rot_pred = sampled[:, :, 3:]
        else:
            rot_pred = sampled

        rot_mat = rot_to.r6d_to_mat(rot_pred.reshape(batch_size, seq_len, self.joint_count, 6))
        rot_norm = rot_to.mat_to_r6d(rot_mat).reshape(batch_size, seq_len, -1)

        if self.train_root_trajectory:
            return torch.cat((root_pred, rot_norm), dim=-1)
        return rot_norm

    # ---------------------------------------------------------------------------------------------
    def update(self):
        with self.lock:
            if not self.live_pose_changed:
                return
            live_pose = self.live_pose_leader
            self.live_pose_changed = False

        # first frame fills the whole leader buffer to avoid a warm-up with identity poses
        if not self.leader_initialized:
            self.leader_seq = live_pose.unsqueeze(0).repeat(self.seq_length, 1)
            self.leader_initialized = True
        else:
            self.leader_seq = torch.cat([self.leader_seq[1:], live_pose.unsqueeze(0)], dim=0)

        with torch.no_grad():
            log_pi, mu, sigma = self.model(self.leader_seq.unsqueeze(0), self.follower_seq.unsqueeze(0))
            pred_pose = self.sample_mdn(log_pi, mu, sigma)[0, 0, :]   # (input_dim,)

        # feed the (normalized) sample back as follower history
        self.follower_seq = torch.cat([self.follower_seq[1:], pred_pose.unsqueeze(0)], dim=0)

        if self.train_root_trajectory:
            root_norm = pred_pose[:3].detach().cpu().numpy()
            root_pos = root_norm * self.root_pos_std + self.root_pos_mean   # training scale
            pred_rot_6d = pred_pose[3:].reshape(self.joint_count, 6)
        else:
            root_pos = None
            pred_rot_6d = pred_pose.reshape(self.joint_count, 6)

        # orthonormalized local rotations -> quaternions (same path as the training export)
        pred_rot_mat = rot_to.r6d_to_mat(pred_rot_6d.unsqueeze(0))               # (1, J, 3, 3)
        rot_local_6d = rot_to.mat_to_r6d(pred_rot_mat).squeeze(0).detach().cpu().numpy()
        rot_local_quat = rot_np.r6d_to_quat(rot_local_6d.reshape(self.joint_count, 6))   # (J, 4)

        # same pos_local construction as in the training export: offsets, root replaced if trained
        pos_local = np.copy(self.joint_offsets)
        if root_pos is not None:
            pos_local[0] = root_pos

        pos_world, rot_world = self.mocap_tools.local_to_world(
            rot_local_quat[np.newaxis, ...], pos_local[np.newaxis, ...], self.skeleton_scaled)

        s = self.mocap_pos_scale
        self.synth_pose_wpos = np.asarray(pos_world)[0] / s       # (J, 3), original units
        self.synth_pose_wrot = np.asarray(rot_world)[0]           # (J, 4), world quaternions
        self.synth_pose_lrot = rot_local_quat                     # (J, 4)
        self.synth_pose_lpos = np.copy(pos_local) / s             # (J, 3), original units