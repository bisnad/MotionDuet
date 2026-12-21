import threading
from collections import deque

import numpy as np
import torch

from common.rotation_utils_numpy import RotationUtilsNumpy as rot_np
from common.rotation_utils_torch import RotationUtilsTorch as rot_to

config = {
    "skeletons": None,          # [skeleton_dancer1, skeleton_dancer2]
    "model": None,
    "device": "cuda",
    "seq_window_length": 64,
    "seq_window_offset": 1,     # new frames decoded per window; 1 = lowest latency, highest compute
    "output_lag": 0,            # read position back from the window end (frames)
    "smooth_alpha": 0.5,        # causal smoothing, 1.0 = off
    "root_trajectory": False,
    "root_pos_mean": None,
    "root_pos_std": None,
    "mocap_fps": 50,
    "pos_scale": 1.0,
    "source_dancer": 1,
    "target_dancer": 2,
}


class MotionSynthesis:
    def __init__(self, config):
        self.skeletons = config["skeletons"]
        self.model = config["model"]
        self.device = torch.device(config["device"])
        self.seq_window_length = int(config["seq_window_length"])
        self.seq_window_offset = int(config["seq_window_offset"])
        self.output_lag = int(config.get("output_lag", 0))
        self.smooth_alpha = float(config.get("smooth_alpha", 1.0))
        self.root_trajectory = bool(config["root_trajectory"])
        self.mocap_fps = config["mocap_fps"]
        self.pos_scale = float(config.get("pos_scale", 1.0))
        self.source_dancer = int(config.get("source_dancer", 1))
        self.target_dancer = int(config.get("target_dancer", 2))

        if self.skeletons is None or len(self.skeletons) != 2:
            raise ValueError("config['skeletons'] must contain the skeletons of dancer 1 and dancer 2")
        if self.model is None:
            raise ValueError("config['model'] must not be None")

        self.model = self.model.to(self.device)
        self.model.eval()

        self.seq_window_offset = max(1, min(self.seq_window_offset, self.seq_window_length))
        self.output_lag = max(0, min(self.output_lag, self.seq_window_length - self.seq_window_offset))

        self.joint_parents = self.skeletons[0]["parents"]
        self.joint_children = self.skeletons[0]["children"]
        self.joint_offsets = [np.asarray(s["offsets"], dtype=np.float32) for s in self.skeletons]
        self.joint_count = self.joint_offsets[0].shape[0]
        if self.joint_offsets[1].shape[0] != self.joint_count or \
                list(self.skeletons[1]["parents"]) != list(self.joint_parents):
            raise ValueError("Both dancers must share the same topology")

        self.offsets_t = [torch.as_tensor(o, dtype=torch.float32, device=self.device) for o in self.joint_offsets]

        self.joint_dim = 6
        self.pose_dim = self.joint_count * self.joint_dim
        self.input_dim = self.pose_dim + (3 if self.root_trajectory else 0)
        if self.model.input_dim != self.input_dim:
            raise ValueError(f"Model input_dim ({self.model.input_dim}) != synthesis input_dim ({self.input_dim})")

        if self.root_trajectory:
            mean = config.get("root_pos_mean")
            std = config.get("root_pos_std")
            mean = np.zeros(3, dtype=np.float32) if mean is None else mean
            std = np.ones(3, dtype=np.float32) if std is None else std
            self.root_pos_mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device).reshape(1, 1, 3)
            self.root_pos_std = torch.as_tensor(std, dtype=torch.float32, device=self.device).reshape(1, 1, 3)
            self.root_pos_std = torch.where(self.root_pos_std == 0.0, torch.ones_like(self.root_pos_std), self.root_pos_std)

        self._create_edge_list()
        self._create_execution_order()

        # live input
        self.live_lock = threading.Lock()
        self.live_buffer_root = np.zeros((self.seq_window_length, 3), dtype=np.float32)
        self.live_buffer_rot = np.zeros((self.seq_window_length, self.joint_count, 4), dtype=np.float32)
        self.live_buffer_rot[:, :, 0] = 1.0
        self.live_frames_received = 0
        self._warned_shape = False

        # output state
        self.out_queue = deque()
        self.prev_pose = None
        self._reset_requested = False

        self.synth_pose_wpos = None
        self.synth_pose_wrot = None
        self.synth_pose_lrot = None

    # ----- topology -----
    def _create_edge_list(self):
        self.edge_list = []
        for p in range(len(self.joint_children)):
            for c in self.joint_children[p]:
                self.edge_list.append([p, c])

    def _create_execution_order(self):
        self.execution_order = []
        visited = set()

        def visit(j):
            if j in visited:
                return
            p = self.joint_parents[j]
            if p != -1 and p not in visited:
                visit(p)
            self.execution_order.append(j)
            visited.add(j)

        for j in range(self.joint_count):
            visit(j)

    @property
    def skeleton(self):
        return self.skeletons[self.target_dancer - 1]

    def getEdgeList(self):
        return self.edge_list

    # ----- controls -----
    def set_transfer(self, source, target):
        self.source_dancer = int(np.clip(source, 1, 2))
        self.target_dancer = int(np.clip(target, 1, 2))
        self._reset_requested = True

    def set_smoothing(self, alpha):
        self.smooth_alpha = float(np.clip(alpha, 0.01, 1.0))

    # ----- live input -----
    def update_live_motion(self, pos_local, rot_local):
        rot = np.asarray(rot_local, dtype=np.float32).reshape(-1, 4)
        if rot.shape[0] != self.joint_count:
            if not self._warned_shape:
                print(f"Received {rot.shape[0]} joints, expected {self.joint_count}. Ignoring.")
                self._warned_shape = True
            return

        root = np.zeros(3, dtype=np.float32)
        if pos_local is not None:
            root = np.asarray(pos_local, dtype=np.float32).reshape(-1, 3)[0] * self.pos_scale

        with self.live_lock:
            if self.live_frames_received == 0:
                self.live_buffer_rot[:] = rot
                self.live_buffer_root[:] = root
            else:
                self.live_buffer_rot = np.roll(self.live_buffer_rot, -1, axis=0)
                self.live_buffer_root = np.roll(self.live_buffer_root, -1, axis=0)
                self.live_buffer_rot[-1] = rot
                self.live_buffer_root[-1] = root
            self.live_frames_received += 1

    def _get_live_window(self):
        with self.live_lock:
            rot = self.live_buffer_rot.copy()
            root = self.live_buffer_root.copy()
        rot_flat = rot_np.quat_to_r6d(rot).reshape(self.seq_window_length, -1)
        if self.root_trajectory:
            return np.concatenate((root, rot_flat), axis=1).astype(np.float32)
        return rot_flat.astype(np.float32)

    # ----- model -----
    def _postprocess_decoded_window(self, decoded):
        decoded = decoded.permute(0, 2, 1).squeeze(0)   # (time, dim)
        if self.root_trajectory:
            root = decoded[:, :3] * self.root_pos_std.squeeze(0) + self.root_pos_mean.squeeze(0)
            rot = decoded[:, 3:]
        else:
            root, rot = None, decoded
        rot = rot_to.orthogonalize_r6d(rot.reshape(self.seq_window_length, self.joint_count, 6))
        rot = rot.reshape(self.seq_window_length, -1)
        return torch.cat((root, rot), dim=-1) if root is not None else rot

    @torch.inference_mode()
    def _generate_frames(self):
        window = torch.from_numpy(self._get_live_window()).to(self.device).unsqueeze(0)
        if self.root_trajectory:
            root = (window[:, :, :3] - self.root_pos_mean) / self.root_pos_std
            window = torch.cat((root, window[:, :, 3:]), dim=-1)
        x = window.permute(0, 2, 1)

        mu, _ = self.model.encode(x)
        decoded = self.model.decode(mu, self.target_dancer)
        seq = self._postprocess_decoded_window(decoded)

        end = self.seq_window_length - self.output_lag
        start = end - self.seq_window_offset
        return [seq[i] for i in range(start, end)]

    def _blend_pose(self, old, new, w):
        """Blend old -> new with weight w on new (rotation matrices averaged, then re-orthonormalized)."""
        if self.root_trajectory:
            root = old[:3] * (1.0 - w) + new[:3] * w
            old_r, new_r = old[3:], new[3:]
        else:
            root, old_r, new_r = None, old, new
        om = rot_to.r6d_to_mat(old_r.reshape(self.joint_count, 6))
        nm = rot_to.r6d_to_mat(new_r.reshape(self.joint_count, 6))
        bm = om * (1.0 - w) + nm * w
        rot = torch.cat([bm[..., 0], bm[..., 1]], dim=-1)
        rot = rot_to.orthogonalize_r6d(rot).reshape(-1)
        return torch.cat((root, rot), dim=-1) if root is not None else rot

    # ----- main update -----
    def update(self):
        if self._reset_requested:
            self.out_queue.clear()
            self._reset_requested = False

        target = self.target_dancer
        if len(self.out_queue) == 0:
            self.out_queue.extend(self._generate_frames())
        pose = self.out_queue.popleft()

        if self.prev_pose is not None and self.smooth_alpha < 1.0:
            pose = self._blend_pose(self.prev_pose, pose, self.smooth_alpha)
        self.prev_pose = pose

        if self.root_trajectory:
            root_trajectory = pose[:3].reshape(1, 1, 3)
            joint_rot_6d = pose[3:].reshape(1, 1, self.joint_count, 6)
        else:
            root_trajectory = torch.zeros((1, 1, 3), dtype=torch.float32, device=self.device)
            joint_rot_6d = pose.reshape(1, 1, self.joint_count, 6)

        pos_world, rot_world_6d = self._forward_kinematics(joint_rot_6d, root_trajectory, self.offsets_t[target - 1])

        self.synth_pose_wpos = pos_world.detach().cpu().numpy().reshape(self.joint_count, 3)
        self.synth_pose_wrot = rot_np.r6d_to_quat(rot_world_6d.detach().cpu().numpy()).reshape(self.joint_count, 4)
        self.synth_pose_lrot = rot_np.r6d_to_quat(joint_rot_6d.squeeze().detach().cpu().numpy()).reshape(self.joint_count, 4)

    def _forward_kinematics(self, rotations_6d, root_positions, offsets):
        rotation_matrices = rot_to.r6d_to_mat(rotations_6d)
        expanded = offsets.view(1, 1, self.joint_count, 3, 1).expand(
            rotations_6d.shape[0], rotations_6d.shape[1], self.joint_count, 3, 1)

        positions_world = [None] * self.joint_count
        rotations_world = [None] * self.joint_count

        for j in self.execution_order:
            p = self.joint_parents[j]
            if p == -1:
                positions_world[j] = root_positions
                rotations_world[j] = rotation_matrices[:, :, j]
            else:
                parent_rot = rotations_world[p]
                rotated_offset = torch.matmul(parent_rot, expanded[:, :, j]).squeeze(-1)
                positions_world[j] = rotated_offset + positions_world[p]
                if len(self.joint_children[j]) > 0:
                    rotations_world[j] = torch.matmul(parent_rot, rotation_matrices[:, :, j])
                else:
                    rotations_world[j] = parent_rot

        pos_world = torch.stack(positions_world, dim=2)
        rot_world = torch.stack(rotations_world, dim=2)
        rot_world_6d = torch.cat((rot_world[..., :, 0], rot_world[..., :, 1]), dim=-1)
        return pos_world, rot_world_6d