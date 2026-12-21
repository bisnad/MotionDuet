# Realtime Motion Transfer ("Deepfake") - OSC in, OSC out, Qt GUI

import copy
import os
import sys

import numpy as np
import torch

import motion_model
import motion_synthesis
import motion_sender
import motion_gui
import motion_control

from common import bvh_tools as bvh
from common import fbx_tools as fbx
from common import npz_tools as npz
from common import mocap_tools as mocap

# ---------------------------------------------------------------------------------------------
# Compute Unit
# ---------------------------------------------------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using {device} device")

# ---------------------------------------------------------------------------------------------
# Settings (must match the training script)
# ---------------------------------------------------------------------------------------------

# skeleton sources: one file per dancer (bone lengths are taken from here)
mocap_file_path = "../vae_cnn/data/mocap/"
mocap_file_dancer1 = "Jason_Take4.fbx"
mocap_file_dancer2 = "Sherise_Take4.fbx"
mocap_topology_file_dancer1 = None   # only for .npz
mocap_topology_file_dancer2 = None
mocap_pos_scale = 1.0
mocap_fps = 50
train_root_trajectory = False

save_path = "../vae_cnn/results/deepfake_cnn_jason_sherise/"
vae_weights_file = save_path + "weights/vae_weight_epoch_200.pt"
root_norm_file = save_path + "root_norm.npz"     # only used if train_root_trajectory = True

vae_latent_dim = 16
vae_conv_channel_counts = [128, 128, 128]
vae_conv_kernel_sizes = [3, 3, 3, 4]
vae_conv_strides = [2, 2, 2, 2]
vae_conv_dilations = [1, 2, 4, 1]
vae_upsample_mode = "linear"
vae_window_length = 64

# realtime behaviour
seq_window_offset = 1      # frames per decoded window (1 = lowest latency)
output_lag = 0             # read position back from the window end
smooth_alpha = 0.5         # causal output smoothing, 1.0 = off
initial_source_dancer = 1
initial_target_dancer = 2

# OSC
osc_send_ip = "127.0.0.1"
osc_send_port = 9004
osc_receive_ip = "0.0.0.0"
osc_receive_port = 9007

# ---------------------------------------------------------------------------------------------
# Load skeletons
# ---------------------------------------------------------------------------------------------

bvh_tools = bvh.BVH_Tools()
fbx_tools = fbx.FBX_Tools()
npz_tools = npz.NPZ_Tools()
mocap_tools = mocap.Mocap_Tools()


def load_skeleton(file_name, topology_file):
    path = os.path.join(mocap_file_path, file_name)
    ext = os.path.splitext(file_name)[1].lower()
    if ext == ".bvh":
        data = mocap_tools.bvh_to_mocap(bvh_tools.load(path))
    elif ext == ".fbx":
        data = mocap_tools.fbx_to_mocap(fbx_tools.load(path))[0]
    elif ext == ".npz":
        npz_data, topo_data = npz_tools.load(path, topology_file)
        data = mocap_tools.npz_to_mocap(npz_data, topo_data, mocap_fps)[0]
    else:
        raise ValueError(f"Unsupported mocap format: {file_name}")

    skeleton = copy.deepcopy(data["skeleton"])
    skeleton["offsets"] = np.asarray(skeleton["offsets"], dtype=np.float32) * mocap_pos_scale
    if not train_root_trajectory:
        skeleton["offsets"][0, 0] = 0.0
        skeleton["offsets"][0, 2] = 0.0
    return skeleton


skeleton1 = load_skeleton(mocap_file_dancer1, mocap_topology_file_dancer1)
skeleton2 = load_skeleton(mocap_file_dancer2, mocap_topology_file_dancer2)

joint_count = skeleton1["offsets"].shape[0]
pose_dim = joint_count * 6
input_dim = pose_dim + 3 if train_root_trajectory else pose_dim

root_pos_mean = None
root_pos_std = None
if train_root_trajectory:
    root_norm = np.load(root_norm_file)
    root_pos_mean = root_norm["mean"]
    root_pos_std = root_norm["std"]

# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------

motion_model.config["vae_input_dim"] = input_dim
motion_model.config["vae_latent_dim"] = vae_latent_dim
motion_model.config["vae_conv_channel_counts"] = vae_conv_channel_counts
motion_model.config["vae_conv_kernel_sizes"] = vae_conv_kernel_sizes
motion_model.config["vae_conv_strides"] = vae_conv_strides
motion_model.config["vae_conv_dilations"] = vae_conv_dilations
motion_model.config["vae_upsample_mode"] = vae_upsample_mode
motion_model.config["vae_window_length"] = vae_window_length
motion_model.config["device"] = device
motion_model.config["vae_weights_path"] = vae_weights_file

vae = motion_model.createModels(motion_model.config)

# ---------------------------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------------------------

motion_synthesis.config["skeletons"] = [skeleton1, skeleton2]
motion_synthesis.config["model"] = vae
motion_synthesis.config["device"] = device
motion_synthesis.config["seq_window_length"] = vae_window_length
motion_synthesis.config["seq_window_offset"] = seq_window_offset
motion_synthesis.config["output_lag"] = output_lag
motion_synthesis.config["smooth_alpha"] = smooth_alpha
motion_synthesis.config["root_trajectory"] = train_root_trajectory
motion_synthesis.config["root_pos_mean"] = root_pos_mean
motion_synthesis.config["root_pos_std"] = root_pos_std
motion_synthesis.config["mocap_fps"] = mocap_fps
motion_synthesis.config["pos_scale"] = mocap_pos_scale
motion_synthesis.config["source_dancer"] = initial_source_dancer
motion_synthesis.config["target_dancer"] = initial_target_dancer

synthesis = motion_synthesis.MotionSynthesis(motion_synthesis.config)

# ---------------------------------------------------------------------------------------------
# OSC sender, GUI, OSC control
# ---------------------------------------------------------------------------------------------

motion_sender.config["ip"] = osc_send_ip
motion_sender.config["port"] = osc_send_port
osc_sender = motion_sender.OscSender(motion_sender.config)

from PyQt5 import QtWidgets

motion_gui.config["synthesis"] = synthesis
motion_gui.config["sender"] = osc_sender
motion_gui.config["osc_ip"] = osc_send_ip
motion_gui.config["osc_port"] = osc_send_port

app = QtWidgets.QApplication(sys.argv)
gui = motion_gui.MotionGui(motion_gui.config)
app.lastWindowClosed.connect(QtWidgets.QApplication.quit)

motion_control.config["synthesis"] = synthesis
motion_control.config["gui"] = gui
motion_control.config["ip"] = osc_receive_ip
motion_control.config["port"] = osc_receive_port

osc_control = motion_control.MotionControl(motion_control.config)

osc_control.start()
gui.show()
app.exec_()

gui.stop()
osc_control.stop()