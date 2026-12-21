import motion_model
import motion_synthesis
import motion_sender
import motion_gui
import motion_control

import torch
import sys
import os
import numpy as np

from common import fbx_tools as fbx
from common import mocap_tools as mocap
from common.rotation_utils_numpy import RotationUtilsNumpy as rot_np

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using {device} device")

# -------------------------------------------------------------------------------------------------
# Settings (must match the training script)
# -------------------------------------------------------------------------------------------------

# the follower's FBX (the skeleton that is generated); NOT the leader's file
mocap_file_path = "data/mocap/Sherise_Take3.fbx"
results_path = "data/models/Jason_Sherise_Takes3-5_translation/"
transformer_weights_file = results_path + "weights/transformer_weights_epoch_200.pth"
root_norm_file = results_path + "root_norm.npz"   # only used if train_root_trajectory = True

mocap_fps = 50
mocap_pos_scale = 1.0
train_root_trajectory = False

seq_input_length = 64
seq_output_length = 10                              # training value; sets the positional encoding size
pos_encoding_max_length = seq_input_length + seq_output_length

mdn_num_mixtures = 20
transformer_embed_dim = 256
transformer_head_count = 4
encoder_layer_count = 3
decoder_layer_count = 3
transformer_ff_dim = 1024
transformer_dropout = 0.1
cross_attn_temperature = 3.0

pi_temperature = 1.0
gaussian_temperature = 0.2
top_p = 0.9

# initial follower history: real follower frames starting at this time (seconds)
seed_from_mocap = True
seed_start_time = 20.0

osc_send_ip = "127.0.0.1"
osc_send_port = 9005
osc_receive_ip = "0.0.0.0"
osc_receive_port = 9007

# -------------------------------------------------------------------------------------------------
# 1. Load follower skeleton (and optional seed frames)
# -------------------------------------------------------------------------------------------------

fbx_tools = fbx.FBX_Tools()
mocap_tools = mocap.Mocap_Tools()
fbx_data = fbx_tools.load(mocap_file_path)
mocap_data = mocap_tools.fbx_to_mocap(fbx_data)[0]

if not train_root_trajectory:
    mocap_data["skeleton"]["offsets"][0, 0] = 0.0
    mocap_data["skeleton"]["offsets"][0, 2] = 0.0

joint_count = mocap_data["skeleton"]["offsets"].shape[0]
pose_dim = joint_count * 6
input_dim = pose_dim + 3 if train_root_trajectory else pose_dim

seed_rot_quat = None
seed_root_pos = None
if seed_from_mocap:
    seed_len_s = seq_input_length / mocap_fps + 0.5
    segments = mocap_tools.resample_euler_mocap_data(mocap_data, mocap_fps, [[seed_start_time, seed_start_time + seed_len_s]])
    seg = segments[0]
    seed_rot_quat = mocap_tools.euler_to_quat(seg["motion"]["rot_local_euler"], seg["rot_sequence"])
    seed_root_pos = seg["motion"]["pos_local"][:, 0, :]
    rot_sequence = seg["rot_sequence"]
else:
    rot_sequence = mocap_data.get("rot_sequence", [0, 1, 2])

root_pos_mean, root_pos_std = None, None
if train_root_trajectory:
    norm = np.load(root_norm_file)
    root_pos_mean, root_pos_std = norm["mean"], norm["std"]

# -------------------------------------------------------------------------------------------------
# 2. Model
# -------------------------------------------------------------------------------------------------

motion_model.config["mocap_dim"] = input_dim
motion_model.config["embed_dim"] = transformer_embed_dim
motion_model.config["num_heads"] = transformer_head_count
motion_model.config["num_encoder_layers"] = encoder_layer_count
motion_model.config["num_decoder_layers"] = decoder_layer_count
motion_model.config["ff_dim"] = transformer_ff_dim
motion_model.config["dropout_p"] = transformer_dropout
motion_model.config["mdn_num_mixtures"] = mdn_num_mixtures
motion_model.config["cross_attn_temperature"] = cross_attn_temperature
motion_model.config["pos_encoding_max_length"] = pos_encoding_max_length
motion_model.config["device"] = device
motion_model.config["weights_path"] = transformer_weights_file

transformer = motion_model.createModel(motion_model.config)

# -------------------------------------------------------------------------------------------------
# 3. Synthesis
# -------------------------------------------------------------------------------------------------

motion_synthesis.config["skeleton"] = mocap_data["skeleton"]
motion_synthesis.config["rot_sequence"] = rot_sequence
motion_synthesis.config["model_transformer"] = transformer
motion_synthesis.config["device"] = device
motion_synthesis.config["seq_length"] = seq_input_length
motion_synthesis.config["joint_count"] = joint_count
motion_synthesis.config["train_root_trajectory"] = train_root_trajectory
motion_synthesis.config["root_pos_mean"] = root_pos_mean
motion_synthesis.config["root_pos_std"] = root_pos_std
motion_synthesis.config["mocap_pos_scale"] = mocap_pos_scale
motion_synthesis.config["pi_temperature"] = pi_temperature
motion_synthesis.config["gaussian_temperature"] = gaussian_temperature
motion_synthesis.config["top_p"] = top_p

synthesis = motion_synthesis.MotionSynthesis(motion_synthesis.config)

if seed_rot_quat is not None:
    seed_root = seed_root_pos * mocap_pos_scale / mocap_pos_scale  # original units
    synthesis.setFollowerSeed(seed_rot_quat, seed_root if train_root_trajectory else None)

# -------------------------------------------------------------------------------------------------
# 4. OSC sender
# -------------------------------------------------------------------------------------------------

motion_sender.config["ip"] = osc_send_ip
motion_sender.config["port"] = osc_send_port
osc_sender = motion_sender.OscSender(motion_sender.config)

# -------------------------------------------------------------------------------------------------
# 5. GUI
# -------------------------------------------------------------------------------------------------

from PyQt5 import QtWidgets

motion_gui.config["synthesis"] = synthesis
motion_gui.config["sender"] = osc_sender
motion_gui.config["osc_ip"] = osc_send_ip
motion_gui.config["osc_port"] = osc_send_port
motion_gui.config["mocap_fps"] = mocap_fps

app = QtWidgets.QApplication(sys.argv)
gui = motion_gui.MotionGui(motion_gui.config)

def closeEvent():
    QtWidgets.QApplication.quit()
app.lastWindowClosed.connect(closeEvent)

# -------------------------------------------------------------------------------------------------
# 6. OSC receiver
# -------------------------------------------------------------------------------------------------

motion_control.config["synthesis"] = synthesis
motion_control.config["ip"] = osc_receive_ip
motion_control.config["port"] = osc_receive_port
osc_control = motion_control.MotionControl(motion_control.config)

osc_control.start()
gui.show()
app.exec_()
osc_control.stop()