import datetime
import time
from threading import Thread, Event
from time import sleep

import numpy as np
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg
from pyqtgraph import Vector as qVector
import pyqtgraph.opengl as gl

from common import fbx_tools as fbx

config = {"synthesis": None,
          "sender": None,
          "update_interval": 0.02,
          "view_min": np.array([-100, -100, -100], dtype=np.float32),
          "view_max": np.array([100, 100, 100], dtype=np.float32),
          "view_ele": 90,
          "view_azi": -90,
          "view_dist": 250,
          "view_line_width": 2.0,
          "osc_ip": "127.0.0.1",
          "osc_port": 9004}

TRANSFER_MODES = [(1, 1), (1, 2), (2, 1), (2, 2)]
TRANSFER_LABELS = ["Dancer 1 \u2192 Dancer 1", "Dancer 1 \u2192 Dancer 2",
                   "Dancer 2 \u2192 Dancer 1", "Dancer 2 \u2192 Dancer 2"]


class PoseCanvasUpdater(QtCore.QObject):
    request_canvas_update = QtCore.pyqtSignal()


class CustomGLViewWidget(gl.GLViewWidget):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('rotationMethod', 'quaternion')
        super().__init__(*args, **kwargs)

    def mouseMoveEvent(self, ev):
        lpos = ev.position() if hasattr(ev, 'position') else ev.localPos()
        if not hasattr(self, 'mousePos'):
            self.mousePos = lpos
        diff = lpos - self.mousePos
        self.mousePos = lpos

        if ev.buttons() == QtCore.Qt.LeftButton:
            if ev.modifiers() & QtCore.Qt.ControlModifier:
                self.pan(diff.x(), diff.y(), 0, relative='view')
            else:
                self.orbit(-diff.x(), diff.y())
        elif ev.buttons() == QtCore.Qt.MiddleButton:
            if ev.modifiers() & QtCore.Qt.ControlModifier:
                self.pan(diff.x(), 0, diff.y(), relative='view-upright')
            else:
                self.pan(diff.x(), diff.y(), 0, relative='view-upright')
        else:
            super().mouseMoveEvent(ev)


class MotionGui(QtWidgets.QWidget):

    def __init__(self, config):
        super().__init__()

        self.synthesis = config["synthesis"]
        self.sender = config["sender"]
        self.edges = self.synthesis.edge_list
        self.pose_thread_interval = config["update_interval"]

        self.synth_pose_wpos = None
        self.synth_pose_wrot = None
        self.synth_pose_lrot = None

        self.is_recording = False
        self.record_buffer_pos = []
        self.record_buffer_rot = []

        self.view_ele = config["view_ele"]
        self.view_azi = config["view_azi"]
        self.view_dist = config["view_dist"]
        self.view_line_width = config["view_line_width"]
        view_center = config.get("view_center", np.array([0, 0, 100], dtype=np.float32))
        self.view_center = qVector(view_center[0], view_center[1], view_center[2])

        # canvas
        self.pose_canvas = CustomGLViewWidget()
        self.pose_canvas_lines = gl.GLLinePlotItem()
        self.pose_canvas_points = gl.GLScatterPlotItem()
        self.pose_canvas.addItem(self.pose_canvas_lines)
        self.pose_canvas.addItem(self.pose_canvas_points)
        self.pose_canvas.setCameraParams(center=self.view_center)
        self.pose_canvas.setCameraParams(distance=self.view_dist)
        self.pose_canvas.setCameraParams(azimuth=self.view_azi)
        self.pose_canvas.setCameraParams(elevation=self.view_ele)

        # buttons
        self.q_start_buttom = QtWidgets.QPushButton("Start", self)
        self.q_start_buttom.clicked.connect(self.start)
        self.q_stop_buttom = QtWidgets.QPushButton("Stop", self)
        self.q_stop_buttom.clicked.connect(self.stop)
        self.q_record_button = QtWidgets.QPushButton("Record", self)
        self.q_record_button.setCheckable(True)
        self.q_record_button.clicked.connect(self.toggle_recording)
        self.q_exit_button = QtWidgets.QPushButton("Exit", self)
        self.q_exit_button.clicked.connect(self.exit_application)

        self.q_button_grid = QtWidgets.QHBoxLayout()
        for b in (self.q_start_buttom, self.q_stop_buttom, self.q_record_button, self.q_exit_button):
            self.q_button_grid.addWidget(b)

        # controls
        self.controls_layout = QtWidgets.QVBoxLayout()

        osc_group = QtWidgets.QGroupBox("OSC Controls")
        osc_layout = QtWidgets.QFormLayout()
        self.q_osc_ip = QtWidgets.QLineEdit(config.get("osc_ip", "127.0.0.1"))
        self.q_osc_ip.textChanged.connect(self.change_osc_ip)
        osc_layout.addRow("OSC IP:", self.q_osc_ip)
        self.q_osc_port = QtWidgets.QSpinBox()
        self.q_osc_port.setRange(1024, 65535)
        self.q_osc_port.setValue(config.get("osc_port", 9004))
        self.q_osc_port.valueChanged.connect(self.change_osc_port)
        osc_layout.addRow("OSC Port:", self.q_osc_port)
        self.q_input_status = QtWidgets.QLabel("Live frames received: 0")
        osc_layout.addRow(self.q_input_status)
        osc_group.setLayout(osc_layout)

        transfer_group = QtWidgets.QGroupBox("Motion Transfer")
        transfer_layout = QtWidgets.QFormLayout()
        self.transfer_combo = QtWidgets.QComboBox()
        self.transfer_combo.addItems(TRANSFER_LABELS)
        self.transfer_combo.setCurrentIndex(
            TRANSFER_MODES.index((self.synthesis.source_dancer, self.synthesis.target_dancer)))
        self.transfer_combo.currentIndexChanged.connect(self.on_transfer_changed)
        transfer_layout.addRow("Method:", self.transfer_combo)

        self.smooth_box = QtWidgets.QDoubleSpinBox()
        self.smooth_box.setRange(0.01, 1.0)
        self.smooth_box.setSingleStep(0.05)
        self.smooth_box.setDecimals(2)
        self.smooth_box.setValue(self.synthesis.smooth_alpha)
        self.smooth_box.valueChanged.connect(self.on_smooth_changed)
        transfer_layout.addRow("Smoothing (1 = off):", self.smooth_box)
        transfer_group.setLayout(transfer_layout)

        self.controls_layout.addWidget(osc_group)
        self.controls_layout.addWidget(transfer_group)
        self.controls_layout.addStretch(1)

        scroll_widget = QtWidgets.QWidget()
        scroll_widget.setLayout(self.controls_layout)
        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumWidth(320)

        self.q_grid = QtWidgets.QGridLayout()
        self.q_grid.addWidget(self.pose_canvas, 0, 0)
        self.q_grid.addWidget(scroll_area, 0, 1, 2, 1)
        self.q_grid.addLayout(self.q_button_grid, 1, 0)
        self.q_grid.setRowStretch(0, 1)
        self.q_grid.setColumnStretch(0, 1)
        self.q_grid.setColumnStretch(1, 0)
        self.setLayout(self.q_grid)
        self.setGeometry(50, 50, 900, 700)
        self.setWindowTitle("Motion Transfer (Realtime)")

        self.poseCanvasUpdater = PoseCanvasUpdater()
        self.poseCanvasUpdater.request_canvas_update.connect(self.update_pose_plot)

        # reflect changes that arrive via OSC
        self.sync_timer = QtCore.QTimer(self)
        self.sync_timer.timeout.connect(self.sync_gui_from_synthesis)
        self.sync_timer.start(100)

    # ----- OSC output settings -----
    def change_osc_ip(self, text):
        self.sender.config["ip"] = text
        self._recreate_client(text, self.q_osc_port.value())

    def change_osc_port(self, val):
        self.sender.config["port"] = val
        self._recreate_client(self.q_osc_ip.text(), val)

    def _recreate_client(self, ip, port):
        try:
            from pythonosc import udp_client
            self.sender.osc_sender = udp_client.SimpleUDPClient(ip, port)
        except Exception as e:
            print(f"Could not update OSC client: {e}")

    # ----- transfer controls -----
    def on_transfer_changed(self, index):
        source, target = TRANSFER_MODES[index]
        self.synthesis.set_transfer(source, target)

    def on_smooth_changed(self, val):
        self.synthesis.set_smoothing(val)

    def sync_gui_from_synthesis(self):
        mode = (self.synthesis.source_dancer, self.synthesis.target_dancer)
        idx = TRANSFER_MODES.index(mode)
        if self.transfer_combo.currentIndex() != idx:
            self.transfer_combo.blockSignals(True)
            self.transfer_combo.setCurrentIndex(idx)
            self.transfer_combo.blockSignals(False)

        if abs(self.smooth_box.value() - self.synthesis.smooth_alpha) > 1e-4:
            self.smooth_box.blockSignals(True)
            self.smooth_box.setValue(self.synthesis.smooth_alpha)
            self.smooth_box.blockSignals(False)

        self.q_input_status.setText(f"Live frames received: {self.synthesis.live_frames_received}")

    # ----- recording -----
    def toggle_recording(self):
        self.is_recording = self.q_record_button.isChecked()
        if self.is_recording:
            self.q_record_button.setText("Stop Recording")
            self.record_buffer_pos = []
            self.record_buffer_rot = []
            print("Recording started...")
        else:
            self.q_record_button.setText("Record")
            self.save_recording()

    def save_recording(self):
        if len(self.record_buffer_rot) == 0:
            print("No frames were recorded.")
            return

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recorded_motion_transfer_{timestamp}.fbx"

        rot_local_quat = np.array(self.record_buffer_rot)
        rot_local_euler = np.zeros((*rot_local_quat.shape[:-1], 3))

        try:
            from common.mocap_tools import Mocap_Tools
            mocap_t = Mocap_Tools()
            if hasattr(mocap_t, 'quat_to_euler'):
                rot_local_euler = mocap_t.quat_to_euler(rot_local_quat, [0, 1, 2])
            else:
                from scipy.spatial.transform import Rotation
                flat = Rotation.from_quat(rot_local_quat.reshape(-1, 4)).as_euler('xyz', degrees=True)
                rot_local_euler = flat.reshape((*rot_local_quat.shape[:-1], 3))
        except Exception as e:
            print(f"Warning: Could not properly convert quaternions to euler angles. ({e})")

        from common.fbx_tools import FBX_Mocap_Data

        fbx_data = FBX_Mocap_Data()
        skel = self.synthesis.skeleton
        fbx_data.skeleton_joints = skel.get("joints", [])
        fbx_data.skeleton_children = skel.get("children", [])
        fbx_data.skeleton_parents = skel.get("parents", [])
        fbx_data.skeleton_joint_offsets = skel.get("offsets", [])
        fbx_data.skeleton_root_node = None
        fbx_data.skeleton_nodes = []
        fbx_data.motion_rot_sequence = [0, 1, 2]
        fbx_data.motion_frame_rate = float(self.synthesis.mocap_fps)
        fbx_data.motion_frame_count = len(self.record_buffer_pos)
        fbx_data.motion_pos_local = np.array(self.record_buffer_pos)
        fbx_data.motion_rot_local_euler = rot_local_euler
        fbx_data.system_unit = "cm"

        try:
            fbx.FBX_Tools().write([fbx_data], filename)
            print(f"Successfully saved recording to: {filename}")
        except Exception as e:
            print(f"Error saving FBX file: {e}")

    def exit_application(self):
        if hasattr(self, 'pose_thread_event') and not self.pose_thread_event.is_set():
            self.stop()
        self.close()

    # ----- update loop -----
    def start(self):
        self.pose_thread_event = Event()
        self.pose_thread = Thread(target=self.update_loop)
        self.pose_thread.start()

    def stop(self):
        if hasattr(self, 'pose_thread_event'):
            self.pose_thread_event.set()
            self.pose_thread.join()

    def update_loop(self):
        while not self.pose_thread_event.is_set():
            start_time = time.time()

            self.update_pred_seq()
            self.poseCanvasUpdater.request_canvas_update.emit()
            self.update_osc()

            elapsed = time.time() - start_time
            sleep(max(self.pose_thread_interval - elapsed, 0.0))

    def update_pred_seq(self):
        self.synthesis.update()
        self.synth_pose_wpos = self.synthesis.synth_pose_wpos
        self.synth_pose_wrot = self.synthesis.synth_pose_wrot
        self.synth_pose_lrot = self.synthesis.synth_pose_lrot

    def update_osc(self):
        wpos = np.copy(self.synth_pose_wpos)
        wrot = np.copy(self.synth_pose_wrot)
        lrot = np.copy(self.synth_pose_lrot)

        self.sender.send("/mocap/0/joint/pos_world", wpos)
        self.sender.send("/mocap/0/joint/rot_world", wrot)
        self.sender.send("/mocap/0/joint/rot_local", lrot)

        if self.is_recording:
            pos_local = np.array(self.synthesis.skeleton["offsets"], dtype=np.float32)
            pos_local[0] = wpos[0]
            self.record_buffer_pos.append(pos_local)
            self.record_buffer_rot.append(lrot)

    def update_pose_plot(self):
        pose = self.synth_pose_wpos
        if pose is None:
            return
        lines_data = pose[np.array(self.edges).flatten()]
        self.pose_canvas_lines.setData(pos=lines_data, mode="lines", color=(1.0, 1.0, 1.0, 0.5),
                                       width=self.view_line_width)
        self.pose_canvas_points.setData(pos=pose, color=(1.0, 1.0, 1.0, 0.5))