import numpy as np

from PyQt5 import QtWidgets, QtCore
from PyQt5.QtCore import Qt
import pyqtgraph.opengl as gl

from threading import Thread, Event
import time
from time import sleep
import datetime

from common import fbx_tools as fbx  # Added for FBX exporting

config = {
    "synthesis": None,
    "sender": None,
    "update_interval": 0.02, # 50 Hz matching your dataset
    "view_min": np.array([-100, -100, -100], dtype=np.float32),
    "view_max": np.array([100, 100, 100], dtype=np.float32),
    "view_ele": 90,
    "view_azi": -90,
    "view_dist": 250,
    "view_line_width": 2.0,
    "osc_ip": "127.0.0.1",
    "osc_port": 9005,
    "mocap_fps": 50
}

class PoseCanvasUpdater(QtCore.QObject):
    request_canvas_update = QtCore.pyqtSignal()

class CustomGLViewWidget(gl.GLViewWidget):
    def __init__(self, *args, **kwargs):
        kwargs['rotationMethod'] = 'quaternion'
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
        self.mocap_fps = config.get("mocap_fps", 50)
        
        self.synth_pose_wpos = None
        self.synth_pose_wrot = None
        self.synth_pose_lrot = None
        
        # Build edge list manually from the skeleton in synthesis
        self.edges = []
        if hasattr(self.synthesis, 'joint_children'):
            for pI in range(len(self.synthesis.joint_children)):
                for cI in self.synthesis.joint_children[pI]:
                    self.edges.append([pI, cI])
        
        self.pose_thread_interval = config["update_interval"]
        self.view_dist = config["view_dist"]
        self.view_azi = config["view_azi"]
        self.view_ele = config["view_ele"]
        self.view_line_width = config["view_line_width"]
        
        # Recording state
        self.is_recording = False
        self.record_buffer_pos = []
        self.record_buffer_rot = []
        
        # dynamic canvas
        self.pose_canvas = CustomGLViewWidget()
        self.pose_canvas_lines = gl.GLLinePlotItem()
        self.pose_canvas_points = gl.GLScatterPlotItem()
        self.pose_canvas.addItem(self.pose_canvas_lines)
        self.pose_canvas.addItem(self.pose_canvas_points)
        self.pose_canvas.setCameraParams(distance=self.view_dist, azimuth=self.view_azi, elevation=self.view_ele)

        # Buttons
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
        self.q_button_grid.addWidget(self.q_start_buttom)
        self.q_button_grid.addWidget(self.q_stop_buttom)
        self.q_button_grid.addWidget(self.q_record_button)
        self.q_button_grid.addWidget(self.q_exit_button)

        # Controls (OSC + MDN sampling parameters)
        self.q_controls_layout = QtWidgets.QFormLayout()
        expanding_policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        
        self.q_osc_ip = QtWidgets.QLineEdit(config.get("osc_ip", "127.0.0.1"))
        self.q_osc_ip.setSizePolicy(expanding_policy)
        self.q_osc_ip.textChanged.connect(self.change_osc_ip)
        self.q_controls_layout.addRow("OSC Send IP:", self.q_osc_ip)
        
        self.q_osc_port = QtWidgets.QSpinBox()
        self.q_osc_port.setRange(1024, 65535)
        self.q_osc_port.setValue(config.get("osc_port", 9005))
        self.q_osc_port.setSizePolicy(expanding_policy)
        self.q_osc_port.valueChanged.connect(self.change_osc_port)
        self.q_controls_layout.addRow("OSC Send Port:", self.q_osc_port)

        self.q_pi_temp = QtWidgets.QDoubleSpinBox()
        self.q_pi_temp.setRange(0.1, 2.5)
        self.q_pi_temp.setSingleStep(0.1)
        self.q_pi_temp.setValue(float(self.synthesis.pi_temperature))
        self.q_pi_temp.setSizePolicy(expanding_policy)
        self.q_pi_temp.valueChanged.connect(self.change_pi_temp)
        self.q_controls_layout.addRow("MDN PI Temp:", self.q_pi_temp)

        self.q_gauss_temp = QtWidgets.QDoubleSpinBox()
        self.q_gauss_temp.setRange(0.0, 2.0)
        self.q_gauss_temp.setSingleStep(0.1)
        self.q_gauss_temp.setValue(float(self.synthesis.gaussian_temperature))
        self.q_gauss_temp.setSizePolicy(expanding_policy)
        self.q_gauss_temp.valueChanged.connect(self.change_gauss_temp)
        self.q_controls_layout.addRow("MDN Gauss Temp:", self.q_gauss_temp)

        self.q_top_p = QtWidgets.QDoubleSpinBox()
        self.q_top_p.setRange(0.5, 1.0)      # 1.0 disables top-p filtering
        self.q_top_p.setSingleStep(0.05)
        self.q_top_p.setValue(float(self.synthesis.top_p))
        self.q_top_p.setSizePolicy(expanding_policy)
        self.q_top_p.valueChanged.connect(self.change_top_p)
        self.q_controls_layout.addRow("MDN TopP:", self.q_top_p)

        scroll_widget = QtWidgets.QWidget()
        scroll_widget.setLayout(self.q_controls_layout)
        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setMinimumWidth(260)

        self.q_grid = QtWidgets.QGridLayout()
        self.q_grid.addWidget(self.pose_canvas, 0, 0)
        self.q_grid.addWidget(scroll_area, 0, 1, 2, 1)
        self.q_grid.addLayout(self.q_button_grid, 1, 0)
        
        self.q_grid.setRowStretch(0, 1)
        self.q_grid.setRowStretch(1, 0)
        self.q_grid.setColumnStretch(0, 1)
        self.q_grid.setColumnStretch(1, 0)
        
        self.setLayout(self.q_grid)
        self.setGeometry(50, 50, 512 + 300, 612)
        self.setWindowTitle("Motion Duet")

        self.poseCanvasUpdater = PoseCanvasUpdater()
        self.poseCanvasUpdater.request_canvas_update.connect(self.update_pose_plot)
        
    # --- Parameter handlers ---
    def change_pi_temp(self, val):
        self.synthesis.pi_temperature = float(val)

    def change_gauss_temp(self, val):
        self.synthesis.gaussian_temperature = float(val)

    def change_top_p(self, val):
        self.synthesis.top_p = float(val)

    def change_osc_ip(self, text):
        self.sender.config["ip"] = text
        if hasattr(self.sender, 'client'):
            try:
                from pythonosc import udp_client
                self.sender.client = udp_client.SimpleUDPClient(text, self.q_osc_port.value())
            except ImportError:
                pass

    def change_osc_port(self, val):
        self.sender.config["port"] = val
        if hasattr(self.sender, 'client'):
            try:
                from pythonosc import udp_client
                self.sender.client = udp_client.SimpleUDPClient(self.q_osc_ip.text(), val)
            except ImportError:
                pass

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
        filename = f"recorded_duet_motion_{timestamp}.fbx"

        from common.mocap_tools import Mocap_Tools
        from common.fbx_tools import FBX_Tools

        mocap_t = Mocap_Tools()
        fbx_t = FBX_Tools()

        rot_seq = getattr(self.synthesis, "rot_sequence", [0, 1, 2])
        skeleton = getattr(self.synthesis, "skeleton", None)
        if skeleton is None:
            print("Error: synthesis has no skeleton, cannot save recording.")
            return

        rot_local_quat = np.array(self.record_buffer_rot)   # (frames, J, 4)
        pos_local = np.array(self.record_buffer_pos)        # (frames, J, 3)

        try:
            rot_local_euler = mocap_t.quat_to_euler(rot_local_quat, rot_seq)

            dataset = {
                "frame_rate": float(self.mocap_fps),
                "rot_sequence": rot_seq,
                "skeleton": skeleton,
                "motion": {
                    "pos_local": pos_local,
                    "rot_local": rot_local_quat,
                    "rot_local_euler": rot_local_euler
                }
            }

            fbx_data = mocap_t.mocap_to_fbx([dataset])
            fbx_t.write(fbx_data, filename)
            print(f"Successfully saved recording to: {filename}")
        except Exception as e:
            print(f"Error saving FBX file: {e}")

    def exit_application(self):
        if hasattr(self, 'pose_thread_event') and not self.pose_thread_event.is_set():
            self.stop()
        self.close()

    def start(self):
        self.pose_thread_event = Event()
        self.pose_thread = Thread(target = self.update)
        self.pose_thread.start()
        
    def stop(self):
        self.pose_thread_event.set()
        self.pose_thread.join()
                
    def update(self):
        while self.pose_thread_event.is_set() == False:
            start_time = time.time()            

            self.update_pred_seq()
            self.poseCanvasUpdater.request_canvas_update.emit() 
            self.update_osc()
            
            end_time = time.time()   
            next_update_interval = max(self.pose_thread_interval - (end_time - start_time), 0.0)
            sleep(next_update_interval)
            
    def update_pred_seq(self):
        # Trigger the transformer only if new OSC data arrived
        self.synthesis.update()       
        self.synth_pose_wpos = getattr(self.synthesis, 'synth_pose_wpos', None)
        self.synth_pose_wrot = getattr(self.synthesis, 'synth_pose_wrot', None)
        self.synth_pose_lrot = getattr(self.synthesis, 'synth_pose_lrot', None)
        
    def update_osc(self):
        if self.synth_pose_wpos is None or self.synth_pose_wrot is None:
            return

        # convert from left handed bvh coordinate system to right handed standard coordinate system
        self.synth_pose_wpos_rh = np.copy(self.synth_pose_wpos)
        self.synth_pose_wpos_rh[:, 0] = self.synth_pose_wpos[:, 0] / 100.0
        self.synth_pose_wpos_rh[:, 1] = -self.synth_pose_wpos[:, 2] / 100.0
        self.synth_pose_wpos_rh[:, 2] = self.synth_pose_wpos[:, 1] / 100.0

        self.synth_pose_wrot_rh = np.copy(self.synth_pose_wrot)
        self.synth_pose_wrot_rh[:, 1] = self.synth_pose_wrot[:, 1]
        self.synth_pose_wrot_rh[:, 2] = -self.synth_pose_wrot[:, 3]
        self.synth_pose_wrot_rh[:, 3] = self.synth_pose_wrot[:, 2]
        
        # Dispatch the predicted pose out over OSC
        self.sender.send("/mocap/0/joint/pos_world", self.synth_pose_wpos_rh)
        self.sender.send("/mocap/0/joint/rot_world", self.synth_pose_wrot_rh)

        # Buffer frames when recording
        if self.is_recording:
            if self.synthesis.synth_pose_lpos is not None and self.synthesis.synth_pose_lrot is not None:
                self.record_buffer_pos.append(np.copy(self.synthesis.synth_pose_lpos))
                self.record_buffer_rot.append(np.copy(self.synthesis.synth_pose_lrot))

    def update_pose_plot(self):
        if self.synth_pose_wpos is None:
            return

        pose = self.synth_pose_wpos
        lines_data = pose[np.array(self.edges).flatten()]
        
        self.pose_canvas_lines.setData(pos=lines_data, mode="lines", color=(1.0, 1.0, 1.0, 0.5), width=self.view_line_width)
        self.pose_canvas_points.setData(pos=pose, color=(1.0, 1.0, 1.0, 0.5))