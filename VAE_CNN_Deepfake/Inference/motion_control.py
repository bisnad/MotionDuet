import threading
import numpy as np

from pythonosc import dispatcher
from pythonosc import osc_server

config = {"synthesis": None,
          "gui": None,
          "ip": "127.0.0.1",
          "port": 9004}


class MotionControl():

    def __init__(self, config):
        self.synthesis = config["synthesis"]
        self.gui = config.get("gui")
        self.ip = config["ip"]
        self.port = config["port"]

        self.current_pos_local = None

        self.dispatcher = dispatcher.Dispatcher()

        # transfer control
        self.dispatcher.map("/synth/transfer", self.setTransfer)    # source, target (1 or 2)
        self.dispatcher.map("/synth/target", self.setTarget)        # target (1 or 2)
        self.dispatcher.map("/synth/smoothing", self.setSmoothing)  # alpha 0.01 .. 1.0

        # live motion input
        self.dispatcher.map("/mocap/0/joint/pos_local", self.receive_pos_local)
        self.dispatcher.map("/mocap/0/joint/rot_local", self.receive_rot_local)
        self.dispatcher.map("/mocap/0/joint/pos_world", self.receive_pos_world)
        self.dispatcher.map("/mocap/0/joint/rot_world", self.receive_rot_world)

        self.server = osc_server.ThreadingOSCUDPServer((self.ip, self.port), self.dispatcher)

    def start_server(self):
        self.server.serve_forever()

    def start(self):
        self.th = threading.Thread(target=self.start_server)
        self.th.start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        if hasattr(self, 'th') and self.th.is_alive():
            self.th.join()

    def setTransfer(self, address, *args):
        self.synthesis.set_transfer(int(args[0]), int(args[1]))

    def setTarget(self, address, *args):
        self.synthesis.set_transfer(self.synthesis.source_dancer, int(args[0]))

    def setSmoothing(self, address, *args):
        self.synthesis.set_smoothing(float(args[0]))

    def receive_pos_local(self, address, *args):
        self.current_pos_local = np.array(args, dtype=np.float32).reshape(-1, 3)

    def receive_rot_local(self, address, *args):
        rot_local = np.array(args, dtype=np.float32).reshape(-1, 4)
        if self.synthesis:
            self.synthesis.update_live_motion(self.current_pos_local, rot_local)

    def receive_pos_world(self, address, *args):
        pass

    def receive_rot_world(self, address, *args):
        pass