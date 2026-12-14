import gc
import tempfile
import time
import tkinter as tk
import unittest

from app import TeachApp
from dexarm import DexArm
from position_view import rail_screen_x
from test_recorder import SerialStub


class PositionViewTests(unittest.TestCase):
    def test_home_is_right_and_positive_positions_extend_left(self):
        self.assertEqual(rail_screen_x(0, 50, 950), 950)
        self.assertEqual(rail_screen_x(1000, 50, 950), 50)
        self.assertEqual(rail_screen_x(500, 50, 950), 500)

    def test_sensor_refresh_does_not_move_or_establish_home(self):
        serial = SerialStub({"M895": ["X:20 Y:300 Z:280", "ok"]})
        arm = DexArm(factory=lambda *a, **kw: serial)
        arm.ser, arm.identity = serial, "Rotrics DexArm"
        self.assertEqual(arm.read_visual_position()["z"], 280)
        self.assertEqual(serial.commands, ["M895"])
        self.assertIsNone(arm.rail_position)
        self.assertFalse(arm.arm_homed)
        self.assertEqual(arm.visual_sample[0]["x"], 20)
        arm.close()
        self.assertIsNone(arm.visual_sample)

    def test_visual_unknown_states_refresh_and_busy_gate(self):
        root = tk.Tk()
        root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as directory:
                app = TeachApp(root, demo=True, directory=directory)
                view = app.position_view
                self.assertIn("unknown", view.readout.get())
                app.arm.connect("DEMO")
                app.arm.rail_position = 250
                app.arm.position = {"x": 20., "y": 300., "z": 280.}
                app.busy = True
                app.refresh_visual_position()
                self.assertIsNone(app.arm.visual_sample)
                app.busy = False
                app.refresh_visual_position()
                deadline = time.monotonic() + 3
                while app.busy and time.monotonic() < deadline:
                    root.update()
                    time.sleep(.01)
                self.assertFalse(app.busy)
                self.assertIn("250.0 mm left", view.readout.get())
                self.assertIn("Z 280.0", view.readout.get())
                self.assertTrue(view.canvas.find_all())
                self.assertEqual(app.recording.points, [])
                app.arm.close()
                app.sync()
                self.assertIn("position unknown", view.readout.get())
                self.assertNotIn("Z 280", view.readout.get())
        finally:
            for callback in root.tk.call("after", "info"):
                root.after_cancel(callback)
            root.destroy()
        gc.collect()
