"""Tk integration test in demo mode; no serial ports are opened."""
import tempfile
import gc
import time
from types import SimpleNamespace
import tkinter as tk
import unittest
from unittest.mock import patch

from app import TeachApp
from dexarm import DexArm, RAIL_HOME_COMMAND
from test_recorder import SerialStub, RAIL_PROFILE_REPLIES


class UiTests(unittest.TestCase):
    def test_local_position_error_keeps_recording_recoverable(self):
        from dexarm import RobotError
        root = tk.Tk()
        root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as directory:
                app = TeachApp(root, demo=True, directory=directory)
                app.arm.connect("DEMO")
                app.arm.teaching = True
                app.recording_active = True
                app.results.put((app.generation, lambda _: None, None, RobotError("Invalid target")))
                app.poll()
                self.assertTrue(app.recording_active)
                self.assertFalse(app.record_button.instate(["disabled"]))
                self.assertFalse(app.finish_button.instate(["disabled"]))
                app.results.put((app.generation, lambda _: None, None, OSError("disk full")))
                app.poll()
                self.assertFalse(app.recording_active)
        finally:
            for callback in root.tk.call("after", "info"):
                root.after_cancel(callback)
            root.destroy()

    def tearDown(self):
        # Tk objects must be collected on the UI thread, not a later serial worker.
        gc.collect()

    def test_combined_button_recording_reload_and_replay(self):
        root = tk.Tk()
        root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as directory:
                app = TeachApp(root, demo=True, directory=directory)
                def settle():
                    deadline = time.monotonic() + 3
                    while app.busy and time.monotonic() < deadline:
                        root.update()
                        time.sleep(.01)
                    self.assertFalse(app.busy)
                app.connect_button.invoke()
                settle()
                app.path_clear.set(True)
                app.sync()
                app.home_arm_button.invoke()
                settle()
                app.home_rail_button.invoke()
                settle()
                app.start_button.invoke()
                settle()
                self.assertTrue(app.recording_active)
                self.assertEqual(len(app.recording.points), 1)
                app.arm_buttons[1].invoke()  # X+
                settle()
                app.teach_plus.invoke()
                settle()
                self.assertEqual(len(app.recording.points), 3)
                self.assertEqual(app.recording.points[-1]["cartesian"]["x"], 5)
                self.assertEqual(app.recording.points[-1]["rail_mm"], 10)
                app.finish_button.invoke()
                settle()
                self.assertFalse(app.recording_active)
                recording_path = str(app.recording.path)
                app.new_button.invoke()
                with patch("app.filedialog.askopenfilename", return_value=recording_path):
                    app.load_button.invoke()
                self.assertEqual(len(app.table.get_children()), 3)
                app.arm.position["x"] = 0
                app.arm.rail_position = 0
                app.play_button.invoke()
                settle()
                self.assertEqual(app.arm.position["x"], 0)
                for _ in range(3):
                    app.play_view.next_button.invoke()
                    settle()
                self.assertEqual(app.arm.position["x"], 5)
                self.assertEqual(app.arm.rail_position, 10)
                self.assertIn("Replay finished: 3", app.status.get())
                self.assertFalse(app.playing)
                self.assertNotEqual(str(app.recording.path), recording_path)
        finally:
            for callback in root.tk.call("after", "info"):
                root.after_cancel(callback)
            root.destroy()

    def test_stop_cannot_be_overwritten_by_late_worker_success(self):
        root = tk.Tk()
        root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as directory:
                app = TeachApp(root, demo=True, directory=directory)
                app.arm.connect("DEMO")
                generation = app.generation
                app.busy = app.playing = True
                app.stop()
                app.results.put((generation, lambda _: app.status.set("Replay finished"), 1, None))
                app.poll()
                self.assertIn("Stop sent", app.status.get())
                self.assertFalse(app.playing)
                self.assertFalse(app.arm.connected)
        finally:
            for callback in root.tk.call("after", "info"):
                root.after_cancel(callback)
            root.destroy()

    def test_home_error_stays_visible_and_status_check_cannot_unlock_motion(self):
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("Tk display unavailable")
        root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as directory:
                app = TeachApp(root, demo=True, directory=directory)
                stub = SerialStub({**RAIL_PROFILE_REPLIES, "M115": ["Rotrics DexArm", "ok"], "M1112": ["ok"],
                                   "M400": ["ok"], RAIL_HOME_COMMAND: ["ok"],
                                   "M2006": ["E home:No", "ok"]})
                app.arm = DexArm(factory=lambda *a, **kw: stub, diagnostics=app.diagnostics)
                with patch("dexarm.time.sleep"):
                    app.arm.connect("TEST")
                app.arm.home_arm()
                app.path_clear.set(True)
                app.sync()
                def settle():
                    deadline = time.monotonic() + 3
                    while app.busy and time.monotonic() < deadline:
                        root.update()
                        time.sleep(0.01)
                    self.assertFalse(app.busy)
                app.home_rail_button.invoke()
                settle()
                self.assertIn("E home:No", app.status.get())
                self.assertTrue(app.arm.connected)
                self.assertTrue(app.home_rail_button.instate(["disabled"]))
                self.assertTrue(app.plus_button.instate(["disabled"]))
                self.assertTrue(app.home_arm_button.instate(["disabled"]))
                stub.replies["M2006"] = ["E home:Yes", "ok"]
                app.rail_status_button.invoke()
                settle()
                self.assertIn("E home:Yes", app.status.get())
                self.assertIn("E home:No", app.diagnostics.last_error)
                self.assertIn("E home:No", app.diagnostic_text.get("1.0", "end"))
                self.assertIn("error saved", app.tabs.tab(app.diagnostics_tab, "text"))
                self.assertTrue(app.plus_button.instate(["disabled"]))
                self.assertEqual(stub.commands.count(RAIL_HOME_COMMAND), 1)
                self.assertNotIn("M112", stub.commands)
        finally:
            root.destroy()

    def test_connect_free_move_enter_capture_and_finish(self):
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("Tk display unavailable")
        root.withdraw()
        try:
            with tempfile.TemporaryDirectory() as directory:
                app = TeachApp(root, demo=True, directory=directory)

                def settle():
                    deadline = time.monotonic() + 3
                    while app.busy and time.monotonic() < deadline:
                        root.update()
                        time.sleep(0.01)
                    self.assertFalse(app.busy)

                self.assertTrue(app.record_button.instate(["disabled"]))
                app.connect_button.invoke()
                settle()
                self.assertTrue(app.arm.connected)
                app.path_clear.set(True)
                app.sync()
                self.assertTrue(app.home_rail_button.instate(["disabled"]))
                self.assertTrue(app.plus_button.instate(["disabled"]))
                app.home_arm_button.invoke()
                settle()
                app.home_rail_button.invoke()
                settle()
                self.assertEqual(app.arm.rail_position, 0)
                self.assertTrue(app.minus_button.instate(["disabled"]))
                app.plus_button.invoke()
                settle()
                self.assertEqual(app.arm.rail_position, 10)
                app.minus_button.invoke()
                settle()
                self.assertEqual(app.arm.rail_position, 0)
                self.assertTrue(app.teach_button.instate(["disabled"]))
                app.supported.set(True)
                app.sync()
                app.teach_button.invoke()
                settle()
                self.assertTrue(app.arm.teaching)
                self.assertTrue(app.plus_button.instate(["disabled"]))
                self.assertTrue(app.home_arm_button.instate(["disabled"]))
                # Enter must not record while interacting with a port selector.
                app.enter(SimpleNamespace(widget=app.ports))
                self.assertFalse(app.busy)
                event = SimpleNamespace(widget=app.record_button)
                app.enter(event)
                app.enter(event)  # OS key-repeat / held Enter
                settle()
                self.assertEqual(len(app.recording.points), 1)
                app.enter(event)  # Still held after the first request finished
                self.assertEqual(len(app.recording.points), 1)
                app.release_enter()
                app.last_capture = 0
                app.record_button.invoke()
                settle()
                self.assertEqual(len(app.recording.points), 2)
                self.assertEqual(len(app.table.get_children()), 2)
                self.assertTrue(app.recording.path.is_file())
                app.finish_button.invoke()
                settle()
                self.assertFalse(app.arm.teaching)
                self.assertTrue(app.record_button.instate(["disabled"]))
                prior = app.recording.path
                app.new_button.invoke()
                self.assertEqual(app.recording.points, [])
                self.assertTrue(prior.exists())
                app.connect_button.invoke()  # disconnect
                self.assertFalse(app.arm.connected)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
