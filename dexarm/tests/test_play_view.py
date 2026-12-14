import copy
import gc
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from gelsight_capture import CaptureError

from app import TeachApp
from dexarm import DexArm, RAIL_HOME_COMMAND, RAIL_HOME_END_MARKERS
from recording import Recording
from test_playback import MovingSerial


class PlayTabTests(unittest.TestCase):
    def prepare_steps(self):
        self.app.arm.connect("DEMO")
        self.app.arm.home_arm()
        self.app.arm.home_rail()
        self.app.path_clear.set(True)
        self.app.play(document=self.doc)
        self.settle()

    def test_space_zero_key_repeat_and_typing_never_queue_extra_moves(self):
        self.prepare_steps()
        event = SimpleNamespace(widget=self.view.next_button, state=0)
        self.app.advance_key(event)
        self.app.advance_key(event)
        self.settle()
        self.app.advance_key(event)
        self.assertEqual(self.app.step_session.completed, 1)
        self.app.release_advance()
        self.app.advance_key(SimpleNamespace(widget=self.app.ports, state=0))
        self.assertEqual(self.app.step_session.completed, 1)
        self.app.advance_key(event)
        self.settle()
        self.assertEqual(self.app.step_session.completed, 2)
        self.assertTrue(self.app.playing)
        self.assertIn("CaptureKey", self.view.active()[1].bindtags())

    def test_enter_captures_without_advancing_and_error_keeps_current_step(self):
        self.prepare_steps()
        event = SimpleNamespace(widget=self.view.next_button, state=0)
        with patch.object(self.app.camera.__class__, "connected", new_callable=lambda: property(lambda _: True)), \
             patch.object(self.app.camera, "capture", return_value="test-image.png") as capture:
            self.app.enter(event)
            self.app.enter(event)
            self.settle()
            capture.assert_called_once()
            self.assertEqual(self.app.step_session.completed, 0)
            self.assertIn("test-image.png", self.app.image_status.get())
            self.app.release_enter()
            capture.side_effect = CaptureError("No fresh frame")
            self.app.enter(event)
            self.settle()
            self.assertTrue(self.app.playing)
            self.assertEqual(self.app.step_session.completed, 0)
            self.assertIn("No fresh frame", self.app.image_status.get())

    def test_explicit_startup_homes_then_waits_for_each_press(self):
        from startup_run import home_and_play
        with patch.object(self.app.arm, "home_arm", wraps=self.app.arm.home_arm) as home, \
             patch.object(self.app.arm, "move_arm", wraps=self.app.arm.move_arm) as move:
            home_and_play(self.app, self.doc, "DEMO")
            deadline = time.monotonic() + 8
            while self.app.step_session is None and time.monotonic() < deadline:
                self.root.update()
                time.sleep(.01)
            home.assert_called_once()
            move.assert_not_called()
            for _ in range(3):
                self.view.next_button.invoke()
                self.settle()
            self.assertIn("Replay finished", self.app.status.get())
            self.assertEqual(move.call_count, 3)

    def test_explicit_startup_cancelled_before_connect_does_not_move(self):
        from startup_run import home_and_play
        home_and_play(self.app, self.doc, "DEMO")
        self.assertTrue(self.app.stop_button.instate(["!disabled"]))
        self.app.stop_button.invoke()
        with patch.object(self.app.arm, "connect") as connect:
            deadline = time.monotonic() + .4
            while time.monotonic() < deadline:
                self.root.update()
                time.sleep(.01)
            connect.assert_not_called()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = TeachApp(self.root, demo=True, directory=self.temp.name)
        self.view = self.app.play_view
        recording = Recording(self.temp.name, simulated=True, include_rail=True)
        recording.points = [{"cartesian": {"x": x, "y": 300, "z": 0}, "rail_mm": i*10}
                            for i, x in enumerate((5, 10, 15))]
        self.doc = recording.document()

    def tearDown(self):
        for callback in self.root.tk.call("after", "info"):
            self.root.after_cancel(callback)
        self.root.destroy()
        self.temp.cleanup()
        del self.app, self.view, self.root
        gc.collect()

    def settle(self):
        deadline = time.monotonic() + 3
        while self.app.busy and time.monotonic() < deadline:
            self.root.update()
            time.sleep(.01)
        self.assertFalse(self.app.busy)

    def test_home_then_run_only_selected_rows_in_recorded_order(self):
        app, view = self.app, self.view
        view.add_program(self.doc, "First program")
        app.arm.connect("DEMO")
        app.path_clear.set(True)
        app.sync()
        self.assertTrue(view.run_all.instate(["disabled"]))
        view.home_button.invoke()
        self.settle()
        self.assertEqual(app.arm.position["x"], 0)  # Home never auto-runs.
        self.assertEqual(app.arm.rail_position, 0)
        self.assertTrue(view.run_selected.instate(["disabled"]))
        view.active()[1].selection_set(("2", "0"))
        app.sync()
        with patch.object(app.arm, "move_arm", wraps=app.arm.move_arm) as move:
            view.run_selected.invoke()
            self.settle()
            move.assert_not_called()
            view.next_button.invoke()
            self.settle()
            self.assertEqual(move.call_count, 1)
            view.next_button.invoke()
            self.settle()
            self.assertEqual([call.args[0]["x"] for call in move.call_args_list], [5, 15])
        self.assertEqual(app.arm.rail_position, 20)
        self.assertEqual(app.recording.points, [])
        self.assertIn("Replay finished: 2", app.status.get())

    def test_program_tabs_are_independent_snapshots(self):
        self.view.add_program(self.doc, "First")
        first = self.view.tabs.select()
        self.doc["points"][0]["cartesian"]["x"] = 99
        self.view.add_program(self.doc, "Second")
        self.assertEqual(self.view.selected_document(False)["points"][0]["cartesian"]["x"], 99)
        self.view.tabs.select(first)
        self.assertEqual(self.view.selected_document(False)["points"][0]["cartesian"]["x"], 5)
        self.view.select_all()
        self.assertEqual(len(self.view.selected_document(True)["points"]), 3)
        self.view.close_tab()
        self.assertEqual(len(self.view.programs), 1)
        self.assertEqual(self.app.recording.points, [])

    def test_fit_opens_review_copy_without_moving_or_changing_source(self):
        self.doc["points"][0]["cartesian"] = {"x": 9.35, "y": 179.06, "z": -143.62}
        original = copy.deepcopy(self.doc)
        self.view.add_program(self.doc, "Out of range")
        self.app.path_clear.set(True)
        with patch.object(self.app.arm, "move_arm") as move:
            self.view.fit_button.invoke()
            move.assert_not_called()
        fitted = self.view.selected_document(False)
        self.assertEqual(fitted["points"][0]["cartesian"]["z"], -127)
        self.assertEqual(fitted["points"][0]["rail_mm"], original["points"][0]["rail_mm"])
        self.assertEqual(len(self.view.programs), 2)
        self.assertEqual(self.doc, original)
        self.assertFalse(self.app.path_clear.get())
        self.assertIn("Adjusted 1", self.app.status.get())
        self.assertIn("adjusted", self.view.active()[1].item("0", "tags"))

    def test_unconfirmed_home_never_enables_or_starts_replay(self):
        stub = MovingSerial()
        stub.replies[RAIL_HOME_COMMAND] = [*RAIL_HOME_END_MARKERS, "ok"]
        stub.replies["M2006"] = ["ok"]
        self.app.arm = DexArm(factory=lambda *a, **kw: stub, diagnostics=self.app.diagnostics)
        with patch("dexarm.time.sleep"):
            self.app.arm.connect("TEST")
        self.view.add_program(self.doc, "Combined")
        self.app.path_clear.set(True)
        self.app.sync()
        self.view.home_button.invoke()
        self.settle()
        self.assertTrue(self.app.arm.rail_home_pending)
        self.assertIn("Arm homed", self.app.status.get())
        self.assertNotIn("Could not complete", self.app.status.get())
        self.assertEqual(self.app.diagnostics.last_error, "")
        self.assertTrue(self.view.run_all.instate(["disabled"]))
        self.assertFalse(any(command.startswith("G1 ") for command in stub.commands))
        self.assertTrue(self.view.confirm_button.instate(["!disabled"]))
        self.app.arm.close()

    def test_small_window_can_scroll_to_play_and_teach_footer(self):
        self.view.add_program(self.doc, "Layout test")
        self.root.geometry("800x600")
        self.root.deiconify()
        for page, button in ((self.view, self.view.run_selected),
                             (self.app.teach_page, self.app.play_button)):
            self.app.tabs.select(page)
            self.root.update()
            page.viewport.yview_moveto(1)
            page.viewport.xview_moveto(1)
            self.root.update()
            self.assertGreater(button.winfo_height(), 10)
            self.assertGreaterEqual(button.winfo_rooty(), page.viewport.winfo_rooty())
            self.assertLessEqual(button.winfo_rooty() + button.winfo_height(),
                                 page.viewport.winfo_rooty() + page.viewport.winfo_height())
            self.assertLessEqual(button.winfo_rootx() + button.winfo_width(),
                                 page.viewport.winfo_rootx() + page.viewport.winfo_width())
            stop = self.app.stop_button
            self.assertLessEqual(stop.winfo_rooty() + stop.winfo_height(),
                                 self.root.winfo_rooty() + self.root.winfo_height())
