import threading
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from dexarm import DexArm, RobotError, RAIL_HOME_COMMAND, RAIL_HOME_END_MARKERS
from test_recorder import SerialStub, RAIL_PROFILE_REPLIES


class RailTests(unittest.TestCase):
    def arm(self, extra=None):
        replies = {command: ["ok"] for command in ("M18", "M1112", "M400", RAIL_HOME_COMMAND, "G90", "M82", "G1 E10.000 F2000", "G1 E0.000 F2000")}
        replies.update({"M115": ["MACHINE_TYPE:Rotrics DexArm", "ok"], "M2006": ["E home:Yes", "ok"]})
        replies.update(RAIL_PROFILE_REPLIES)
        replies.update(extra or {})
        stub = SerialStub(replies)
        arm = DexArm(factory=lambda *a, **kw: stub, timeout=0.02)
        with patch("dexarm.time.sleep"):
            arm.connect("COM9")
        return arm, stub

    def test_home_then_bounded_jog_waits_for_completion(self):
        arm, stub = self.arm()
        arm.home_arm()
        arm.home_rail()
        self.assertEqual(arm.jog_rail(10), 10)
        self.assertEqual(arm.jog_rail(-10), 0)
        profile = ["M84 S0", "M204 R40", "M205 E5", "M503"]
        self.assertEqual(stub.commands, ["M115", "M1112", "M400", *profile, "M2005 X30 Y10 Z60 E60", "M400", "M2006", *profile, "G21", "G90", "M82", "G1 E10.000 F2000", "M400", *profile, "G21", "G90", "M82", "G1 E0.000 F2000", "M400"])

    def test_high_retract_acceleration_cannot_silently_reach_homing(self):
        arm, stub = self.arm({"M503": ["echo: M204 P10 R2000 T10", "echo: M205 E20", "ok"]})
        arm.home_arm()
        with self.assertRaisesRegex(RobotError, "settings were not confirmed"):
            arm.home_rail()
        self.assertNotIn(RAIL_HOME_COMMAND, stub.commands)
        self.assertTrue(arm.motion_fault)

    def test_ack_only_firmware_needs_physical_observation_after_complete_trace(self):
        fixture = json.loads((Path(__file__).parent / "fixtures/firmware_v2_2_5_home.json").read_text(encoding="utf-8"))
        arm, stub = self.arm({command: [chunk.encode() for chunk in chunks] for command, chunks in fixture.items()})
        arm.home_arm()
        with self.assertRaisesRegex(RobotError, "actually reached"):
            arm.home_rail()
        self.assertTrue(arm.rail_home_pending)
        self.assertIsNone(arm.rail_position)
        with self.assertRaises(RobotError):
            arm.jog_rail(1)
        arm.confirm_observed_rail_home()
        self.assertEqual(arm.rail_position, 0)
        self.assertFalse(arm.motion_fault)
        self.assertFalse(arm.rail_home_pending)
        # A firmware that never reports home cannot negate operator observation
        # simply by repeating its acknowledgement-only response.
        arm.read_rail_status()
        self.assertEqual(arm.rail_position, 0)
        stub.replies["M2006"] = ["E home:No", "ok"]
        arm.read_rail_status()
        self.assertIsNone(arm.rail_position)
        self.assertFalse(arm.rail_home_observed)

    def test_incomplete_or_negative_homing_cannot_be_confirmed(self):
        for replies in ({RAIL_HOME_COMMAND: ["Move Away E Axis 2 end", "ok"], "M2006": ["ok"]},
                        {RAIL_HOME_COMMAND: [*RAIL_HOME_END_MARKERS, "ok"], "M2006": ["E home:No", "ok"]}):
            arm, stub = self.arm(replies)
            arm.home_arm()
            with self.assertRaises(RobotError):
                arm.home_rail()
            with self.assertRaises(RobotError):
                arm.confirm_observed_rail_home()
            self.assertIsNone(arm.rail_position)

    def test_later_negative_or_malformed_status_revokes_operator_confirmation(self):
        for observed in (False, True):
            for reply in (["E home:No", "ok"], ["E home:Yes", "E home:No", "ok"],
                          ["E home:invalid", "ok"]):
                with self.subTest(observed=observed, reply=reply):
                    arm, stub = self.arm({RAIL_HOME_COMMAND: [*RAIL_HOME_END_MARKERS, "ok"],
                                          "M2006": ["ok"]})
                    arm.home_arm()
                    with self.assertRaises(RobotError):
                        arm.home_rail()
                    if observed:
                        arm.confirm_observed_rail_home()
                    stub.replies["M2006"] = reply
                    arm.read_rail_status()
                    self.assertIsNone(arm.rail_position)
                    self.assertFalse(arm.rail_home_pending)
                    self.assertFalse(arm.rail_home_observed)
                    with self.assertRaises(RobotError):
                        arm.confirm_observed_rail_home()
                    with self.assertRaises(RobotError):
                        arm.jog_rail(1)

    def test_missing_homing_and_teaching_block_motion(self):
        arm, stub = self.arm()
        for action in (arm.home_rail, lambda: arm.jog_rail(10)):
            with self.assertRaises(RobotError):
                action()
        self.assertEqual(stub.commands, ["M115"])
        arm.home_arm()
        arm.home_rail()
        arm.start_teaching()
        self.assertFalse(arm.arm_homed)
        self.assertIsNone(arm.rail_position)
        before = list(stub.commands)
        for action in (arm.home_arm, arm.home_rail, lambda: arm.jog_rail(10)):
            with self.assertRaises(RobotError):
                action()
        self.assertEqual(stub.commands, before)

    def test_homing_requires_positive_firmware_confirmation(self):
        for reply in (["E home:No", "ok"], ["ok"], ["E home:Yes please", "ok"],
                      ["E home:Yes", "E home:No", "ok"]):
            arm, stub = self.arm({"M2006": reply})
            arm.home_arm()
            with self.assertRaisesRegex(RobotError, "M2006 reply:"):
                arm.home_rail()
            self.assertIsNone(arm.rail_position)
            self.assertTrue(arm.connected)
            self.assertNotIn("M112", stub.commands)
            before = list(stub.commands)
            for action in (arm.home_arm, arm.home_rail, arm.start_teaching,
                           lambda: arm.jog_rail(1), lambda: arm.query("G1 E1 F2000")):
                with self.assertRaises(RobotError):
                    action()
            self.assertEqual(stub.commands, before)
            # A status check is still possible but cannot unlock a failed home.
            stub.replies["M2006"] = ["E home:Yes", "ok"]
            self.assertEqual(arm.read_rail_status(), ["E home:Yes"])
            self.assertTrue(arm.motion_fault)
            self.assertIsNone(arm.rail_position)

    def test_fragmented_home_reply_does_not_trigger_false_stop(self):
        # Synthetic USB timing regression, not a captured device transcript.
        # Previously readline's partial E home:Yes was treated as separate lines.
        arm, stub = self.arm({"M2006": [b"E ho", b"", b"me:Y", b"es\r", b"\n", b"o", b"k\r\n"]})
        arm.home_arm()
        self.assertEqual(arm.home_rail(), 0)
        self.assertTrue(arm.connected)
        self.assertNotIn("M112", stub.commands)

    def test_firmware_fault_during_rail_home_still_stops(self):
        arm, stub = self.arm({RAIL_HOME_COMMAND: ["Error:Printer halted. kill() called!"]})
        arm.home_arm()
        with self.assertRaisesRegex(RobotError, "Printer halted"):
            arm.home_rail()
        self.assertFalse(arm.connected)
        self.assertEqual(stub.commands[-1], "M112")
        self.assertNotIn("M2006", stub.commands)

    def test_unfinished_motion_stops_before_reading_home_status(self):
        arm, stub = self.arm()
        arm.home_arm()
        stub.replies["M400"] = []
        original_query = arm.query
        # Shorten only the simulated timeout; exercise the real timeout path.
        arm.query = lambda command, timeout=None: original_query(command, timeout=0.02)
        with self.assertRaisesRegex(RobotError, "No acknowledgement for M400"):
            arm.home_rail()
        self.assertFalse(arm.connected)
        self.assertEqual(stub.commands[-1], "M112")
        self.assertNotIn("M2006", stub.commands)

    def test_status_query_never_homes_or_moves_and_invalidates_lost_home(self):
        arm, stub = self.arm()
        self.assertEqual(arm.read_rail_status(), ["E home:Yes"])
        self.assertIsNone(arm.rail_position)
        self.assertEqual(stub.commands, ["M115", "M2006"])
        arm.home_arm()
        arm.home_rail()
        stub.replies["M2006"] = ["E home:No", "ok"]
        arm.read_rail_status()
        self.assertIsNone(arm.rail_position)
        self.assertTrue(arm.motion_fault)
        self.assertTrue(arm.connected)

    def test_bounds_and_nonfinite_moves_send_nothing(self):
        arm, stub = self.arm()
        arm.home_arm()
        arm.home_rail()
        before = list(stub.commands)
        for distance in (-1, 0, 26, float("nan"), float("inf")):
            with self.subTest(distance=distance), self.assertRaises(RobotError):
                arm.jog_rail(distance)
        arm.rail_position = 1000
        with self.assertRaises(RobotError):
            arm.jog_rail(1)
        self.assertEqual(stub.commands, before)

    def test_error_during_move_stops_and_invalidates_position(self):
        arm, stub = self.arm({"G1 E10.000 F2000": ["Error:halted"]})
        arm.home_arm()
        arm.home_rail()
        with self.assertRaises(RobotError):
            arm.jog_rail(10)
        self.assertFalse(arm.connected)
        self.assertFalse(arm.arm_homed)
        self.assertIsNone(arm.rail_position)
        self.assertEqual(stub.commands[-1], "M112")

    def test_emergency_stop_interrupts_pending_homing(self):
        arm, stub = self.arm({"M1112": []})
        errors = []
        started = threading.Event()
        original_write = stub.write
        def write(data):
            original_write(data)
            if data.startswith(b"M1112"):
                started.set()
        stub.write = write
        def home():
            try:
                arm.home_arm()
            except Exception as error:
                errors.append(error)
        worker = threading.Thread(target=home)
        worker.start()
        self.assertTrue(started.wait(1))
        arm.emergency_stop()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertTrue(errors)
        self.assertFalse(arm.connected)
        self.assertFalse(arm.arm_homed)
        self.assertEqual(stub.commands[-1], "M112")


if __name__ == "__main__":
    unittest.main()
