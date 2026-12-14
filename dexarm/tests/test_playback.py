import re
import copy
import tempfile
import unittest
from unittest.mock import patch

from dexarm import DexArm, EncoderPosition, RobotError, RAIL_HOME_COMMAND
from playback import replay, validate_program
from recording import Recording
from test_recorder import SerialStub, RAIL_PROFILE_REPLIES


class MovingSerial(SerialStub):
    def __init__(self):
        super().__init__({**copy.deepcopy(RAIL_PROFILE_REPLIES), "M115": ["Rotrics DexArm", "ok"],
                          "M1112": ["ok"], RAIL_HOME_COMMAND: ["ok"], "M2006": ["E home:Yes", "ok"],
                          "M400": ["ok"], "G90": ["ok"], "M82": ["ok"], "M17": ["ok"],
                          "M18 X Y Z": ["ok"], "M893": ["M894 X2000 Y2100 Z2200", "ok"]})
        self.xyz = {"X": 0., "Y": 300., "Z": 0.}
        self.e = 0.
        self.refuse_arm_move = False
        self.coordinate_offset = 0

    def write(self, data):
        command = data.decode().strip()
        if command == "M895":
            self.replies[command] = [" ".join(f"{a}:{v}" for a, v in self.xyz.items()), "ok"]
        elif command == "M114":
            self.replies[command] = [f"X:{self.xyz['X'] + self.coordinate_offset} Y:{self.xyz['Y']} Z:{self.xyz['Z']} E:{self.e}", "ok"]
        elif command.startswith("G1 "):
            fields = dict(re.findall(r"([XYZE])([-\d.]+)", command))
            if "E" in fields:
                self.e = float(fields["E"])
            elif not self.refuse_arm_move:
                self.xyz.update({axis: float(value) for axis, value in fields.items()})
            self.replies[command] = ["ok"]
        super().write(data)


def program(simulated=False):
    rec = Recording("unused", simulated=simulated, include_rail=True)
    rec.points = [{"cartesian": {"x": 5., "y": 300., "z": 0.}, "rail_mm": 10.,
                   "command": "M112\nM2005", "index": 1}]
    return rec.document()


class PlaybackTests(unittest.TestCase):
    def test_busy_g1_may_acknowledge_after_normal_three_second_timeout(self):
        arm, stub = self.arm()
        arm.timeout = 3
        elapsed = [0.]
        write, readline = stub.write, stub.readline
        def delayed_write(data):
            write(data)
            if data.startswith(b"G1 "):
                stub.pending = ["echo:busy: processing", "echo:busy: processing", "ok"]
        def delayed_read():
            if stub.commands[-1].startswith("G1 "):
                elapsed[0] += 2
            return readline()
        stub.write, stub.readline = delayed_write, delayed_read
        with patch("dexarm.time.monotonic", side_effect=lambda: elapsed[0]):
            replay(arm, program())
        self.assertGreater(elapsed[0], 3)
        self.assertTrue(arm.connected)
        self.assertNotIn("M112", stub.commands)

    def test_captured_xy_limit_reply_stops_playback_and_preserves_home(self):
        arm, stub = self.arm()
        doc = program()
        doc["points"][0]["cartesian"] = {"x": 9.35, "y": 179.06, "z": -25.63}
        doc["points"] *= 2
        write = stub.write
        def reject_move(data):
            command = data.decode().strip()
            if command.startswith("G1 X"):
                # Real V2.2.5 response: rejection followed by normal acknowledgment.
                stub.replies[command] = ["XY beyond limit.....", "ok"]
                SerialStub.write(stub, data)
            else:
                write(data)
        stub.write = reject_move
        with self.assertRaisesRegex(RobotError, "position 1.*9.35.*XY beyond limit"):
            replay(arm, doc)
        moves = [c for c in stub.commands if c.startswith("G1 ")]
        self.assertEqual(len(moves), 1)
        self.assertEqual(stub.commands[-1], "M400")
        self.assertNotIn("M112", stub.commands)
        self.assertTrue(arm.connected)
        self.assertTrue(arm.arm_homed)
        self.assertEqual(arm.rail_position, 0)
        self.assertIn("XY beyond limit", arm.diagnostics.last_error)
        with self.assertRaises(RobotError):
            arm.move_rail_to(10)

    def test_captured_negative_z_regression_record_hold_and_replay(self):
        # Actual M895 reply captured on 2026-12-03, previously rejected by -100.
        arm, stub = self.arm()
        stub.xyz = {"X": 11.09, "Y": 328.49, "Z": -125.69}
        arm.start_teaching(preserve_rail=True)
        encoders, position, rail = arm.capture_pose()
        self.assertEqual(position, {"x": 11.09, "y": 328.49, "z": -125.69})
        arm.hold_arm()
        with tempfile.TemporaryDirectory() as directory:
            rec = Recording(directory, include_rail=True)
            rec.append(encoders, "TEST", position, rail)
            replay(arm, rec.document())
        self.assertIn("G1 X11.090 Y328.490 Z-125.690 F600", stub.commands)

    def test_capture_and_hold_outside_jog_envelope_but_replay_blocks(self):
        arm, stub = self.arm()
        stub.xyz["Z"] = -175
        arm.start_teaching(preserve_rail=True)
        encoders, position, rail = arm.capture_pose()
        arm.hold_arm()
        self.assertFalse(arm.teaching)
        self.assertTrue(arm.arm_homed)
        self.assertEqual(position["z"], -175)
        doc = program()
        doc["points"][0]["cartesian"] = position
        stub.commands.clear()
        with self.assertRaises(RobotError):
            replay(arm, doc)
        self.assertEqual(stub.commands, [])

    def arm(self):
        stub = MovingSerial()
        arm = DexArm(factory=lambda *a, **kw: stub, timeout=.03)
        with patch("dexarm.time.sleep"):
            arm.connect("TEST")
        arm.home_arm()
        arm.home_rail()
        stub.commands.clear()
        return arm, stub

    def test_combined_pose_round_trip_and_generated_commands(self):
        arm, stub = self.arm()
        with tempfile.TemporaryDirectory() as directory:
            rec = Recording(directory, include_rail=True)
            enc, xyz, rail = arm.capture_pose()
            point = rec.append(enc, arm.port, xyz, rail)
            self.assertEqual(point["rail_mm"], 0)
            self.assertEqual(validate_program(rec.document())[0]["cartesian"], xyz)
        replay(arm, program())
        moves = [cmd for cmd in stub.commands if cmd.startswith("G1 ")]
        self.assertEqual(moves, ["G1 X5.000 Y300.000 Z0.000 F600", "G1 E10.000 F600"])
        self.assertNotIn("M112", stub.commands)
        self.assertEqual(arm.rail_position, 10)

    def test_bad_later_point_rejects_entire_program_before_hardware(self):
        arm, stub = self.arm()
        doc = program()
        doc["points"].append({"cartesian": {"x": 0, "y": 300, "z": 0}, "rail_mm": 1001})
        with self.assertRaises(RobotError):
            replay(arm, doc)
        self.assertEqual(stub.commands, [])

    def test_demo_unknown_units_nan_and_legacy_files_are_rejected(self):
        for change in ({"simulated": True}, {"simulated": "false"}, {"schema_version": 1},
                       {"cartesian_units": "inches"}, {"include_rail": "yes"}, {"rail_reference": "unknown"}):
            with self.subTest(change=change), self.assertRaises(RobotError):
                validate_program({**program(), **change})
        for value in (float("nan"), float("inf"), True, "5", -1, 1001):
            doc = program()
            doc["points"][0]["rail_mm"] = value
            with self.subTest(value=value), self.assertRaises(RobotError):
                validate_program(doc)

    def test_hand_guiding_holds_rail_and_resynchronizes_before_jogs(self):
        arm, stub = self.arm()
        arm.start_teaching(preserve_rail=True)
        self.assertIn("M18 X Y Z", stub.commands)
        self.assertNotIn("M18", stub.commands)
        self.assertEqual(arm.rail_position, 0)
        with self.assertRaises(RobotError):
            arm.jog_rail(10)
        stub.xyz["X"] = 20
        self.assertEqual(arm.capture_pose()[1]["x"], 20)
        arm.hold_arm()
        self.assertTrue(arm.arm_homed)
        self.assertFalse(arm.teaching)
        arm.jog_arm("x", 5)
        self.assertIn("G1 X25.000 Y300.000 Z0.000 F600", stub.commands)

    def test_changed_rail_coordinate_after_hold_locks_motion(self):
        arm, stub = self.arm()
        arm.rail_position = stub.e = 10
        arm.start_teaching(preserve_rail=True)
        stub.e = 0
        with self.assertRaisesRegex(RobotError, "Rail coordinate changed"):
            arm.hold_arm()
        self.assertIsNone(arm.rail_position)
        with self.assertRaises(RobotError):
            arm.jog_rail(1)

    def test_replay_requires_home_and_checks_all_targets(self):
        arm, stub = self.arm()
        arm.rail_position = None
        with self.assertRaises(RobotError):
            replay(arm, program())
        self.assertEqual(stub.commands, [])
        with self.assertRaises(RobotError):
            arm.move_arm({"x": 1000, "y": 300, "z": 0})
        self.assertEqual(stub.commands, [])

    def test_127_mm_move_is_bounded_and_waits_after_each_segment(self):
        arm, stub = self.arm()
        arm.move_rail_to(127)
        moves = [cmd for cmd in stub.commands if cmd.startswith("G1 E")]
        self.assertEqual(moves, [f"G1 E{v:.3f} F600" for v in (25, 50, 75, 100, 125, 127)])
        for cmd in moves:
            self.assertEqual(stub.commands[stub.commands.index(cmd) + 1], "M400")

    def test_stop_between_points_prevents_any_later_movement(self):
        arm, stub = self.arm()
        doc = program()
        doc["points"] *= 2
        with self.assertRaises(RobotError):
            replay(arm, doc, progress=lambda *args: arm.emergency_stop())
        self.assertEqual(stub.commands.count("G1 X5.000 Y300.000 Z0.000 F600"), 1)
        self.assertEqual(stub.commands[-1], "M112")
        self.assertFalse(arm.connected)

    def test_arm_target_mismatch_prevents_rail_movement(self):
        arm, stub = self.arm()
        stub.refuse_arm_move = True
        with self.assertRaisesRegex(RobotError, "did not reach"):
            replay(arm, program())
        self.assertFalse(any(cmd.startswith("G1 E") for cmd in stub.commands))
        self.assertTrue(arm.motion_fault)

    def test_stale_or_shifted_arm_coordinates_block_motion_before_dispatch(self):
        arm, stub = self.arm()
        stub.coordinate_offset = 50
        with self.assertRaisesRegex(RobotError, "do not match"):
            replay(arm, program())
        self.assertFalse(any(cmd.startswith("G1 ") for cmd in stub.commands))
        self.assertTrue(arm.motion_fault)

    def test_move_timeout_emergency_stops_before_next_axis_group(self):
        arm, stub = self.arm()
        stub.replies["M400"] = []
        query = arm.query
        arm.query = lambda command, timeout=None: query(command, timeout=.03)
        with self.assertRaises(RobotError):
            replay(arm, program())
        self.assertFalse(any(cmd.startswith("G1 E") for cmd in stub.commands))
        self.assertEqual(stub.commands[-1], "M112")

    def test_save_failure_does_not_append_combined_pose(self):
        rec = Recording("unused", include_rail=True)
        with patch.object(rec, "write", side_effect=OSError("disk full")), self.assertRaises(OSError):
            rec.append(EncoderPosition(1, 2, 3), "TEST", {"x": 0, "y": 300, "z": 0}, 10)
        self.assertEqual(rec.points, [])
