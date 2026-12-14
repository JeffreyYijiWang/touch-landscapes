import copy
import math
import unittest

from dexarm import RobotError, validate_cartesian
from playback import replay, validate_program
import test_playback
from test_playback import program
from workspace_limits import fit_position, fit_program, plan_program, invalid_transitions, radial_limits, segment_within_limits, TABLE


class WorkspaceTests(unittest.TestCase):
    def test_captured_point_five_gets_checked_transits_without_moving_rail_early(self):
        doc = program()
        doc["points"] = [
            {"cartesian": {"x": 8.83, "y": 179.83, "z": -23.29}, "rail_mm": 35.},
            {"cartesian": {"x": 8.74, "y": 247.48, "z": -141.73}, "rail_mm": 60.}]
        original = copy.deepcopy(doc)
        fitted = fit_program(doc)
        self.assertEqual(fitted["range_fit"]["transitions_needing_waypoints"], [2])
        planned = plan_program(doc)
        self.assertEqual(invalid_transitions(planned["points"], {"x": 0., "y": 300., "z": 0.}), [])
        targets = [p for p in planned["points"] if not p.get("transit_waypoint")]
        self.assertEqual([p["cartesian"] for p in targets], [p["cartesian"] for p in fitted["points"]])
        transits = [p for p in planned["points"] if p.get("transit_waypoint")]
        self.assertTrue(transits)
        self.assertTrue(all(p["rail_mm"] == 35 for p in transits))
        self.assertTrue(all(p["cartesian"]["z"] >= -127 for p in planned["points"]))
        self.assertEqual(doc, original)
        self.assertEqual(plan_program(planned)["points"], planned["points"])
        arm, stub = test_playback.PlaybackTests().arm()
        stub.replies["M503"].insert(0, "echo:FRONT_MODULE_OFFSET109.50")
        self.assertEqual(replay(arm, planned), len(planned["points"]))
        self.assertEqual(arm.rail_position, 60)

    def test_z_floor_and_original_capture_regression(self):
        self.assertEqual(validate_cartesian({"x": 0, "y": 300, "z": -127})["z"], -127)
        with self.assertRaises(RobotError):
            validate_cartesian({"x": 0, "y": 300, "z": -127.001})
        result = fit_position({"x": 6.37, "y": 276.68, "z": -143.62})
        self.assertEqual(result, {"x": 6.37, "y": 276.68, "z": -127.})

    def test_captured_inner_limit_projects_radially_and_keeps_valid_point(self):
        source = {"x": 9.35, "y": 179.06, "z": -25.63}
        result = fit_position(source)
        self.assertAlmostEqual(math.hypot(result["x"], result["y"]), 193.91, places=2)
        self.assertAlmostEqual(result["x"] / result["y"], source["x"] / source["y"], places=4)
        self.assertEqual(result["z"], source["z"])
        valid = {"x": 11.09, "y": 328.49, "z": -125.69}
        self.assertEqual(fit_position(valid), valid)

    def test_rectangle_intersections_outer_limit_and_all_heights(self):
        for z in range(-150, 201):
            for x, y in ((0, 0), (500, 100), (-500, 500), (0, 500), (300, 100)):
                pos = fit_position({"x": x, "y": y, "z": z})
                validate_cartesian(pos)
                lo, hi = radial_limits(pos["z"])
                self.assertGreaterEqual(math.hypot(pos["x"], pos["y"]), lo-.001)
                self.assertLessEqual(math.hypot(pos["x"], pos["y"]), hi+.001)
        self.assertEqual(TABLE[0], [229.8, 125.8, -127.])
        self.assertEqual(TABLE[147], [191.8, 106.2, 167.])

    def test_copy_preserves_rail_original_and_removes_stale_encoders(self):
        doc = program()
        doc["points"][0].update(cartesian={"x": 9.35, "y": 179.06, "z": -143.62}, encoders={"x": 1})
        original = copy.deepcopy(doc)
        result = fit_program(doc)
        self.assertEqual(doc, original)
        point = result["points"][0]
        self.assertEqual(point["rail_mm"], 10)
        self.assertEqual(point["original_cartesian"], original["points"][0]["cartesian"])
        self.assertNotIn("encoders", point)
        self.assertNotIn("command", point)
        validate_program(result)
        for bad in (float("nan"), float("inf"), True, "0"):
            with self.assertRaises(RobotError):
                fit_position({"x": bad, "y": 300, "z": 0})

    def test_real_play_checks_tool_offset_before_any_motion(self):
        arm, stub = test_playback.PlaybackTests().arm()
        result = fit_program(program())
        with self.assertRaisesRegex(RobotError, "Tool settings do not match"):
            replay(arm, result)
        self.assertEqual(stub.commands, ["M503"])
        stub.replies["M503"].insert(0, "echo:FRONT_MODULE_OFFSET109.50")
        replay(arm, result)
        self.assertIn("G1 X5.000 Y300.000 Z0.000 F600", stub.commands)

    def test_below_floor_jog_and_replay_send_no_moves(self):
        arm, stub = test_playback.PlaybackTests().arm()
        stub.xyz["Z"] = -126
        with self.assertRaises(RobotError):
            arm.jog_arm("z", -5)
        self.assertFalse(any(c.startswith("G1") for c in stub.commands))
        stub.commands.clear()
        doc = program()
        doc["points"][0]["cartesian"]["z"] = -128
        with self.assertRaises(RobotError):
            replay(arm, doc)
        self.assertEqual(stub.commands, [])

    def test_valid_endpoints_can_have_invalid_chord_and_stop_before_motion(self):
        arm, stub = test_playback.PlaybackTests().arm()
        stub.replies["M503"].insert(0, "echo:FRONT_MODULE_OFFSET109.50")
        doc = program()
        doc["points"] = [{"cartesian": {"x": x, "y": 150., "z": 0.}, "rail_mm": 0.}
                         for x in (-150., 150.)]
        result = fit_program(doc)
        self.assertEqual(result["range_fit"]["transitions_needing_waypoints"], [2])
        with self.assertRaisesRegex(RobotError, "intermediate waypoints"):
            replay(arm, result)
        self.assertFalse(any(c.startswith("G1") for c in stub.commands))
        self.assertTrue(segment_within_limits({"x": 0, "y": 300, "z": 0},
                                             {"x": 0, "y": 300, "z": -127}))
