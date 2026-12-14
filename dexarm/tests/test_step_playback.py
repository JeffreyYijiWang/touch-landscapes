import copy
import math
import unittest
from unittest.mock import patch

from dexarm import RobotError
from step_playback import StepPlayback
import test_playback
from test_playback import program
from workspace_limits import plan_program, invalid_transitions


class StepTests(unittest.TestCase):
    def test_preparing_moves_nothing_and_one_advance_includes_transits_only_to_next_target(self):
        arm, stub = test_playback.PlaybackTests().arm()
        stub.replies["M503"].insert(0, "echo:FRONT_MODULE_OFFSET109.50")
        doc = program()
        doc["points"] = [
            {"cartesian": {"x": 8.83, "y": 179.83, "z": -23.29}, "rail_mm": 35.},
            {"cartesian": {"x": 8.74, "y": 247.48, "z": -141.73}, "rail_mm": 60.},
            {"cartesian": {"x": 0., "y": 300., "z": 0.}, "rail_mm": 80.}]
        original = copy.deepcopy(doc)
        session = StepPlayback(arm, doc)
        self.assertFalse(any(c.startswith("G1") for c in stub.commands))
        self.assertEqual(session.total, 3)
        self.assertEqual(session.advance(), (1, 3))
        self.assertEqual(arm.rail_position, 35)
        self.assertEqual(session.advance(), (2, 3))
        self.assertEqual(arm.rail_position, 60)
        self.assertEqual(session.last_point["cartesian"]["z"], -127)
        self.assertEqual(len(session.groups[1]), 4)
        self.assertEqual(doc, original)
        arm.emergency_stop()
        with self.assertRaises(RobotError):
            session.advance()
        self.assertEqual(session.completed, 2)

    def test_repair_clamps_rail_and_routes_edge_poses(self):
        doc = program()
        doc["points"] = [{"cartesian": {"x": x, "y": 100., "z": z}, "rail_mm": rail}
                         for x, z, rail in [(300., 0., -10.), (-300., -127., 1100.)]]
        result = plan_program(doc)
        self.assertEqual(invalid_transitions(result["points"], {"x": 0, "y": 300, "z": 0}), [])
        targets = [p for p in result["points"] if not p.get("transit_waypoint")]
        self.assertEqual([p["rail_mm"] for p in targets], [0, 1000])
        self.assertEqual([p["original_rail_mm"] for p in targets], [-10, 1100])

    def test_bad_recording_cannot_be_guessed_or_send_motion(self):
        arm, stub = test_playback.PlaybackTests().arm()
        doc = program()
        doc["points"][0]["cartesian"]["x"] = float("nan")
        with self.assertRaises(RobotError):
            StepPlayback(arm, doc)
        self.assertEqual(stub.commands, [])
