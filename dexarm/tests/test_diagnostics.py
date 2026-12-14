import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diagnostic_log import DiagnosticLog
from dexarm import DexArm, RobotError, RAIL_HOME_COMMAND, parse_rail_status
from test_recorder import SerialStub, RAIL_PROFILE_REPLIES


class DiagnosticTests(unittest.TestCase):
    def test_captured_v225_reports_do_not_invent_a_home_status(self):
        fixture = json.loads((Path(__file__).parent / "fixtures/firmware_v2_2_5_diagnostics.json").read_text(encoding="utf-8"))
        stub = SerialStub({command: [chunk.encode() for chunk in chunks] for command, chunks in fixture.items()})
        arm = DexArm()
        arm.ser, arm.identity = stub, "DexArm V2.2.5"
        report = arm.read_diagnostics()
        self.assertIsNone(parse_rail_status(report["M2006"]))
        self.assertIsNone(arm.rail_position)
        self.assertIn("Testing E connection... OK", report["M122"])
        self.assertIn("echo:  M204 P10.00 R2000.00 T10.00", report["M503"])
        self.assertEqual(stub.commands, ["M2006", "M122", "M503"])

    def test_diagnostic_reports_do_not_move_or_change_settings(self):
        stub = SerialStub({"M2006": ["E home:No", "ok"],
                           "M122": ["Driver error\tfalse\tfalse\tfalse\tfalse", "Testing E connection... OK", "ok"],
                           "M503": ["echo:  M92 X80 Y80 Z80 E170.40", "ok"]})
        arm = DexArm()
        arm.ser, arm.identity = stub, "DexArm"
        arm.motion_fault = "Unconfirmed home"
        reports = arm.read_diagnostics()
        self.assertEqual(stub.commands, ["M2006", "M122", "M503"])
        self.assertIn("Driver error", reports["M122"][0])
        self.assertTrue(arm.connected)
        self.assertEqual(arm.motion_fault, "Unconfirmed home")
        self.assertIsNone(arm.rail_position)

    def test_unconfirmed_home_retains_raw_reply_after_later_success_and_close(self):
        with tempfile.TemporaryDirectory() as directory:
            log = DiagnosticLog(directory)
            stub = SerialStub({**RAIL_PROFILE_REPLIES, "M115": ["Rotrics DexArm", "ok"], "M1112": ["ok"],
                               "M400": ["ok"], RAIL_HOME_COMMAND: ["ok"],
                               "M2006": ["E home:No", "ok"]})
            arm = DexArm(factory=lambda *a, **kw: stub, diagnostics=log)
            with patch("dexarm.time.sleep"):
                arm.connect("TEST")
            arm.home_arm()
            with self.assertRaises(RobotError):
                arm.home_rail()
            saved_error = log.last_error
            stub.replies["M2006"] = ["E home:Yes", "ok"]
            arm.read_rail_status()
            arm.close()
            self.assertEqual(log.last_error, saved_error)
            self.assertIn("E home:No", saved_error)
            records = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(r["event"] == "RX" and r["data"] == "E home:No\r\n" for r in records))
            self.assertTrue(any(r["event"] == "ERROR" and r.get("replies") == ["E home:No"] for r in records))
            self.assertNotIn("M112", stub.commands)

    def test_log_write_failure_cannot_prevent_emergency_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            blocked = Path(directory) / "not-a-directory"
            blocked.write_text("blocked", encoding="utf-8")
            log = DiagnosticLog(blocked)
            arm = DexArm(diagnostics=log)
            stub = SerialStub({})
            arm.ser = stub
            arm.emergency_stop()
            self.assertEqual(stub.commands, ["M112"])
            self.assertFalse(arm.connected)
            self.assertIn("Could not save log", log.report())
            self.assertIn("M112", log.report())

    def test_error_bytes_and_partial_reply_survive_timeout(self):
        log = DiagnosticLog()
        stub = SerialStub({"M2006": [b"E home:Y"]})
        arm = DexArm(timeout=0.01, diagnostics=log)
        arm.ser, arm.identity = stub, "DexArm"
        with self.assertRaises(RobotError):
            arm.read_rail_status()
        errors = [item for item in log.events if item["event"] == "ERROR"]
        self.assertEqual(errors[-1]["partial"], "E home:Y")
        self.assertFalse(arm.connected)


if __name__ == "__main__":
    unittest.main()
