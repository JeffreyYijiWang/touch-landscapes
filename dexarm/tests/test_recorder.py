import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from dexarm import DexArm, EncoderPosition, RobotError, parse_position
from recording import Recording


RAIL_PROFILE_REPLIES = {
    "M84 S0": ["ok"],
    "M204 R40": ["ok"], "M205 E5": ["ok"],
    "M503": ["echo:  M204 P10.00 R40.00 T10.00", "echo:  M205 X10.00 Y10.00 Z10.00 E5.00", "ok"],
    "G21": ["ok"],
}


class SerialStub:
    def __init__(self, replies):
        self.replies = replies
        self.pending = []
        self.commands = []
        self.is_open = True

    def write(self, data):
        command = data.decode().strip()
        self.commands.append(command)
        self.pending = list(self.replies.get(command, []))

    def readline(self):
        if self.pending:
            reply = self.pending.pop(0)
            return reply if isinstance(reply, bytes) else (reply + "\r\n").encode()
        time.sleep(0.001)
        return b""

    def reset_input_buffer(self):
        self.pending = []

    def close(self):
        self.is_open = False


class RecorderTests(unittest.TestCase):
    def arm(self, extra=None):
        stub = SerialStub({"M115": ["FIRMWARE_NAME:Marlin MACHINE_TYPE:Rotrics DexArm", "ok"],
                           "M18": ["ok"], "M893": ["M894 X23000 Y31000 Z12000", "ok"], **(extra or {})})
        arm = DexArm(factory=lambda *a, **kw: stub, timeout=0.02)
        with patch("dexarm.time.sleep"):
            arm.connect("COM9")
        return arm, stub

    def test_identity_required_before_any_motor_command(self):
        stub = SerialStub({"M115": ["unrelated device", "ok"]})
        arm = DexArm(factory=lambda *a, **kw: stub)
        with patch("dexarm.time.sleep"), self.assertRaises(RobotError):
            arm.connect("COM4")
        self.assertEqual(stub.commands, ["M115"])
        self.assertFalse(arm.connected)

    def test_connect_does_not_move_and_record_uses_fresh_encoders(self):
        arm, stub = self.arm()
        with self.assertRaises(RobotError):
            arm.record()
        arm.start_teaching()
        self.assertEqual(arm.record().command, "M894 X23000 Y31000 Z12000")
        arm.finish_teaching()
        self.assertEqual(stub.commands, ["M115", "M18", "M893"])
        self.assertFalse(arm.teaching)

    def test_generic_marlin_name_verifies_dexarm_versions_and_encoders(self):
        arm, stub = self.arm({
            "M115": ["FIRMWARE_NAME:Marlin 2.0.5.4 MACHINE_TYPE:3D Printer", "ok"],
            "M2010": ["Firmware V2.2.5", "ok"],
            "M2011": ["Hardware V3.2", "ok"],
        })
        self.assertTrue(arm.connected)
        self.assertIn("Firmware V2.2.5", arm.identity)
        self.assertEqual(stub.commands, ["M115", "M2010", "M2011", "M893"])
        self.assertFalse(arm.teaching)
        self.assertFalse(arm.arm_homed)

    def test_generic_printer_cannot_pass_with_missing_versions_or_encoders(self):
        for replacements in ({"M2010": ["ok"]}, {"M2011": ["Hardware unknown", "ok"]}, {"M893": ["ok"]}, {"M2010": ['echo:Unknown command: "M2010"', "ok"]}):
            replies = {"M115": ["FIRMWARE_NAME:Marlin 2.0.5.4 MACHINE_TYPE:3D Printer", "ok"],
                       "M2010": ["Firmware V2.2.5", "ok"], "M2011": ["Hardware V3.2", "ok"],
                       "M893": ["M894 X23000 Y31000 Z12000", "ok"], **replacements}
            stub = SerialStub(replies)
            arm = DexArm(factory=lambda *a, **kw: stub, timeout=0.02)
            with self.subTest(replacements=replacements), patch("dexarm.time.sleep"), self.assertRaises(RobotError):
                arm.connect("COM9")
            self.assertFalse(arm.connected)
            self.assertTrue(set(stub.commands) <= {"M115", "M2010", "M2011", "M893"})

    def test_timeout_closes_port_and_prevents_stale_acknowledgement(self):
        arm, stub = self.arm({"M18": []})
        with self.assertRaises(RobotError):
            arm.start_teaching()
        self.assertFalse(arm.connected)
        self.assertFalse(arm.teaching)
        stub.pending = ["ok"]
        with self.assertRaises(RobotError):
            arm.query("M893")

    def test_device_error_is_not_a_saved_position(self):
        arm, _ = self.arm({"M893": ["Error:100 Position Sensor Read Error", "ok"]})
        arm.start_teaching()
        with self.assertRaises(RobotError):
            arm.record()
        self.assertFalse(arm.connected)

    def test_stale_cartesian_and_invalid_sensor_values_are_rejected(self):
        for lines in [["X:1 Y:2 Z:3", "ok"], ["M894 X1 Y2"], ["M894 X65535 Y3 Z4"], ["M894 X-1 Y3 Z4"]]:
            with self.subTest(lines=lines), self.assertRaises(RobotError):
                parse_position(lines)

    def test_ack_without_encoder_data_disables_capture(self):
        arm, _ = self.arm({"M893": ["ok"]})
        arm.start_teaching()
        with self.assertRaises(RobotError):
            arm.record()
        self.assertFalse(arm.teaching)

    def test_atomic_autosave_and_copy_preserve_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            rec = Recording(directory)
            rec.append(EncoderPosition(1, 2, 3), "COM9")
            rec.append(EncoderPosition(4, 5, 6), "COM9")
            doc = json.loads(rec.path.read_text())
            self.assertEqual(len(doc["points"]), 2)
            self.assertEqual(doc["points"][1]["command"], "M894 X4 Y5 Z6")
            self.assertEqual(doc["units"], "encoder_ticks")
            self.assertFalse(rec.path.with_suffix(".json.tmp").exists())
            copy = Path(directory) / "copy.json"
            rec.export(copy)
            self.assertEqual(json.loads(copy.read_text()), doc)

    def test_failed_save_does_not_claim_success(self):
        with tempfile.TemporaryDirectory() as directory:
            rec = Recording(directory)
            with patch.object(rec, "write", side_effect=OSError("Disk full")), self.assertRaises(OSError):
                rec.append(EncoderPosition(1, 2, 3), "COM9")
            self.assertEqual(rec.points, [])

    def test_simulated_recording_is_labeled(self):
        self.assertTrue(Recording("unused", simulated=True).document()["simulated"])


if __name__ == "__main__":
    unittest.main()
