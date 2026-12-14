"""Bounded, acknowledged serial protocol for a hand-guided DexArm recorder."""
from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass

import serial
from serial.tools import list_ports

from diagnostic_log import DiagnosticLog


# Rotrics' documented defaults. All four parameters must be supplied together.
RAIL_HOME_COMMAND = "M2005 X30 Y10 Z60 E60"
RAIL_ACCELERATION_COMMAND = "M204 R40"
RAIL_JERK_COMMAND = "M205 E5"
RAIL_HOME_END_MARKERS = ("Home E Axis 1 fast end", "Move Away E Axis 1 end",
                         "Home E Axis 2 Slow end", "Move Away E Axis 2 end")


class RobotError(RuntimeError):
    pass


class HomeConfirmationRequired(RobotError):
    """Completed homing trace needs operator observation, not a firmware fault."""
    pass


@dataclass(frozen=True)
class EncoderPosition:
    x: int
    y: int
    z: int

    @property
    def command(self):
        return f"M894 X{self.x} Y{self.y} Z{self.z}"


def parse_cartesian(lines):
    number = r"([-+]?\d+(?:\.\d+)?)"
    for line in lines:
        match = re.match(r"(?:echo:\s*)?X:\s*" + number + r"\s+Y:\s*" + number +
                         r"\s+Z:\s*" + number + r"(?:\s|$)", line, re.I)
        if match:
            values = tuple(map(float, match.groups()))
            if all(math.isfinite(value) for value in values):
                return dict(zip("xyz", values))
    raise RobotError("No physical arm coordinates returned. No point was saved.")


def validate_cartesian(position):
    # App movement limits, not printer-bed limits or the full robot workspace.
    # The user's measured hand-guided Z=-125.69 is below the former -100 floor.
    bounds = {"x": (-300, 300), "y": (100, 400), "z": (-127, 167)}
    if not isinstance(position, dict) or set(position) != set(bounds):
        raise RobotError("A complete X/Y/Z arm position is required.")
    for axis, (low, high) in bounds.items():
        value = position[axis]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise RobotError(f"Arm {axis.upper()} must be within the app's {low}–{high} mm envelope.")
    return {axis: round(float(position[axis]), 3) for axis in bounds}


def parse_position(lines):
    """Only accept a complete encoder record, never cached M114 coordinates."""
    for line in lines:
        match = re.search(r"\bM894\s+X\s*:?[ ]*(\d+)\s+Y\s*:?[ ]*(\d+)\s+Z\s*:?[ ]*(\d+)\s*$", line, re.I)
        if match:
            values = tuple(map(int, match.groups()))
            if all(0 <= value < 65535 for value in values):
                return EncoderPosition(*values)
    raise RobotError("No valid encoder position returned. No point was saved.")


def available_ports():
    # Do not suggest Bluetooth or unrelated USB devices as a DexArm.
    return sorted((p for p in list_ports.comports()
                   if p.vid == 0x0483 and p.pid == 0x5740), key=lambda p: p.device)


def parse_rail_status(lines):
    """Only an unambiguous firmware Yes/No is meaningful; ok alone is not home."""
    values = []
    for line in lines:
        if re.match(r"(?:echo:\s*)?E\s+home:", line, re.I):
            match = re.fullmatch(r"(?:echo:\s*)?E\s+home:\s*(Yes|No)", line, re.I)
            if not match:
                return None
            values.append(match.group(1).lower() == "yes")
    return values[0] if values and all(value == values[0] for value in values) else None


class DexArm:
    def __init__(self, factory=serial.Serial, timeout=3.0, diagnostics=None):
        self.factory = factory
        self.timeout = timeout
        self.ser = None
        self.port = None
        self.identity = ""
        self.teaching = False
        self.arm_homed = False
        self.rail_position = None
        self.motion_fault = ""
        self.rail_home_pending = False
        self.rail_home_observed = False
        self.rail_preserved = False
        self.visual_sample = None
        self.diagnostics = diagnostics if diagnostics is not None else DiagnosticLog()
        self.cancelled = threading.Event()
        self.write_lock = threading.Lock()

    @property
    def connected(self):
        return self.ser is not None and self.ser.is_open

    def connect(self, port):
        self.close()
        self.cancelled.clear()
        self.diagnostics.record("CONNECT", port=port)
        try:
            self.ser = self.factory(port, 115200, timeout=0.1, write_timeout=1)
            self.port = port
            # Opening a USB CDC port can produce startup lines; wait before querying.
            time.sleep(0.35)
            self.ser.reset_input_buffer()
            lines = self.query("M115")
            identity = "\n".join(lines)
            if not re.search(r"dexarm|rotrics", identity, re.I):
                # Released DexArm firmware can retain Marlin's generic machine name.
                # Verify proprietary version replies and physical encoder data;
                # accepting any Marlin printer here would enable unsafe commands.
                if not re.search(r"FIRMWARE_NAME:\s*Marlin\b", identity, re.I):
                    raise RobotError("The port replied, but did not identify as a Rotrics/DexArm. Motors were not changed.")
                firmware = self.query("M2010")
                hardware = self.query("M2011")
                if not any(re.fullmatch(r"Firmware V\d+\.\d+\.\d+", line, re.I) for line in firmware) or not any(re.fullmatch(r"Hardware V\d+\.\d+", line, re.I) for line in hardware):
                    raise RobotError("The device did not return DexArm firmware and hardware versions. Motors were not changed.")
                parse_position(self.query("M893"))
                identity = "\n".join([identity, *firmware, *hardware])
            self.identity = identity
            self.motion_fault = ""
            self.diagnostics.record("VERIFIED", port=port, identity=identity)
            return identity
        except Exception as error:
            self.diagnostics.record("ERROR", operation="connect", message=str(error))
            self.close()
            raise

    def query(self, command, timeout=None):
        if not self.connected:
            raise RobotError("Connect the DexArm first.")
        arm_move = re.fullmatch(r"G1 X-?\d+\.\d{3} Y-?\d+\.\d{3} Z-?\d+\.\d{3} F(?:300|600|1000)", command)
        rail_move = re.fullmatch(r"G1 E\d+(?:\.\d{1,3})? F(?:300|600|1000|2000)", command)
        if command not in {"M115", "M2010", "M2011", "M18", "M18 X Y Z", "M17", "M84 S0", "M893", "M895", "M114", "M1112", RAIL_HOME_COMMAND, RAIL_ACCELERATION_COMMAND, RAIL_JERK_COMMAND, "M2006", "M122", "M503", "M400", "G21", "G90", "M82"} and not (arm_move or rail_move):
            raise RobotError("Unsupported controller command.")
        if command not in {"M115", "M2010", "M2011", "M893"} and not self.identity:
            raise RobotError("Verify the DexArm identity first.")
        if self.motion_fault and command not in {"M115", "M2010", "M2011", "M893", "M2006", "M122", "M503"}:
            raise RobotError(self.motion_fault)
        lines = []
        pending = b""
        connection = self.ser
        try:
            with self.write_lock:
                if self.cancelled.is_set():
                    raise RobotError("Action stopped. Reconnect and home again.")
                connection.write((command + "\r\n").encode("ascii"))
            self.diagnostics.record("TX", command=command)
            deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
            while time.monotonic() < deadline:
                if self.cancelled.is_set():
                    raise RobotError("Action stopped. Power cycle, reconnect and home again.")
                chunk = connection.readline()
                if not chunk:
                    continue
                # pyserial readline may time out in the middle of a USB reply.
                # Keep those bytes until the terminating newline arrives.
                self.diagnostics.record("RX", command=command, data=chunk.decode("utf-8", errors="replace"))
                pending += chunk
                if len(pending) > 8192:
                    raise RobotError(f"Oversized serial reply for {command}.")
                while b"\n" in pending:
                    raw, pending = pending.split(b"\n", 1)
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    # M122 includes labels such as 'Driver error'. A diagnostic
                    # label is not a firmware rejection; preserve it for review.
                    if re.search(r"^(?:echo:\s*)?(?:error\b|unknown command\b|!!|halted\b)|\bPrinter halted\b", line, re.I):
                        raise RobotError(f"DexArm rejected {command}: {line}")
                    if re.match(r"^ok(?:\s|$)", line, re.I):
                        if command == "M895":
                            try:
                                self.visual_sample = (parse_cartesian(lines), time.monotonic())
                            except RobotError:
                                self.visual_sample = None
                        return lines
                    lines.append(line)
            raise RobotError(f"No acknowledgement for {command}. Check USB/power and close Rotrics Studio's connection.")
        except Exception as error:
            self.diagnostics.record("ERROR", command=command, message=str(error), replies=lines,
                                    partial=pending.decode("utf-8", errors="replace"))
            # A late 'ok' must never acknowledge the next command after a timeout.
            if command in {"M1112", RAIL_HOME_COMMAND, "M400"} or command.startswith("G1 "):
                self.emergency_stop()
            self.close()
            raise

    def start_teaching(self, preserve_rail=False):
        self.require_motion_ready()
        if preserve_rail and (not self.arm_homed or self.rail_position is None):
            raise RobotError("Home the arm and rail before combined hand guiding.")
        if preserve_rail:
            self.query("M84 S0")
        self.arm_homed = False
        self.rail_preserved = preserve_rail
        if not preserve_rail:
            self.rail_position = None
            self.rail_home_pending = False
            self.rail_home_observed = False
        self.query("M18 X Y Z" if preserve_rail else "M18")
        self.teaching = True

    def read_visual_position(self):
        # Display physical sensor coordinates even outside the motion envelope.
        # This is a read only; drawing never grants permission to move there.
        return parse_cartesian(self.query("M895"))

    def hold_arm(self):
        if not self.connected or not self.teaching or self.motion_fault:
            raise RobotError("Enable hand guiding before holding the arm.")
        # M17 enables motors and synchronizes the arm planner to physical sensors.
        parse_position(self.query("M893"))
        # Holding synchronizes to the pose already occupied; it is not a request
        # to travel to a new target. Check the sensor reply, not the jog envelope.
        parse_cartesian(self.query("M895"))
        self.query("M17")
        if not self.connected or self.cancelled.is_set():
            raise RobotError("Stopped while holding the arm. Reconnect and home again.")
        self.teaching = False
        self.arm_homed = True
        if self.rail_preserved:
            self.verify_rail_coordinate()
        self.rail_preserved = False

    def verify_rail_coordinate(self):
        if self.rail_position is None:
            raise RobotError("Home the rail before using a rail coordinate.")
        lines = self.query("M114")
        values = [float(m[1]) for line in lines
                  if (m := re.search(r"(?:^|\s)E:\s*([-+]?\d+(?:\.\d+)?)", line))]
        if not values or any(abs(value - self.rail_position) > 0.1 for value in values):
            self.rail_position = None
            self.motion_fault = "Rail coordinate changed or was not reported. Home again after reconnecting."
            self.diagnostics.record("ERROR", message=self.motion_fault, replies=lines)
            raise RobotError(self.motion_fault)

    def prepare_recording(self, include_rail=True):
        self.require_motion_ready()
        if not self.arm_homed:
            raise RobotError("Home the arm first.")
        if include_rail:
            self.verify_rail_coordinate()
        self.query("M84 S0")  # Keep the rail energized while teaching between points.

    def capture_pose(self, include_rail=True):
        if not self.connected or self.motion_fault or not (self.teaching or self.arm_homed):
            raise RobotError("Home the arm or enable hand guiding before recording.")
        if include_rail:
            self.verify_rail_coordinate()
        encoders = parse_position(self.query("M893"))
        # Preserve measured poses even outside the app's movement envelope.
        # Playback validates all targets separately before issuing any movement.
        position = parse_cartesian(self.query("M895"))
        return encoders, position, self.rail_position if include_rail else None

    def move_arm(self, position, feedrate=600):
        self.require_motion_ready()
        if not self.arm_homed:
            raise RobotError("Home or hold the arm before powered movement.")
        position = validate_cartesian(position)
        if feedrate not in (300, 600, 1000):
            raise RobotError("Choose an arm speed of 300, 600, or 1000 mm/min.")
        physical = parse_cartesian(self.query("M895"))
        reported = parse_cartesian(self.query("M114"))
        if any(abs(physical[axis] - reported[axis]) > 2.0 for axis in "xyz"):
            self.motion_fault = "Arm coordinates do not match its sensors. Reconnect and home before movement."
            self.diagnostics.record("ERROR", message=self.motion_fault, physical=physical, reported=reported)
            raise RobotError(self.motion_fault)
        self.query("G21")
        self.query("G90")
        self.query("M82")
        self.complete_move("G1 " + " ".join(f"{axis.upper()}{value:.3f}" for axis, value in position.items()) + f" F{feedrate}", timeout=180)
        actual = parse_cartesian(self.query("M895"))
        if any(abs(actual[axis] - position[axis]) > 2.0 for axis in "xyz"):
            self.motion_fault = "Arm did not reach the requested position within 2 mm. Playback stopped; check Diagnostics."
            self.diagnostics.record("ERROR", message=self.motion_fault, target=position, actual=actual)
            raise RobotError(self.motion_fault)
        return position

    def complete_move(self, command, timeout):
        # DexArm may acknowledge G1 only after the physical move completes,
        # reporting busy meanwhile. Use the bounded motion timeout for G1 too.
        replies = self.query(command, timeout=timeout)
        # A limit rejection can occur after earlier segments were queued.
        self.query("M400", timeout=timeout)
        rejection = next((line for line in replies if re.search(r"\b(?:XY|Y|Z) beyond limit\b|initialize DexArm first", line, re.I)), None)
        if rejection:
            self.motion_fault = f"Firmware rejected the powered move: {rejection}. This pose/path is outside its Cartesian motion limits. Playback stopped."
            self.diagnostics.record("ERROR", command=command, message=self.motion_fault, replies=replies)
            raise RobotError(self.motion_fault)

    def jog_arm(self, axis, distance):
        self.require_motion_ready()
        if axis not in "xyz" or len(axis) != 1 or not math.isfinite(distance) or not 0 < abs(distance) <= 10:
            raise RobotError("Choose an arm step between 0 and 10 mm on X, Y, or Z.")
        position = parse_cartesian(self.query("M895"))
        position[axis] += distance
        return self.move_arm(position)

    def move_rail_to(self, target, feedrate=600):
        self.require_motion_ready()
        if not self.arm_homed or self.rail_position is None:
            raise RobotError("Home the arm and rail before moving the track.")
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target) or not 0 <= target <= 1000:
            raise RobotError("Rail target must be within 0–1000 mm.")
        if feedrate not in (300, 600, 1000, 2000):
            raise RobotError("Invalid rail speed.")
        self.verify_rail_coordinate()
        # Bound each dispatched segment; never queue the entire rail path at once.
        while abs(target - self.rail_position) > 0.0005:
            next_position = round(self.rail_position + max(-25, min(25, target - self.rail_position)), 3)
            self.configure_rail_motion()
            self.query("G21")
            self.query("G90")
            self.query("M82")
            self.rail_position = None
            self.complete_move(f"G1 E{next_position:.3f} F{feedrate}", timeout=30)
            self.require_motion_ready()
            self.rail_position = next_position
        return self.rail_position

    def require_motion_ready(self):
        if not self.connected or not self.identity:
            raise RobotError("Connect and verify the DexArm first.")
        if self.teaching:
            raise RobotError("Hold the arm before powered movement.")
        if self.motion_fault:
            raise RobotError(self.motion_fault)

    def home_arm(self):
        self.require_motion_ready()
        self.visual_sample = None
        self.arm_homed = False
        self.query("M1112", timeout=90)
        self.query("M400", timeout=90)
        self.require_motion_ready()
        self.arm_homed = True

    def configure_rail_motion(self):
        """E-only moves use retract acceleration, not arm print/travel acceleration.

        Restore Rotrics' published R40/E5 defaults in RAM, preserving XYZ/P/T.
        Read them back before allowing any rail motion; do not write EEPROM.
        """
        self.require_motion_ready()
        self.query("M84 S0")
        self.query(RAIL_ACCELERATION_COMMAND)
        self.query(RAIL_JERK_COMMAND)
        settings = self.query("M503", timeout=10)
        def value(command, parameter):
            for line in settings:
                match = re.fullmatch(r"(?:echo:\s*)?" + command + r"\s+(.*)", line, re.I)
                if match:
                    field = re.search(r"(?:^|\s)" + parameter + r"([-+]?\d+(?:\.\d+)?)(?:\s|$)", match[1], re.I)
                    if field:
                        return float(field[1])
            return None
        if value("M204", "R") != 40 or value("M205", "E") != 5:
            self.motion_fault = "Rail acceleration settings were not confirmed. No rail movement was sent. Reconnect before retrying."
            self.diagnostics.record("ERROR", operation="configure_rail_motion", message=self.motion_fault, replies=settings)
            raise RobotError(self.motion_fault)

    def home_rail(self):
        self.require_motion_ready()
        if not self.arm_homed:
            raise RobotError("Home the arm before homing the rail.")
        self.rail_position = None
        self.rail_home_pending = False
        self.rail_home_observed = False
        self.rail_preserved = False
        self.configure_rail_motion()
        # M2005 blocks through both sensorless homing passes in Rotrics firmware.
        home_reply = self.query(RAIL_HOME_COMMAND, timeout=180)
        # Establish that queued motion has finished before reading home status.
        self.query("M400", timeout=90)
        lines = self.query("M2006")
        if parse_rail_status(lines) is not True:
            # Some released V2.2.5 builds acknowledge M2006 without a status.
            # Even a complete progress trace does not prove physical travel:
            # require the operator to observe home before granting E=0.
            meaningful = [line for line in lines if line.lower() != "wait"]
            complete = all(marker.lower() in {line.lower() for line in home_reply}
                           for marker in RAIL_HOME_END_MARKERS)
            if not meaningful and complete:
                self.rail_home_pending = True
                self.motion_fault = ("Arm homed. Rail homing sequence completed; firmware returned no home status. "
                                     "Confirm only if the carriage actually reached the home end and backed off; a twitch is not home.")
                self.diagnostics.record("NOTICE", operation="home_rail", message=self.motion_fault, replies=lines)
                raise HomeConfirmationRequired(self.motion_fault)
            reply = " | ".join(lines) or "<acknowledged without a status reply>"
            self.motion_fault = (f"Rail homing was not confirmed. M2006 reply: {reply}. "
                                 "Movement is locked. Check the rail setup, power cycle and reconnect.")
            self.diagnostics.record("ERROR", operation="home_rail", message=self.motion_fault, replies=lines)
            # Both home and M400 were acknowledged: there is no queued motion to
            # kill. Keep USB open for diagnostics instead of halting the firmware
            # with M112. No motor action is allowed until a fresh connection.
            raise RobotError(self.motion_fault)
        self.rail_position = 0.0
        return self.rail_position

    def confirm_observed_rail_home(self):
        """Operator observation only, after a complete acknowledged homing trace."""
        if not self.connected or not self.arm_homed or not self.rail_home_pending:
            raise RobotError("There is no completed rail homing sequence awaiting observation.")
        self.rail_home_pending = False
        self.rail_home_observed = True
        self.motion_fault = ""
        self.rail_position = 0.0
        self.diagnostics.record("OPERATOR_CONFIRMED_HOME", position=0.0)

    def read_rail_status(self):
        """Read-only diagnostic; never establishes a coordinate or unlocks motion."""
        lines = self.query("M2006")
        status = parse_rail_status(lines)
        ack_only = not any(line.lower() != "wait" for line in lines)
        invalid_position = self.rail_position is not None and (
            status is False or (status is None and not (self.rail_home_observed and ack_only)))
        invalid_pending = self.rail_home_pending and (
            status is False or (status is None and not ack_only))
        if invalid_position or invalid_pending:
            self.rail_position = None
            self.rail_home_pending = False
            self.rail_home_observed = False
            self.motion_fault = "Rail home status was lost. Check the rail setup, power cycle and reconnect."
            self.diagnostics.record("ERROR", operation="read_rail_status", message=self.motion_fault, replies=lines)
        return lines

    def read_diagnostics(self):
        """No motion or setting changes; record each acknowledged report locally."""
        return {"M2006": self.read_rail_status(), "M122": self.query("M122", timeout=10),
                "M503": self.query("M503", timeout=10)}

    def jog_rail(self, distance):
        self.require_motion_ready()
        if not self.arm_homed or self.rail_position is None:
            raise RobotError("Home the arm and rail before moving the track.")
        distance = float(distance)
        if not math.isfinite(distance) or not 0 < abs(distance) <= 25:
            raise RobotError("Choose a rail step between 0 and 25 mm.")
        target = round(self.rail_position + distance, 3)
        if not 0 <= target <= 1000:
            raise RobotError("That move would leave the rail's 0–1000 mm travel range.")
        self.rail_position = None
        self.configure_rail_motion()
        self.query("G21")
        self.query("G90")
        self.query("M82")
        self.complete_move(f"G1 E{target:.3f} F2000", timeout=15)
        self.require_motion_ready()
        self.rail_position = target
        return target

    def emergency_stop(self):
        """Best-effort firmware stop, even while the worker waits for a reply."""
        self.cancelled.set()
        try:
            with self.write_lock:
                if self.connected:
                    self.ser.write(b"M112\r\n")
                    self.diagnostics.record("TX", command="M112")
        except (OSError, serial.SerialException):
            pass
        finally:
            self.close()

    def record(self):
        if not self.teaching:
            raise RobotError("Enable free movement before recording.")
        try:
            return parse_position(self.query("M893"))
        except Exception:
            self.teaching = False
            raise

    def finish_teaching(self):
        # Stopping capture must not suddenly energize or reposition the arm.
        self.teaching = False

    def close(self):
        self.cancelled.set()
        self.visual_sample = None
        self.teaching = False
        self.arm_homed = False
        self.rail_position = None
        self.rail_home_pending = False
        self.rail_home_observed = False
        self.rail_preserved = False
        self.identity = ""
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None
                self.diagnostics.record("DISCONNECT", port=self.port)
        self.port = None
