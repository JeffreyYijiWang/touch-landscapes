"""One outstanding command, controller completion and position verification."""
from dataclasses import dataclass
import math
import threading
import time


@dataclass(frozen=True)
class Settings:
    max_x: float = 110
    max_y: float = 225
    max_z: float = 60
    clearance: float = 60
    floor: float = -.5
    step: float = .02
    approach_feed: float = 2
    travel_feed: float = 120
    target: float = 1
    limit: float = 2
    tolerance: float = .1
    settle: float = .25
    stale: float = 2
    origin_x: float = 50
    origin_y: float = 50
    cell_width: float = 10
    cell_height: float = 14
    overlap: float = 0
    rows: int = 3
    columns: int = 3

    def validate(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("Settings must be finite")
        if not (0 < self.max_x <= 110 and 0 < self.max_y <= 225 and 0 < self.max_z <= 60):
            raise ValueError('Fixed workspace maximum: X 110, Y 225, Z 60 mm')
        if self.clearance != 60 or self.max_z != 60:
            raise ValueError('XY travel requires Z clearance = 60 mm')
        if not (-.5 <= self.floor < self.clearance <= self.max_z):
            raise ValueError("Require -0.5 <= lower Z limit < clearance <= maximum Z")
        if not (0 < self.step <= .1 and 0 < self.approach_feed <= 10):
            raise ValueError("Descent limited to 0.1 mm steps and 10 mm/min")
        if not (0 < self.target < self.limit and 0 < self.tolerance < self.target):
            raise ValueError("Require positive tolerance < target < force limit")
        if not (0 < self.travel_feed <= 1000 and .1 <= self.settle <= 10 and .1 <= self.stale <= 2):
            raise ValueError("Invalid speed or timing limits")
        if not (0 <= self.overlap < 1 and self.cell_width > 0 and self.cell_height > 0):
            raise ValueError("Invalid cell footprint or overlap")
        if not (1 <= self.rows <= 100 and 1 <= self.columns <= 100):
            raise ValueError("Grid must be 1 to 100 rows/columns")
        for _, _, x, y in self.grid():
            self.check((x, y, self.clearance))
            self.check_footprint(x, y)

    def check(self, p):
        limits = (min(110, self.max_x), min(225, self.max_y), min(60, self.max_z))
        if len(p) != 3 or not all(math.isfinite(v) and low <= v <= high
                                 for v, low, high in zip(p, (0, 0, -.5), limits)):
            raise ValueError(f"Target outside configured machine envelope: {p}")

    def check_footprint(self, x, y):
        if not (self.cell_width/2 <= x <= min(110, self.max_x)-self.cell_width/2 and
                self.cell_height/2 <= y <= min(225, self.max_y)-self.cell_height/2):
            raise ValueError('Cell footprint crosses X 0–110 / Y 0–225 workspace')

    def grid(self):
        for row in range(self.rows):
            for col in (range(self.columns) if row % 2 == 0 else reversed(range(self.columns))):
                yield row, col, self.origin_x + col*self.cell_width*(1-self.overlap), self.origin_y + row*self.cell_height*(1-self.overlap)

    def full_grid(self):
        from dataclasses import replace
        result = replace(self, origin_x=self.cell_width/2, origin_y=self.cell_height/2,
                         columns=1+math.floor((self.max_x-self.cell_width)/(self.cell_width*(1-self.overlap))),
                         rows=1+math.floor((self.max_y-self.cell_height)/(self.cell_height*(1-self.overlap))))
        result.validate()
        return result


class Stopped(RuntimeError):
    pass


class SimMachine:
    simulated = True

    def __init__(self):
        self.position = (50., 50., 50.)
        self.ready = False
        self.commands = []

    def home(self, guard):
        guard()
        self.ready = True

    def move(self, p, feed, guard):
        if not self.ready:
            raise RuntimeError("Home first")
        self.commands.append(tuple(p))
        start = self.position
        for i in range(1, 4):
            guard()
            self.position = tuple(a + (b-a)*i/3 for a, b in zip(start, p))
            time.sleep(.01)

    def hold(self):
        self.ready = False

    def close(self):
        pass


class SerialMachine:
    simulated = False

    def __init__(self, port):
        import serial
        self.serial = serial.Serial(None, 115200, timeout=.05, write_timeout=.8,
                                    xonxoff=False, rtscts=False, dsrdtr=False)
        self.serial.dtr, self.serial.rts = True, False
        self.serial.port = port
        self.serial.open()
        self.lock = threading.Lock()
        self.position = None
        self.ready = False
        self.buffer = b""
        self.state = None

    def query_status(self, guard=lambda: None, timeout=3):
        """Read current coordinates without homing, unlocking or moving the machine."""
        self.serial.reset_input_buffer()
        self.buffer = b''
        self.write(b'?')
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            guard()
            self.buffer += self.serial.read(max(1, self.serial.in_waiting))
            while b'\n' in self.buffer:
                raw, self.buffer = self.buffer.split(b'\n', 1)
                line = raw.decode('ascii', errors='replace').strip()
                start = line.find('<')
                if start < 0 or not line.endswith('>'):
                    continue
                fields = line[start+1:-1].split('|')
                pos = next((v[5:] for v in fields if v.startswith('MPos:')), None)
                if pos:
                    xyz = tuple(float(v) for v in pos.split(',')[:3])
                    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
                        raise RuntimeError('Invalid controller coordinates')
                    self.position, self.state = xyz, fields[0]
                    if not hasattr(self, 'status_fields'):
                        self.status_fields = {}
                    self.status_fields.update(dict(v.split(':',1) for v in fields[1:] if ':' in v))
                    return self.state, xyz
        raise TimeoutError('Controller did not return fresh machine coordinates')

    def write(self, data):
        with self.lock:
            self.serial.write(data)

    def hold(self):
        self.ready = False
        self.write(b"!")

    def command(self, command, guard, target=None, timeout=15):
        guard()
        self.write((command + "\r").encode("ascii"))
        deadline = time.monotonic() + timeout
        acknowledged = False
        last_query = 0
        while time.monotonic() < deadline:
            guard()
            if time.monotonic() - last_query > .1:
                self.write(b"?")
                last_query = time.monotonic()
            self.buffer += self.serial.read(max(1, self.serial.in_waiting))
            while b"\n" in self.buffer:
                raw, self.buffer = self.buffer.split(b"\n", 1)
                line = raw.decode("ascii", errors="replace").strip()
                if line.startswith(("error", "ALARM", "Grbl", "FluidNC")):
                    raise RuntimeError(f"Controller fault/reset: {line}")
                if line == "ok":
                    acknowledged = True
                    # Fresh status requested AFTER acknowledgment; previous Idle cannot complete motion.
                    self.write(b"?")
                if line.startswith("<") and line.endswith(">"):
                    fields = line[1:-1].split("|")
                    state = fields[0]
                    if state.split(":")[0] in ("Alarm", "Hold", "Door", "Sleep"):
                        raise RuntimeError(f"Controller state: {state}")
                    pos = next((s[5:] for s in fields if s.startswith("MPos:")), None)
                    if pos:
                        xyz = tuple(float(x) for x in pos.split(",")[:3])
                        if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
                            raise RuntimeError("Invalid machine position")
                        self.position = xyz
                    if acknowledged and state == "Idle" and pos:
                        if target is None or max(abs(a-b) for a, b in zip(self.position, target)) <= .005:
                            return
        raise TimeoutError(f"No verified Idle completion: {command}")

    def home(self, guard):
        # Startup banner must be consumed before explicitly requesting homing.
        time.sleep(.5)
        self.serial.reset_input_buffer()
        self.buffer = b""
        self.command("$H", guard, timeout=120)
        self.command("G21 G90", guard)
        self.ready = True

    def move(self, p, feed, guard):
        if not self.ready or self.position is None:
            raise RuntimeError("Home first; machine position unavailable")
        Settings().check(p)
        if not math.isfinite(feed) or feed <= 0:
            raise ValueError('Feed must be finite and positive')
        distance = math.dist(self.position, p)
        cmd = f"G53 G1 X{p[0]:.4f} Y{p[1]:.4f} Z{p[2]:.4f} F{feed:.3f}"
        self.command(cmd, guard, p, timeout=max(10, distance/feed*60 + 10))

    def close(self):
        self.serial.close()
