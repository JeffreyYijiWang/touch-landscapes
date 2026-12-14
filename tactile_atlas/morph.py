"""Windows pressure-only Morph transport; no SDK, network bridge or LED traffic."""
from dataclasses import dataclass
import json
import math
import threading
import time

import numpy as np

from .morph_decode import Grid, decode_body, expand_pressure_scaled_numpy


class MorphProtocol:
    def __init__(self, serial, notify=lambda *_: None):
        self.serial = serial
        self.notify = notify

    def exact(self, n):
        result = bytearray()
        deadline = time.monotonic() + .8
        while len(result) < n and time.monotonic() < deadline:
            result.extend(self.serial.read(n-len(result)))
        if len(result) != n:
            raise TimeoutError('Morph serial response timed out')
        return bytes(result)

    def discard_pending_reply(self):
        # A mismatched header may be followed by an entire old frame. Discard
        # through a quiet serial timeout before issuing another request.
        deadline = time.monotonic() + .8
        self.serial.reset_input_buffer()
        while self.serial.read(4096):
            if time.monotonic() >= deadline:
                raise TimeoutError('Morph serial input did not become idle')

    def read(self, register, size=0):
        for attempt in range(2):
            try:
                return self.read_once(register, size)
            except MorphHeaderError as error:
                if attempt:
                    raise
                self.notify(f'{error}; discarding old reply and retrying')
                self.discard_pending_reply()

    def read_once(self, register, size):
        self.serial.write(bytes([0x81, register, size]))
        header = self.exact(4 if size else 5)
        if header[0] != (1 if size else 3) or header[1] != register:
            raise MorphHeaderError(f'Morph response header mismatch for register '
                                   f'0x{register:02X}: received {header.hex(" ")}')
        count = int.from_bytes(header[-2:], 'little')
        if (size and count != size) or count > 40000:
            raise RuntimeError('Morph response length invalid')
        data = self.exact(count)
        if self.exact(1)[0] != sum(data) & 255:
            raise RuntimeError('Morph checksum mismatch')
        return data

    def write(self, register, value):
        self.serial.write(bytes([1, register, 1, value, value]))
        if self.exact(2) != bytes([5, register]):
            raise RuntimeError('Morph register write rejected')


class MorphHeaderError(RuntimeError):
    """Reply belongs to a different register or command."""


@dataclass(frozen=True)
class PressureFrame:
    grams: np.ndarray
    stamp: float
    counter: int
    device_time: int

    @property
    def total(self):
        return float(self.grams.sum())


class Morph:
    def __init__(self, port, notify=lambda *_: None):
        from serial.tools.list_ports import comports
        self.port = port
        self.serial_number = next((p.serial_number for p in comports() if p.device == port), None)
        if not self.serial_number:
            raise ValueError('Morph USB serial number unavailable; identify the correct COM port')
        self.notify = notify
        self.latest = None
        self.error = None
        self.baseline = None
        self.baseline_map = None
        self.baseline_stamp = None
        self.tare_samples = 0
        self.profile = None
        self.dimensions = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        import serial
        saved = {}
        try:
            with serial.Serial(self.port, 115200, timeout=.05, write_timeout=.3) as wire:
                protocol = MorphProtocol(wire, self.notify)
                try:
                    protocol.discard_pending_reply()
                    # Read identity/geometry before writing any device configuration.
                    cols = int.from_bytes(protocol.read(0x10, 2), 'little')
                    rows = int.from_bytes(protocol.read(0x12, 2), 'little')
                    if (cols, rows) != (185, 105):
                        raise ValueError('This pressure adapter requires a 185 × 105 Morph')
                    self.dimensions = tuple(int.from_bytes(protocol.read(r, 4), 'little')/1000 for r in (0x14, 0x18))
                    shift = protocol.read(0xA1, 1)[0]
                    if shift > 15:
                        raise ValueError('Unsupported force unit shift')
                    self.counts_per_gram = 1 << shift
                    for reg in (0x22, 0x23, 0x24, 0x57):
                        saved[reg] = protocol.read(reg, 1)[0]
                    protocol.write(0x25, 0)
                    # No buffered historical frames; high resolution, pressure only,
                    # dynamic baseline disabled for sustained force measurements.
                    for reg, value in ((0x22, 0), (0x23, 0), (0x24, 1), (0x57, 0)):
                        protocol.write(reg, value)
                        if protocol.read(reg, 1) != bytes([value]):
                            raise RuntimeError('Morph configuration readback failed')
                    meta = protocol.read(0x1C)
                    if len(meta) < 6:
                        raise ValueError('Missing Morph compression metadata')
                    grid = Grid('device', *meta[2:6])
                    if (grid.cols, grid.rows, grid.x_scale, grid.y_scale) != (93, 53, 2, 2):
                        raise ValueError('Unsupported high-resolution pressure grid')
                    protocol.write(0x25, 1)
                    last_time = None
                    while not self.stop.is_set():
                        stamp = time.monotonic()
                        payload = protocol.read(0x26)
                        if len(payload) < 7 or payload[0] != 1:
                            raise ValueError('Expected pressure-only Morph frame')
                        device_time = int.from_bytes(payload[2:6], 'little')
                        if device_time == last_time:
                            continue  # repeated device frames must never refresh the watchdog
                        last_time = device_time
                        decoded = decode_body(payload[6:], grid)
                        values, width, height = expand_pressure_scaled_numpy(decoded, 1 << shift)
                        grams = np.asarray(values).reshape(height, width)
                        if not np.isfinite(grams).all() or np.min(grams) < 0:
                            raise ValueError('Invalid Morph pressure data')
                        grams.setflags(write=False)
                        self.latest = PressureFrame(grams, stamp, payload[1], device_time)
                finally:
                    if saved:
                        try:
                            protocol.write(0x25, 0)
                            for reg, value in saved.items():
                                protocol.write(reg, value)
                        except Exception as error:
                            self.notify(f'Morph configuration restore failed: {error}')
        except Exception as error:
            self.error = str(error)
            self.notify(f'Morph stopped: {error}')

    def snapshot(self, max_age=.5):
        frame = self.latest
        if self.error:
            raise RuntimeError(self.error)
        if frame is None or time.monotonic()-frame.stamp > max_age:
            raise RuntimeError('Morph pressure feedback stale or unavailable')
        return frame

    def tare(self):
        frame = self.snapshot()
        self.baseline = frame.total
        self.baseline_map = frame.grams.copy()
        self.baseline_stamp = frame.stamp

    def clear_tare(self):
        self.baseline = None
        self.baseline_map = None
        self.baseline_stamp = None
        self.tare_samples = 0

    def tare_stable(self, tolerance_g, guard=lambda: None, duration=1.):
        """Session-only object offset. Never auto-zero while the probe is pressing."""
        self.clear_tare()
        samples = []
        total_map = None
        started = time.monotonic()
        last = None
        while time.monotonic()-started < duration:
            guard()
            frame = self.snapshot()
            if frame.stamp > started and frame.device_time != last:
                samples.append(frame.total)
                total_map = frame.grams.copy() if total_map is None else total_map + frame.grams
                last = frame.device_time
            time.sleep(.01)
        guard()
        if len(samples) < 10:
            raise RuntimeError('Not enough fresh Morph samples to tare; try again')
        if np.ptp(samples) > tolerance_g:
            raise RuntimeError('Object pressure is moving/drifting; let it settle and tare again')
        self.baseline = float(np.mean(samples))
        self.baseline_map = total_map / len(samples)
        self.baseline_stamp = time.monotonic()
        self.tare_samples = len(samples)

    def load_profile(self, path):
        with open(path, encoding='utf-8') as f:
            p = json.load(f)
        if p.get('schema') != 'atlas-morph-force-v1' or p.get('serial_number') != self.serial_number:
            raise ValueError('Force qualification must match this Morph USB serial number')
        for key in ('gain', 'max_force_n', 'validation_max_error_n', 'max_sensel_g'):
            if not isinstance(p.get(key), (int, float)) or not math.isfinite(p[key]) or p[key] <= 0:
                raise ValueError(f'Invalid qualification field: {key}')
        if p.get('held_load_test_passed') is not True:
            raise ValueError('Sustained-load validation required')
        self.profile = p

    def force(self, max_age=.5):
        frame = self.snapshot(max_age)
        if self.baseline is None or self.profile is None:
            raise RuntimeError('Tare the object and load a Morph force qualification first')
        p = self.profile
        if frame.grams.max() >= p['max_sensel_g']:
            raise RuntimeError('Morph local pressure exceeds qualified range')
        force = (frame.total-self.baseline)*.00980665*p['gain']
        if force < -p['validation_max_error_n']:
            raise RuntimeError('Morph load fell below tare; object shifted or baseline drifted')
        if force + p['validation_max_error_n'] >= p['max_force_n']:
            raise RuntimeError('Morph force exceeds qualified range')
        return force, p['validation_max_error_n'], frame

    def close(self):
        self.stop.set()
        self.thread.join(timeout=4)
        if self.thread.is_alive():
            raise RuntimeError('Morph reader did not stop; close the app before reconnecting')


@dataclass(frozen=True)
class PadBounds:
    """Registered active-area rectangle, aligned with machine X/Y, in machine mm."""
    left: float
    right: float
    bottom: float
    top: float
    margin: float = 2.

    def validate(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError('Pad edges must be finite')
        if self.margin < 0 or self.right-self.left <= 2*self.margin or self.top-self.bottom <= 2*self.margin:
            raise ValueError('Invalid Morph edges or margin')

    def check(self, x, y, width, height):
        self.validate()
        if not (self.left+self.margin+width/2 <= x <= self.right-self.margin-width/2 and
                self.bottom+self.margin+height/2 <= y <= self.top-self.margin-height/2):
            raise ValueError('GelSight footprint crosses the registered Morph active-area edge')
