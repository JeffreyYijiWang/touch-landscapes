import json
import time
import threading

import numpy as np
import pytest

from tactile_atlas.morph import Morph, MorphProtocol, PadBounds, PressureFrame
from tactile_atlas.morph_decode import Grid, decode_body, expand_pressure_scaled_numpy, DecodeError
from tactile_atlas.engine import Engine
from tactile_atlas.motion import SimMachine
from tactile_atlas.vision import Observation


class Wire:
    def __init__(self, data):
        self.data = bytearray(data)
        self.writes = []

    def read(self, n):
        result = self.data[:min(n, 2)]  # fragmented USB reads
        del self.data[:len(result)]
        return bytes(result)

    def write(self, b):
        self.writes.append(b)


def test_register_read_checksum_and_fragmentation():
    wire = Wire(bytes([1, 0xA1, 1, 0, 3, 3]))
    assert MorphProtocol(wire).read(0xA1, 1) == b'\x03'
    assert wire.writes == [bytes([0x81, 0xA1, 1])]
    with pytest.raises(RuntimeError, match='checksum'):
        MorphProtocol(Wire(bytes([1, 0xA1, 1, 0, 3, 4]))).read(0xA1, 1)


def test_pressure_packet_and_write_ack():
    payload = bytes([1, 2, 3, 0, 0, 0, 0, 4])
    wire = Wire(bytes([3, 0x26, 0, len(payload), 0])+payload+bytes([sum(payload)]))
    assert MorphProtocol(wire).read(0x26) == payload
    with pytest.raises(RuntimeError, match='rejected'):
        MorphProtocol(Wire(bytes([5, 0x56]))).write(0x57, 0)


@pytest.mark.parametrize('recover', [True, False])
def test_header_mismatch_discards_old_reply_before_retry(recover):
    class StaleReply(Wire):
        def reset_input_buffer(self):
            self.data.clear()

        def write(self, b):
            super().write(b)
            if recover and len(self.writes) == 2:
                self.data.extend(bytes([1, 0x10, 2, 0, 185, 0, 185]))
            else:
                self.data.extend(bytes([1, 0x12, 2, 0, 105, 0, 105]))

    wire = StaleReply(b'')
    protocol = MorphProtocol(wire)
    if recover:
        assert protocol.read(0x10, 2) == bytes([185, 0])
    else:
        with pytest.raises(RuntimeError, match='register 0x10'):
            protocol.read(0x10, 2)
    assert len(wire.writes) == 2


def test_decoder_zero_and_overflow():
    grid = Grid('test', 3, 3, 2, 2)
    decoded = decode_body(bytes([0, 9]), grid)
    values, w, h = expand_pressure_scaled_numpy(decoded, 8)
    assert (w, h) == (5, 5) and not any(values)
    with pytest.raises(DecodeError):
        decode_body(bytes([0, 10]), grid)
    with pytest.raises(DecodeError):
        decode_body(bytes([0, 9, 1]), grid)


def sensor():
    m = Morph.__new__(Morph)
    m.error = None
    m.serial_number = 'TEST'
    m.latest = PressureFrame(np.ones((105, 185)), time.monotonic(), 1, 20)
    m.baseline = m.latest.total-100
    m.profile = dict(schema='atlas-morph-force-v1', serial_number='TEST', gain=1.,
                     max_force_n=5., max_sensel_g=10., validation_max_error_n=.05,
                     held_load_test_passed=True)
    return m


def test_tare_and_force_conversion_and_signed_drift():
    m = sensor()
    assert m.force()[0] == pytest.approx(.980665)
    m.tare()
    assert m.force()[0] == 0
    m.baseline += 100
    with pytest.raises(RuntimeError, match='below tare'):
        m.force()


def test_force_saturation_stale_and_missing_qualification():
    m = sensor()
    m.profile['max_sensel_g'] = 1
    with pytest.raises(RuntimeError, match='local pressure'):
        m.force()
    m.profile = None
    with pytest.raises(RuntimeError, match='qualification'):
        m.force()
    m.latest = PressureFrame(m.latest.grams, time.monotonic()-1, 1, 20)
    with pytest.raises(RuntimeError, match='stale'):
        m.force()


def test_profile_rejects_other_device_and_nan(tmp_path):
    m = sensor()
    p = dict(m.profile, serial_number='OTHER')
    path = tmp_path/'qualification.json'
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError, match='serial'):
        m.load_profile(path)
    p.update(serial_number='TEST', gain=float('nan'))
    path.write_text(json.dumps(p))
    with pytest.raises(ValueError, match='gain'):
        m.load_profile(path)


def test_bounds_include_probe_size_and_margin():
    pad = PadBounds(10, 240, 20, 150, 2)
    pad.check(19, 27, 14, 10)
    with pytest.raises(ValueError, match='footprint'):
        pad.check(18.99, 27, 14, 10)
    with pytest.raises(ValueError):
        PadBounds(20, 10, 20, 150).validate()


def test_live_morph_guard_stops_even_with_fresh_camera():
    machine = SimMachine()
    machine.ready = True
    engine = Engine(machine)
    try:
        engine.morph = sensor()
        engine.latest = Observation(np.zeros((2,2,3)), np.zeros((2,2)), np.zeros((2,2)),
                                    np.ones((2,2,3)), np.zeros(10), time.monotonic(), 1, 0)
        assert engine.observe().force == pytest.approx(.980665)
        engine.morph.latest = PressureFrame(np.ones((105,185)), time.monotonic()-1, 2, 21)
        with pytest.raises(RuntimeError, match='stale'):
            engine.move((50,50,49), 2)
        assert not machine.commands
    finally:
        engine.close()


def test_boundary_blocks_before_serial_move_but_allows_lift():
    machine = SimMachine()
    machine.ready = True
    engine = Engine(machine)
    try:
        engine.pad = PadBounds(40, 110, 40, 140)
        machine.position = (50,50,60)
        with pytest.raises(ValueError, match='footprint'):
            engine.move((42,50,60), 2, False)
        assert not machine.commands
        machine.position = (42,50,45)
        engine.move((42,50,50), 120, False)
        assert machine.commands == [(42,50,50)]
    finally:
        engine.close()


def test_reader_configures_pressure_only_and_restores(monkeypatch):
    """Exercise the complete reader against a register-level emulated USB device."""
    import serial
    m = sensor()
    m.port = 'COM_TEST'
    m.stop = threading.Event()
    m.notify = lambda *_: None
    registers = {0x10: (185).to_bytes(2, 'little'), 0x12: (105).to_bytes(2, 'little'),
                 0x14: (230000).to_bytes(4, 'little'), 0x18: (130000).to_bytes(4, 'little'),
                 0xA1: b'\x03', 0x22: b'\x01', 0x23: b'\x01', 0x24: b'\x0f',
                 0x57: b'\x01', 0x1C: bytes([0,0,93,53,2,2])}
    cells = 93*53
    zero_run = bytes([(cells & 127) | 128, cells >> 7])
    payload = bytes([1,1,1,0,0,0,0])+zero_run

    class Device(Wire):
        def __init__(self):
            super().__init__(b'')

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def reset_input_buffer(self):
            pass

        def write(self, b):
            self.writes.append(b)
            cmd, reg, size = b[:3]
            if cmd == 1:
                registers[reg] = b[3:4]
                self.data.extend(bytes([5, reg]))
            else:
                data = payload if reg == 0x26 else registers[reg]
                if reg == 0x26:
                    m.stop.set()  # finish after one complete frame
                self.data.extend(bytes([1,reg]) if size else bytes([3,reg,0]))
                self.data.extend(len(data).to_bytes(2,'little')+data+bytes([sum(data)&255]))

    wire = Device()
    monkeypatch.setattr(serial, 'Serial', lambda *a, **k: wire)
    m.run()
    assert m.error is None
    assert m.latest.grams.shape == (105,185) and m.latest.total == 0
    assert m.dimensions == (230,130)
    writes = [(b[1],b[3]) for b in wire.writes if b[0] == 1]
    assert writes[:5] == [(0x25,0),(0x22,0),(0x23,0),(0x24,1),(0x57,0)]
    assert registers[0x57] == b'\x01' and registers[0x25] == b'\x00'
