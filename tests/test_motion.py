import threading
import time
from dataclasses import replace
import pytest
from tactile_atlas.motion import Settings, SerialMachine


def test_serpentine_footprint_spacing():
    s = Settings(rows=2, columns=3, overlap=.25)
    s.validate()
    grid = list(s.grid())
    assert [(r,c) for r,c,_,_ in grid] == [(0,0),(0,1),(0,2),(1,2),(1,1),(1,0)]
    assert grid[1][2]-grid[0][2] == 7.5
    assert grid[-1][3]-grid[0][3] == 10.5


@pytest.mark.parametrize('change', [dict(step=1), dict(target=3), dict(clearance=61), dict(origin_x=450),
                                  dict(overlap=1), dict(approach_feed=100), dict(target=float('nan'))])
def test_invalid_plan(change):
    with pytest.raises(ValueError):
        replace(Settings(), **change).validate()


class FakeSerial:
    def __init__(self, responses):
        self.responses = list(responses)
        self.writes = []
    @property
    def in_waiting(self):
        return 0
    def read(self, _):
        return self.responses.pop(0) if self.responses else b''
    def write(self, b):
        self.writes.append(b)


def serial_machine(lines):
    m = SerialMachine.__new__(SerialMachine)
    m.serial = FakeSerial(lines)
    m.buffer = b''
    m.lock = threading.Lock()
    m.position = (0,0,0)
    m.ready = True
    return m


def test_ok_is_not_motion_completion():
    m = serial_machine([b'ok\n', b'<Run|MPos:0,0,1>\n', b'<Idle|MPos:0,0,2>\n'])
    m.command('G53 G1 Z2 F1', lambda: None, (0,0,2), timeout=.1)
    assert m.position == (0,0,2)
    assert m.serial.responses == []


def test_stale_idle_and_wrong_position_do_not_complete():
    m = serial_machine([b'<Idle|MPos:0,0,2>\n', b'ok\n', b'<Idle|MPos:0,0,1>\n'])
    with pytest.raises(TimeoutError):
        m.command('G53 G1 Z2 F1', lambda: None, (0,0,2), timeout=.01)


@pytest.mark.parametrize('line',[b'ALARM:1\n',b'error:20\n',b'<Hold:0|MPos:0,0,1>\n',b'Grbl 1.1\n'])
def test_controller_faults(line):
    m = serial_machine([line])
    with pytest.raises(RuntimeError):
        m.command('G21', lambda: None, timeout=.01)


def test_fragmented_reports():
    m = serial_machine([b'o',b'k\r\n<Idle|M',b'Pos:1,2,3>\r\n'])
    m.command('G21', lambda: None, (1,2,3), timeout=.1)
    assert m.position == (1,2,3)


def test_guard_failure_sends_no_command():
    m = serial_machine([])
    def reject():
        raise RuntimeError('stale')
    with pytest.raises(RuntimeError):
        m.command('G53 G1 Z2 F1', reject)
    assert not m.serial.writes
