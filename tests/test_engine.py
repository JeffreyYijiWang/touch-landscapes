from dataclasses import replace
import json
import threading
import time
import numpy as np
import pytest
from tactile_atlas.engine import Engine
from tactile_atlas.motion import Settings, SimMachine, Stopped
from tactile_atlas.vision import Observation


def obs(force=0, age=0):
    rgb = np.full((8,8,3), 100, np.uint8)
    normal = np.zeros((8,8,3), np.float32)
    normal[:,:,2] = 1
    return Observation(rgb, np.zeros((8,8),np.uint8), np.zeros((8,8)), normal,
                       np.zeros(10), time.monotonic()-age, time.monotonic_ns(), force)


@pytest.fixture
def engine(tmp_path):
    m = SimMachine()
    m.ready = True
    e = Engine(m, output=tmp_path)
    e.reference = obs().rgb
    e.calibration_signature = 'test'
    e.latest = obs()
    yield e
    e.close()


def test_stale_feedback_prevents_descent(engine):
    engine.latest = obs(age=5)
    with pytest.raises(RuntimeError, match='stale'):
        engine.approach()
    assert not engine.machine.commands


def test_overforce_stops_before_move(engine):
    engine.latest = obs(force=3)
    with pytest.raises(RuntimeError, match='stop limit'):
        engine.approach()
    assert not engine.machine.commands


def test_stop_latched(engine):
    engine.halt()
    with pytest.raises(Stopped):
        engine.goto(30,30)


def test_unhomed_click_does_not_latch_stop(engine):
    engine.machine.ready = False
    with pytest.raises(RuntimeError, match='Home before motion'):
        engine.submit('step_z', -1)
    assert not engine.stop.is_set()
    assert not engine.faulted
    assert not engine.busy
    assert engine.commands.empty()


def test_submit_preserves_real_stop_latch(engine):
    engine.halt()
    with pytest.raises(Stopped):
        engine.submit('home')
    assert engine.stop.is_set()
    assert engine.commands.empty()


def test_calibration_change_disarms(engine):
    engine.armed = True
    engine.publish(obs(), 'changed crop')
    assert not engine.armed
    assert engine.reference is None


def test_grid_lifts_before_xy(engine):
    engine.machine.position = (50,50,45)
    engine.fresh = lambda _: obs()
    engine.goto(64,60)
    assert engine.machine.commands == [(50,50,60), (64,60,60)]


def test_contact_at_clearance_prevents_xy(engine):
    engine.fresh = lambda _: obs(force=.5)
    with pytest.raises(RuntimeError, match='Contact remains'):
        engine.goto(64,60)
    assert len(engine.machine.commands) == 1


def test_floor_prevents_unbounded_descent(engine):
    engine.machine.position = (50,50,-.5)
    engine.fresh = lambda _: obs()
    path = engine.approach()
    meta = json.loads((path/'metadata.json').read_text())
    assert meta['capture_reason'] == 'floor_without_target'
    assert meta['position_mm'][2] == -.5
    assert not meta['target_reached']
    assert engine.machine.commands == [(50,50,60)]


def test_capture_after_three_distinct_settled_frames(engine):
    observations = iter([obs(.2),obs(.95),obs(1),obs(1.01)])
    engine.fresh = lambda _: next(observations)
    path = engine.approach((0,0))
    meta = json.loads((path/'metadata.json').read_text())
    assert meta['force_n'] == 1.01
    assert meta['cell'] == [0,0]
    assert engine.machine.commands[0][2] == 49.98
    assert engine.machine.commands[-1][2] == 60
    assert (path/'normal_map.png').exists()


def test_overshoot_no_capture(engine):
    engine.fresh = lambda _: obs(1.5)
    with pytest.raises(RuntimeError, match='overshot'):
        engine.approach()
    assert list(engine.output.iterdir()) == []


def test_stationary_reacquisition_waits_for_new_frame(engine):
    engine.latest = obs(age=5)
    after = time.monotonic()
    timer = threading.Timer(.03, lambda: engine.publish(obs(), 'test'))
    timer.start()
    result = engine.fresh(after)
    timer.join()
    assert result.stamp > after


def test_motion_guard_still_rejects_stale_frames_immediately(engine):
    engine.latest = obs(age=5)
    with pytest.raises(RuntimeError, match='stale'):
        engine.move((50,50,49.98), 2)
    assert engine.machine.position == (50,50,50)
    assert engine.machine.commands == []
