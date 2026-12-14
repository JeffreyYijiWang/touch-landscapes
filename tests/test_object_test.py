from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest

from tactile_atlas.object_test import ObjectTest, TargetReached, nominal_force, check_position


def test_nominal_threshold_and_invalid_force():
    assert nominal_force(SimpleNamespace(total=100+.5/.00980665), 100) == pytest.approx(.5)
    for total in (float('nan'), 0, 200):
        with pytest.raises(RuntimeError):
            nominal_force(SimpleNamespace(total=total), 100)


@pytest.mark.parametrize('fault', [TargetReached(), RuntimeError('Morph stale')])
def test_inflight_threshold_or_sensor_failure_holds_without_resume(fault):
    m = SimpleNamespace(position=(59,94.5,60), hold=Mock(), write=Mock(), status_fields={'Ov':'100,100,100'})
    m.query_status = Mock(return_value=('Idle', m.position))
    commands = []
    def command(text, guard, *args, **kwargs):
        commands.append(text)
        if text.startswith('G53'):
            raise fault
    m.command = command
    e = SimpleNamespace(machine=m, busy=False, guard=lambda: None, calibrated_at=1,
                        calibration_signature='test')
    morph = SimpleNamespace(tare_stable=Mock(), baseline=100, tare_samples=20)
    events = []
    fake = SimpleNamespace(engine=e, morph=morph, expected_position=(59,94.5,60),
                           record=lambda event, **kwargs: events.append(event),
                           bridge=SimpleNamespace(message=SimpleNamespace(emit=Mock())))
    # After threshold, stop before actual image export; no resume may be sent.
    m.query_status.side_effect = [('Idle', m.position), ('Idle', m.position), RuntimeError('end test')]
    fake.guard = lambda **kwargs: (0, SimpleNamespace(stamp=0))
    ObjectTest.run_test(fake)
    assert m.hold.called
    assert commands == ['G21 G90', 'G53 G1 Z59.9900 F1.000']
    assert 'failed' in events
    assert not e.busy


def test_changed_position_never_descends():
    m = SimpleNamespace(position=(50,50,60), hold=Mock(), command=Mock(),
                        query_status=Mock(return_value=('Idle',(50,50,60))))
    e = SimpleNamespace(machine=m, busy=False, guard=lambda: None)
    fake = SimpleNamespace(engine=e, record=Mock(), expected_position=(59,94.5,60),
                           bridge=SimpleNamespace(message=SimpleNamespace(emit=Mock())))
    ObjectTest.run_test(fake)
    m.command.assert_not_called()
    m.hold.assert_called_once()


def test_position_discontinuity_rejects_descent():
    check_position((68,96,59.995), (68,96,60), (59.99,60))
    for position in ((68,96,27.95), (67.99,96,60), (68,97,60)):
        with pytest.raises(RuntimeError):
            check_position(position, (68,96,60), (59.99,60))
