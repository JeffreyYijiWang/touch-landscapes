import json
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tactile_atlas.engine import Engine
from tactile_atlas.motion import Settings, SimMachine
from tactile_atlas.vision import Observation
from tactile_atlas.morph import Morph, PressureFrame


@pytest.mark.parametrize('point', [(110.001,20,0), (20,225.001,0), (-.001,20,0), (20,-.001,0), (20,20,-.501), (20,20,60.001)])
def test_fixed_envelope(point):
    with pytest.raises(ValueError):
        Settings().check(point)


def test_max_matrix_and_orientation():
    s = Settings().full_grid()
    assert (s.cell_width,s.cell_height,s.columns,s.rows) == (10,14,11,16)
    assert len(list(s.grid())) == 176
    for _,_,x,y in s.grid():
        assert 0 <= x-5 and x+5 <= 110
        assert 0 <= y-7 and y+7 <= 225
    for change in (dict(max_x=111),dict(max_y=226),dict(clearance=59),dict(floor=-.6)):
        with pytest.raises(ValueError):
            replace(s,**change).validate()


def test_xy_at_low_z_rejected_before_move():
    m=SimMachine(); m.ready=True
    e=Engine(m)
    try:
        with pytest.raises(ValueError,match='60'):
            e.move((60,50,50),120,False)
        assert not m.commands
    finally:
        e.close()


def test_calibration_then_tare_order():
    e=Engine(SimMachine())
    try:
        e.reference=np.zeros((2,2,3))
        e.calibrated_at=10
        e.morph=SimpleNamespace(baseline=100,baseline_stamp=9)
        with pytest.raises(RuntimeError,match='tare'):
            e.require_prepared()
        e.morph.baseline_stamp=11
        e.require_prepared()
        e.reference=None
        with pytest.raises(RuntimeError,match='Calibrate'):
            e.require_prepared()
    finally:
        e.close()


def test_tare_averages_samples_and_rejects_motion():
    m=Morph.__new__(Morph)
    values=iter(range(10000))
    def constant():
        i=next(values)
        return PressureFrame(np.full((105,185),100./19425),time.monotonic(),i%256,i)
    m.snapshot=constant
    m.tare_stable(1,duration=.2)
    assert m.baseline == pytest.approx(100)
    assert m.tare_samples >= 10
    assert m.baseline_map.sum() == pytest.approx(m.baseline)
    def unstable():
        i=next(values)
        return PressureFrame(np.full((105,185),i/19425),time.monotonic(),i%256,i)
    m.snapshot=unstable
    with pytest.raises(RuntimeError,match='moving/drifting'):
        m.tare_stable(.01,duration=.2)
    assert m.baseline is None and m.baseline_stamp is None


def test_full_176_cell_scan_saves_maps_and_retracts(tmp_path):
    """Full scan through real engine/exporter with virtual mechanics and synthetic feedback."""
    class InstantMachine(SimMachine):
        def move(self,p,feed,guard):
            guard()
            old=self.position
            if p[:2] != old[:2]:
                assert old[2] == p[2] == 60
            assert -.5 <= p[2] <= 60
            self.commands.append(tuple(p)); self.position=tuple(p)
    m=InstantMachine(); m.ready=True
    e=Engine(m,output=tmp_path)
    e.settings=replace(Settings().full_grid(),step=.1)
    e.reference=np.full((4,4,3),100,np.uint8)
    e.calibration_signature='synthetic'
    def frame(_=None):
        # Alternate target contacts at 59.9 mm with empty cells at the floor.
        force = 1. if round((m.position[0]-5)/10)%2 == 0 and m.position[2] <= 59.9 else 0.
        result=Observation(e.reference,np.zeros((4,4),np.uint8),np.zeros((4,4)),
                           np.ones((4,4,3)),np.zeros(10),time.monotonic(),time.monotonic_ns(),force)
        e.latest=result
        return result
    e.fresh=frame
    frame()
    try:
        e.submit('scan')
        deadline=time.monotonic()+45
        while e.busy and time.monotonic()<deadline:
            time.sleep(.02)
        assert not e.busy and not e.faulted, e.last_error
        files=list(tmp_path.glob('*/metadata.json'))
        assert len(files)==176
        reasons=set()
        for f in files:
            meta=json.loads(f.read_text()); reasons.add(meta['capture_reason'])
            assert (f.parent/'normal_map.png').is_file()
            assert (f.parent/'measurement.npz').is_file()
            assert (f.parent/'depth_preview.png').is_file()
            if meta['capture_reason']=='floor_without_target':
                assert meta['position_mm'][2] == -.5
        assert reasons == {'target_reached','floor_without_target'}
        assert m.position[2] == 60
    finally:
        e.close()
