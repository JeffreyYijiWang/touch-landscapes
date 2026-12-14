import hashlib
import time

import cv2
import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication

from tactile_atlas.alignment_data import Layer,load_layout
from tactile_atlas.alignment_editor import Editor
from tactile_atlas.edge_touchnet import compose_input,edge_image,publish
from tactile_atlas.wrinkle_edges import Thresholds,canny_fields
from test_alignment_editor import make_archive,drain


def test_fused_input_uses_transforms_order_opacity_and_no_neighbor_bleed(tmp_path):
    archive = make_archive(tmp_path)
    a,b = Layer('capture0'),Layer('capture1',opacity=50)
    red = np.zeros((480,640,3),np.uint8)
    red[:,:,0]=200
    green = red[:,:,::-1].copy()
    tiles = {'capture0':red,'capture1':green}
    run = lambda:compose_input(archive,[a,b],a,tiles.__getitem__)
    assert np.all(run()==[200,0,0])
    b.dx=-14
    assert np.all(run()==[100,0,100])
    b.angle=90
    assert np.all(run()[120,160]==[100,0,100]) and np.all(run()[120,0]==[200,0,0])
    b.visible=False
    assert np.all(run()==[200,0,0])


def test_independent_hysteresis_levels_and_editor_exact_tensor(tmp_path,monkeypatch):
    archive=make_archive(tmp_path)
    for path in (tmp_path/'captures'/'geometry').glob('*.npz'):
        with np.load(path) as f:
            fields = dict(f)
        np.savez(path,**fields,untouched_rgb=np.array(Image.open(tmp_path/'captures'/'gelsight'/f'{path.stem}.png')))
    app=QApplication.instance() or QApplication(['feed-test','-platform','offscreen'])
    win=Editor(archive)
    try:
        win.show()
        win.stack_all()
        win.equal_blend()
        win.open_edges()
        dlg=win.edge_dialog
        dlg.spins[0][0].setValue(17.55)
        dlg.spins[0][1].setValue(39.25)
        assert win.current.thresholds.feed_levels[0]==(17.55,39.25)
        assert win.current.thresholds.feed_levels[1:] == Thresholds().canny_levels()[1:]
        dlg.copy_all()
        drain(app,win)
        deadline=time.monotonic()+15
        while dlg.pixels is None or dlg.settings!=(win.current.capture,win.current.thresholds):
            app.processEvents()
            dlg.refresh()
            assert time.monotonic()<deadline
            time.sleep(.01)
        assert dlg.pixels.shape==(240,320,3) and dlg.pixels.any()
        # Capture literal inference input bytes with a deterministic test model.
        monkeypatch.setattr(cv2.dnn,'readNetFromONNX',lambda path:object())
        def gradients(net,rgb,blank,*,origin,roi):
            assert rgb.shape==blank.shape==(240,320,3)
            return rgb[:,:,:2].transpose(2,0,1).astype(np.float32)/255
        monkeypatch.setattr('tactile_atlas.touchnet.cnn_gradients',gradients)
        model=tmp_path/'test.onnx'
        model.write_bytes(b'test fixture')
        out=tmp_path/'run'
        report=publish(archive,win.ordered_layers(),model,out)
        assert report['native_input_tiles']==3
        assert np.array_equal(np.array(Image.open(out/'inputs'/win.current.capture/'y00000_x00000.png')),dlg.pixels)
        assert report['cells'][win.current.capture]['native_input_sha256']==hashlib.sha256(dlg.pixels[:120,:160].tobytes()).hexdigest()
        _,layers=load_layout(out/'layout.json')
        assert all(s.thresholds.feed_levels[0]==(17.55,39.25) for s in layers)
        dlg.link()
        assert win.current.thresholds.feed_levels is None
    finally:
        win.dirty=False
        win.close()


def test_lowering_one_channel_exposes_weaker_edges():
    y,x=np.indices((100,120))
    field=(x/8+2*np.sin(y/8)+17*(x>105)).astype(np.float32)
    weak=canny_fields([field],levels=(.05,.1))
    strict=canny_fields([field],levels=(300,400))
    assert weak.sum()>strict.sum()
    combined=edge_image(strict,weak,strict)
    assert np.any(combined[:,:,1]!=combined[:,:,0]) and np.array_equal(combined[:,:,0],combined[:,:,2])
