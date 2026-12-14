import json
import time

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tactile_atlas.alignment_data import Archive, load_layout, save_layout
from tactile_atlas.alignment_editor import Editor, PPM
from tactile_atlas.wrinkle_edges import Thresholds


def make_archive(folder):
    archive = folder/'captures'
    for name in ('geometry','metadata','gelsight'):
        (archive/name).mkdir(parents=True)
    placement = []
    for i in range(3):
        key = f'capture{i}'
        image = np.full((120,160,3),35,np.uint8)
        image[:,:,i] = 165
        Image.fromarray(image).save(archive/'gelsight'/f'{key}.png')
        _,x = np.indices(image.shape[:2],dtype=np.float32)
        z = -np.exp(-((x-80.)/1.5)**2)
        gy,gx = np.gradient(z)
        n = np.dstack((-gx,-gy,np.ones_like(z)))
        np.savez(archive/'geometry'/f'{key}.npz',depth=z,normals=n)
        (archive/'metadata'/f'{key}.json').write_text('{}')
        placement.append(dict(capture=key,cell=[0,i],top_left_px=[i*140,0]))
    (folder/'reconstruction.json').write_text(json.dumps(dict(placement=placement,
        pixels_per_mm=10,depth_color_range=[-1,0])))
    return Archive(folder)


def drain(app,win):
    until = time.monotonic()+15
    while not all(win.ready(k) for k in win.states):
        assert time.monotonic()<until,win.failed
        app.processEvents()
        win.work()
        time.sleep(.01)


def test_full_stack_drag_rotate_retune_export_and_reload(tmp_path):
    app = QApplication.instance() or QApplication(['alignment-test','-platform','offscreen'])
    win = Editor(make_archive(tmp_path))
    win.show()
    app.processEvents()
    try:
        assert len(win.states)==3
        win.remove()
        win.stack_all()
        assert len(win.states)==3
        positions = [item.pos() for item in win.items.values()]
        assert all(pos==positions[0] for pos in positions)
        win.equal_blend()
        assert sorted(s.opacity for s in win.states.values())==[33,50,100]
        for state in win.states.values():
            win.select(state.capture)
            win.overlay.setCurrentText('Photo only')
        drain(app,win)
        im=win.export_image()
        assert im.width()==14*PPM and im.height()==10*PPM
        color=im.pixelColor(16,16)
        assert color.alpha()==255 and max(color.red(),color.green(),color.blue())-min(color.red(),color.green(),color.blue())<=2
        win.select('capture1')
        win.reorder(win.list.currentRow())
        center=win.canvas.mapFromScene(win.items['capture1'].pos())
        QTest.mousePress(win.canvas.viewport(),Qt.LeftButton,Qt.NoModifier,center)
        QTest.mouseMove(win.canvas.viewport(),center+QPoint(35,12))
        QTest.mouseRelease(win.canvas.viewport(),Qt.LeftButton,Qt.NoModifier,center+QPoint(35,12))
        assert win.current.capture=='capture1' and win.items['capture1'].pos()!=positions[0]
        pivot=win.canvas.mapFromScene(win.items['capture1'].pos())
        QTest.mousePress(win.canvas.viewport(),Qt.LeftButton,Qt.ShiftModifier,pivot+QPoint(46,0))
        QTest.mouseMove(win.canvas.viewport(),pivot+QPoint(0,46))
        QTest.mouseRelease(win.canvas.viewport(),Qt.LeftButton,Qt.ShiftModifier,pivot+QPoint(0,46))
        assert abs(win.items['capture1'].rotation()-90)<2
        win.angle.setValue(36)
        win.preset(Thresholds(40,35,.10))
        win.apply_thresholds()
        drain(app,win)
        assert all(s.thresholds==Thresholds(40,35,.10) for s in win.states.values())
        assert win.items['capture1'].rotation()==36
        layers=[win.states[win.list.item(i).data(Qt.UserRole)] for i in reversed(range(3))]
        layout=tmp_path/'editable.json'
        save_layout(layout,win.archive,layers)
        archive,saved=load_layout(layout)
        assert saved==layers
        win.set_project(archive,saved,layout)
        assert win.list.item(0).data(Qt.UserRole)=='capture1' and win.items['capture1'].rotation()==36
        win.restore_grid()
        assert all(s.angle==0 and abs(s.dx)+abs(s.dy)<1e-8 for s in win.states.values())
    finally:
        win.dirty=False
        win.close()
