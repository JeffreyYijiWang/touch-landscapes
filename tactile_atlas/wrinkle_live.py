"""Small live wrinkle previews sharing the sensor stream; lossless capture exports."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QFileDialog, QGridLayout, QHBoxLayout,
                              QLabel, QPushButton, QSlider, QVBoxLayout, QWidget)

from .wrinkle_edges import Thresholds, crease_edges


def export_capture_bundle(source, destination):
    """Copy the original PNGs/float geometry, never a screen grab or upscaled preview."""
    source, destination = Path(source), Path(destination)
    required = ('rgb.png', 'depth.png', 'normals.png', 'geometry.npz', 'capture.json')
    if not all((source/name).is_file() for name in required):
        raise ValueError('Select a complete saved cell capture')
    destination.mkdir(parents=True, exist_ok=True)
    target = destination/f'cell-{source.name}-{time.time_ns()}'
    with tempfile.TemporaryDirectory(dir=destination, prefix='.export-') as tmp:
        stage = Path(tmp)/'cell'
        stage.mkdir()
        for name in (*required, 'untouched.png'):
            if (source/name).is_file():
                shutil.copy2(source/name, stage/name)
        stage.rename(target)
    return target


def preview_fields(frame, thresholds, max_width=320):
    size = (min(max_width, frame.rgb.shape[1]),
            max(2, round(frame.rgb.shape[0]*min(max_width, frame.rgb.shape[1])/frame.rgb.shape[1])))
    resize = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    rgb, depth, normals = map(resize, (frame.rgb, frame.depth, frame.normals))
    blank = resize(frame.untouched_rgb) if frame.untouched_rgb is not None else None
    mask, _, channels = crease_edges(rgb, depth, normals, blank, 14., 10., thresholds)
    overlay = rgb.copy()
    edges = channels['rgb'] | channels['normal'] | channels['depth']
    overlay[edges] = (overlay[edges]*.35 + np.array([255,190,60])*.65).astype(np.uint8)
    overlay[mask] = [255,65,80]
    composite = np.stack([channels[k] for k in ('rgb','depth','normal')],axis=-1).astype(np.uint8)*255
    n = np.clip((normals+1)*127.5,0,255).astype(np.uint8)
    lo,hi = np.percentile(depth,[1,99])
    d = cv2.applyColorMap(np.clip((depth-lo)*255/max(hi-lo,1e-6),0,255).astype(np.uint8),cv2.COLORMAP_TURBO)[:,:,::-1]
    return (overlay, composite, n, d), int(mask.sum()), size


class WrinkleWindow(QWidget):
    def __init__(self, sensors, capture=None):
        super().__init__()
        self.sensors = sensors
        self.saved_folder = None
        self.setWindowTitle('Live wrinkles • RGB + normals + relative depth')
        self.resize(800,650)
        self.setStyleSheet('QWidget {background:#202020;color:#eeeeee} QPushButton {padding:6px}')
        layout = QVBoxLayout(self)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        for title, callback in [('Calibrate untouched gel', sensors.calibrate),
                                ('Capture cell', capture), ('Export saved full-resolution maps…', self.export)]:
            button = QPushButton(title)
            button.setEnabled(callback is not None)
            if callback:
                button.clicked.connect(callback)
            actions.addWidget(button)
        self.sliders = []
        for title,low,high,initial in [('Edge threshold %',15,200,65),
                                      ('Valley prominence %',10,200,60), ('Minimum extent × 0.01 mm',5,120,15)]:
            row = QHBoxLayout()
            label = QLabel(f'{title}: {initial}')
            slider = QSlider(Qt.Horizontal)
            slider.setRange(low,high)
            slider.setValue(initial)
            slider.valueChanged.connect(lambda value,l=label,t=title:l.setText(f'{t}: {value}'))
            row.addWidget(label)
            row.addWidget(slider)
            layout.addLayout(row)
            self.sliders.append(slider)
        grid = QGridLayout()
        layout.addLayout(grid,1)
        self.tiles = []
        for i,title in enumerate(('Wrinkle candidates • gold edges / red valleys',
                                  'Edge evidence • R: RGB / G: depth / B: normals',
                                  'Surface normals', 'Relative depth • not metric wrinkle depth')):
            grid.addWidget(QLabel(title),i//2*2,i%2)
            tile = QLabel('Waiting for calibrated sensor')
            tile.setAlignment(Qt.AlignCenter)
            tile.setMinimumSize(240,180)
            grid.addWidget(tile,i//2*2+1,i%2)
            self.tiles.append(tile)
        self.status = QLabel('Live analysis ≤320×240 at up to 5 fps. Saved RGB/depth/normals keep native resolution.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='wrinkle-preview')
        self.future = self.last_token = None
        self.export_future = None
        self.export_status_until = 0.
        self.closed = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(200)

    def tick(self):
        if self.closed or not self.isVisible():
            return
        from .grid_views import pixmap
        if self.export_future is not None:
            if not self.export_future.done():
                self.status.setText('Exporting original full-resolution maps in the background…')
                return
            try:
                self.status.setText(f'Exported original files: {self.export_future.result()}')
            except Exception as error:
                self.status.setText(f'Export failed: {error}')
            self.export_future = None
            self.export_status_until = time.monotonic()+5
        if time.monotonic()<self.export_status_until:
            return
        if self.future is not None:
            if not self.future.done():
                return
            try:
                images, count, size = self.future.result()
                for tile, img in zip(self.tiles,images):
                    tile.setPixmap(pixmap(img).scaled(tile.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
                self.status.setText(f'Preview {size[0]}×{size[1]} • {count} candidate pixels • ≤5 fps. '
                                    'Full-resolution exports use saved native maps. Edge candidates are not a CNN diagnosis.')
            except Exception as error:
                self.status.setText(str(error))
            self.future = None
        frame = self.sensors.latest
        if frame is None or not frame.calibrated or time.monotonic()-frame.stamp>2:
            self.status.setText('Waiting for fresh calibrated frames. Keep gel clear, then calibrate.')
            return
        settings = tuple(s.value() for s in self.sliders)
        token = (frame.sequence,frame.signature,settings)
        if token != self.last_token:
            self.last_token = token
            self.future = self.pool.submit(preview_fields,frame,Thresholds(settings[0],settings[1],settings[2]/100))

    def export(self):
        if self.export_future is not None:
            self.status.setText('An export is already in progress')
            return
        if self.saved_folder is None:
            self.status.setText('Capture a cell first; exports use its native-resolution files.')
            return
        destination = QFileDialog.getExistingDirectory(self,'Export full-resolution cell')
        if destination:
            self.export_future = self.pool.submit(export_capture_bundle,self.saved_folder,destination)
            self.status.setText('Exporting original full-resolution maps…')

    def shutdown(self):
        self.closed = True
        self.timer.stop()
        self.pool.shutdown(wait=True,cancel_futures=True)
        self.close()


def main():
    # A separate launcher opens the shared acquisition app in manual mode so only
    # one camera reader owns the real sensor while both native windows are visible.
    import sys
    from .grid_remote import main as grid_main
    sys.argv = [sys.argv[0], '--manual']
    return grid_main()


if __name__ == '__main__':
    raise SystemExit(main())
