"""Sensor monitor and per-cell capture gallery for the motion remote."""
import base64
from dataclasses import dataclass
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import cv2
from cv2_enumerate_cameras import enumerate_cameras
import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, QSize, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices, QImage, QImageReader, QPainter, QPixmap, QIcon
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (QComboBox, QSlider, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)
from serial.tools.list_ports import comports

from .app import BlankArchive, Bridge, Camera, QuietHandler, ROOT, ViewerPage
from .morph import Morph
from .native_gel import BlankAverage, save_native


def pixmap(rgb):
    img = np.ascontiguousarray(rgb, dtype=np.uint8)
    return QPixmap.fromImage(QImage(img.data, img.shape[1], img.shape[0], img.strides[0],
                                    QImage.Format_RGB888).copy())


def simulated_sensor_source(machine):
    return bool(machine is not None and machine.simulated and not getattr(machine, 'manual_capture', False))


def morph_maps(path, serial, counts_per_gram):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('device_serial') != serial or (data.get('height'),data.get('width')) != (105,185):
        raise ValueError('Calibration serial or dimensions differ from the connected Morph')
    dark, gain = (np.asarray(data[key],dtype=float).reshape(105,185) for key in ('dark','gain'))
    if not (np.isfinite(dark).all() and np.isfinite(gain).all() and (dark>=0).all() and (gain>0).all()):
        raise ValueError('Invalid Morph dark or gain map')
    return dark/counts_per_gram, gain


@dataclass
class SensorFrame:
    rgb: np.ndarray
    depth: np.ndarray
    normals: np.ndarray
    stamp: float
    sequence: int
    calibrated: bool
    signature: str
    depth_range: tuple[float, float]
    untouched_rgb: np.ndarray | None = None
    native_rgb: np.ndarray | None = None
    native_blank: np.ndarray | None = None
    blank_noise: float = 0.
    blank_reference_id: str | None = None

    def images(self):
        low, high = self.depth_range
        depth = np.clip((self.depth-low)*(255/(high-low)), 0, 255).astype(np.uint8)
        colors = cv2.cvtColor(cv2.applyColorMap(depth, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        return self.rgb, colors, np.clip((self.normals+1)*127.5, 0, 255).astype(np.uint8)


class SensorWindow(QWidget):
    activity = Signal(str)
    record_sink = None

    def __init__(self):
        super().__init__()
        self.setWindowTitle('Live sensors • GelSight and Sensel Morph')
        self.setObjectName('sensorMonitor')
        self.setStyleSheet("""
            QWidget#sensorMonitor { background-color: #202020; }
            QLabel { color: #e4e4e4; }
        """)
        self.resize(660,540)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        for title, method in [('Refresh sensors', self.refresh_devices), ('Calibrate untouched gel', self.calibrate)]:
            button = QPushButton(title)
            button.clicked.connect(method)
            controls.addWidget(button)
        self.blank_archive = BlankArchive(self)
        self.blank_archive.finished.connect(self.blank_archived)
        self.blank_folder = self.last_saved_blank = None
        self.blank_save_status = ''
        self.open_blank = QPushButton('Open last saved blank')
        self.open_blank.setEnabled(False)
        self.open_blank.clicked.connect(self.show_saved_blank)
        controls.addWidget(self.open_blank)
        self.info = QLabel('Connect sensors and calibrate with the gel clear.')
        layout.addWidget(self.info)
        self.capture_info = QLabel('Enter • capture current cell')
        layout.addWidget(self.capture_info)
        morph_controls = QHBoxLayout()
        layout.addLayout(morph_controls)
        self.morph_button = QPushButton('Calibrate Morph')
        self.morph_button.clicked.connect(self.calibrate_morph)
        morph_controls.addWidget(self.morph_button)
        self.zero_button = QPushButton('Zero current Morph load')
        self.zero_button.clicked.connect(self.zero_morph)
        morph_controls.addWidget(self.zero_button)
        self.morph_info = QLabel('Morph disconnected')
        layout.addWidget(self.morph_info)
        self.revision = 0
        self.untouched_rgb = None
        self.native_inflight = None
        self.blank_average = None
        self.size_select = QComboBox()
        for width,height in ((640,480),(958,720),(1640,1232),(3280,2464)):
            self.size_select.addItem(f'{width}×{height}', (width,height))
        self.size_select.setCurrentIndex(self.size_select.count()-1)
        self.quality = QComboBox()
        self.quality.addItem('160×120', 'half')
        self.quality.addItem('320×240', 'full')
        settings = QGridLayout()
        layout.addLayout(settings)
        for col, (title, widget) in enumerate((('Camera request', self.size_select), ('Live preview', self.quality))):
            settings.addWidget(QLabel(title), 0, 2*col)
            settings.addWidget(widget, 0, 2*col+1)
        self.alpha = QSlider(Qt.Horizontal)
        self.regularization = QSlider(Qt.Horizontal)
        for col,(title,slider,maximum,initial,scale) in enumerate((
                ('Smoothing α',self.alpha,99,60,.01), ('Lambda',self.regularization,20,1,.0005))):
            label = QLabel()
            slider.setRange(0, maximum)
            slider.setValue(initial)
            slider.setTracking(False)
            def show_value(value, label=label, title=title, scale=scale):
                label.setText(f'{title} {value*scale:g}')
            show_value(initial)
            slider.valueChanged.connect(show_value)
            slider.valueChanged.connect(self.settings_changed)
            settings.addWidget(label, 1, 2*col)
            settings.addWidget(slider, 1, 2*col+1)
        self.quality.currentIndexChanged.connect(self.settings_changed)
        self.size_select.currentIndexChanged.connect(self.change_camera_size)
        self.maps = self.morph_zero = self.tare_frames = None
        panels = QGridLayout()
        layout.addLayout(panels, 1)
        self.tiles = []
        for i, name in enumerate(('GelSight RGB', 'Depth • solver units', 'Surface normals', 'Sensel Morph pressure')):
            col, row = i%2, (i//2)*2
            panels.addWidget(QLabel(name),row,col)
            tile = QLabel('Waiting for sensor')
            tile.setAlignment(Qt.AlignCenter)
            tile.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
            tile.setMinimumSize(95,70)
            tile.setStyleSheet('background:#121212;color:#dedede')
            panels.addWidget(tile,row+1,col)
            self.tiles.append(tile)
            panels.setRowStretch(row+1,1)
        self.machine = self.camera = self.morph = self.latest = self.packet = None
        self.started = self.zero_time = 0.
        self.ready = self.inflight = False
        self.first_camera_frame = True
        self.first_morph_frame = True
        self.calibration_error = ''
        self.bridge = Bridge()
        self.bridge.result.connect(self.receive)
        self.bridge.message.connect(self.report)
        self.bridge.loaded.connect(self.viewer_ready)
        self.bridge.consumed.connect(self.consumed)
        self.server = ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=str(ROOT/'vendor/gelsight/gelsight_p5')))
        threading.Thread(target=self.server.serve_forever,daemon=True).start()
        self.web = QWebEngineView()
        self.web.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        panels.addWidget(self.web,1,0)
        self.page = ViewerPage(self.web)
        self.page.setBackgroundColor(QColor('#121212'))
        self.page.console.connect(self.activity.emit)
        self.web.setPage(self.page)
        self.channel = QWebChannel(self.page)
        self.channel.registerObject('atlas',self.bridge)
        self.page.setWebChannel(self.channel)
        self.page.setUrl(QUrl(f'http://127.0.0.1:{self.server.server_port}/index.html?gridCapture=1'))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(100)
        self.web.hide()

    def report(self, message):
        if self.info.text() != message:
            self.activity.emit(message)
        self.info.setText(message)

    def settings_changed(self):
        self.revision += 1
        self.zero_time = 0.
        self.latest = None
        self.blank_average = self.untouched_rgb = None
        self.report('Viewer settings changed • calibrate the untouched gel before capture')

    def change_camera_size(self):
        self.settings_changed()
        if self.camera:
            camera = self.camera
            camera.stop.set()
            camera.join(timeout=3)
            if camera.is_alive():
                self.report('Camera timeout while changing size • refresh sensors')
                return
            self.packet = None
            self.started = time.monotonic()
            self.camera = Camera(camera.machine,camera.index,self.queue_frame,self.bridge.message.emit,self.size_select.currentData(),keep_native=True)
            self.camera.start()

    def consumed(self):
        self.inflight = False

    def viewer_ready(self):
        self.ready = True

    def set_machine(self, machine):
        self.machine = machine
        self.refresh_devices()

    def refresh_devices(self):
        try:
            self.stop_devices()
        except RuntimeError as error:
            self.report(f'{error} • wait a moment, then Refresh sensors again')
            return
        self.revision += 1
        self.latest = self.packet = None
        self.blank_average = self.untouched_rgb = None
        self.maps = self.morph_zero = self.tare_frames = None
        self.first_camera_frame = self.first_morph_frame = True
        self.calibration_error = ''
        self.morph_info.setText('Morph disconnected')
        self.zero_time = 0.
        self.started = time.monotonic()
        simulated = simulated_sensor_source(self.machine)
        try:
            index = 0 if simulated else None
            self.camera_name = 'Simulator'
            if not simulated:
                device = next((c for c in enumerate_cameras(cv2.CAP_DSHOW)
                               if 'gelsight' in c.name.lower() or (c.vid,c.pid)==(0x0c45,0x636d)), None)
                if device is not None:
                    index, self.camera_name = device.index, device.name
            if index is not None:
                # Camera only needs a machine for synthetic frames.
                from types import SimpleNamespace
                source = self.machine if simulated else SimpleNamespace(simulated=False)
                self.camera = Camera(source,index,self.queue_frame,self.bridge.message.emit,self.size_select.currentData(),keep_native=True)
                self.camera.start()
                self.tiles[0].hide()
                self.web.show()
            else:
                self.web.hide()
                self.tiles[0].show()
                for tile in self.tiles[:3]:
                    tile.setText('GelSight Mini disconnected')
        except Exception as error:
            self.report(str(error))
        try:
            port = next((p.device for p in comports() if (p.vid,p.pid)==(0x2c2f,0x0003)), None)
            if port and not simulated:
                self.morph = Morph(port,self.bridge.message.emit)
                self.morph_info.setText(f'Morph {port} • waiting for pressure')
            self.tiles[3].setText('Morph disconnected' if not simulated else 'Simulator • no pressure data')
            self.report(('Simulator • ' if simulated else '')+'Calibrate with the gel untouched' if self.camera else 'Reconnect GelSight and click Refresh sensors')
        except Exception as error:
            self.report(str(error))

    def stop_devices(self):
        if self.camera:
            self.camera.stop.set()
            self.camera.join(timeout=3)
            if self.camera.is_alive():
                raise RuntimeError('Camera is still releasing the device')
            self.camera = None
        if self.morph:
            self.morph.close()
            self.morph = None

    def queue_frame(self, packet):
        self.packet = packet
        sink = self.record_sink
        if sink is not None:
            sink(packet[1])

    def calibrate(self):
        if self.latest is None or time.monotonic()-self.latest.stamp > 2:
            self.report('Waiting for fresh GelSight frames')
            return
        self.untouched_rgb = self.latest.rgb.copy()
        self.blank_average = BlankAverage()
        self.blank_folder = None
        self.blank_save_status = ''
        self.zero_time = time.monotonic()
        self.latest = None
        self.page.runJavaScript('atlasCalibrate()')
        self.report('Calibrating • keep gel untouched for 50 frames')

    @Slot(object, str)
    def blank_archived(self, folder, error):
        if error:
            self.activity.emit(f'Blank save failed • {folder} • {error}')
            if folder == self.blank_folder:
                self.blank_save_status = 'Blank save failed • see activity terminal'
            return
        self.last_saved_blank = folder/'untouched.png'
        self.open_blank.setEnabled(True)
        self.open_blank.setToolTip(str(self.last_saved_blank))
        self.activity.emit(f'Untouched reference saved • {self.last_saved_blank}')
        if folder == self.blank_folder:
            self.blank_save_status = 'Blank saved'

    def show_saved_blank(self):
        if self.last_saved_blank and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_saved_blank))):
            self.report(f'Could not open {self.last_saved_blank}')

    def calibrate_morph(self):
        try:
            if not self.morph:
                raise ValueError('Connect the Morph first')
            self.morph.snapshot()
            serial = self.morph.serial_number
            path = ROOT/'calibrations'/f'calibration_{serial}.json'
            self.maps = morph_maps(path,serial,self.morph.counts_per_gram)
            self.morph_zero = self.tare_frames = None
            self.calibration_error = ''
        except (ValueError,RuntimeError,OSError,KeyError) as error:
            self.calibration_error = str(error)
            self.morph_info.setText(str(error))
            return False
        return True

    def zero_morph(self):
        if self.morph:
            self.tare_frames = {}
            self.tare_start = time.monotonic()

    def paint_tile(self, index, rgb):
        label = self.tiles[index]
        label.setPixmap(pixmap(rgb).scaled(label.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))

    def tick(self):
        if self.ready and self.packet and not self.inflight:
            packet, self.packet = self.packet, None
            self.inflight = True
            encoded, native = packet
            data = json.loads(encoded)
            self.native_inflight = (data['sequence'], native)
            data['settings'] = {'revision': self.revision, 'quality': self.quality.currentData(),
                                'alpha': self.alpha.value()*.01, 'lambda': self.regularization.value()*.0005}
            data['source'] += f'@{self.size_select.currentText()}'
            self.bridge.frame.emit(json.dumps(data))
        if self.latest and time.monotonic()-self.latest.stamp > 2:
            self.report('GelSight frame stale • refresh sensors')
        if self.morph:
            try:
                frame = self.morph.snapshot()
                if self.first_morph_frame:
                    self.first_morph_frame = False
                    calibrated = self.calibrate_morph()
                    self.activity.emit(f'Morph {self.morph.port} pressure stream • calibration {calibrated}')
                    print(f'Morph {self.morph.port}: fresh {frame.grams.shape} pressure • fixed-pattern calibration {calibrated}',flush=True)
                grams = frame.grams
                if self.maps is not None:
                    dark,gain = self.maps
                    grams = np.maximum(0.,grams-dark)*gain
                mode = 'Fixed-pattern calibrated' if self.maps is not None else 'Raw'
                if self.tare_frames is not None:
                    if frame.stamp>=self.tare_start:
                        self.tare_frames[frame.device_time] = grams
                    mode += ' • zeroing'
                    if time.monotonic()-self.tare_start>=2:
                        if len(self.tare_frames)>=8:
                            self.morph_zero = np.mean(list(self.tare_frames.values()),axis=0)
                        else:
                            self.tare_frames = None
                            raise RuntimeError('Too few fresh samples to zero the Morph')
                        self.tare_frames = None
                if self.morph_zero is not None:
                    grams = grams-self.morph_zero
                    mode += ' • relative to zero'
                self.morph_info.setText(f'{self.morph.port} • {mode} • {grams.sum():.1f} g equivalent  {self.calibration_error}')
                gray = np.clip(grams/max(1.,float(grams.max()))*255,0,255).astype(np.uint8)
                self.paint_tile(3,cv2.cvtColor(cv2.applyColorMap(gray,cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB))
            except RuntimeError as error:
                self.tiles[3].setText(str(error))
                if self.morph_info.text() != str(error):
                    self.activity.emit(f'Morph warning: {error}')
                self.morph_info.setText(str(error))

    def receive(self, payload):
        try:
            data = json.loads(payload)
            if data['revision'] != self.revision or data['stamp'] < max(self.started,self.zero_time):
                return
            rgb = np.frombuffer(base64.b64decode(data['rgba']),np.uint8).reshape(240,320,4)[:,:,:3].copy()
            depth,gx,gy = [np.frombuffer(base64.b64decode(data[k]),'<f4').reshape(240,320) for k in ('depth','gx','gy')]
            normals = np.stack([-gx,-gy,np.ones_like(gx)],axis=2)
            normals /= np.linalg.norm(normals,axis=2,keepdims=True)
            if not (np.isfinite(depth).all() and np.isfinite(normals).all()):
                raise ValueError('Invalid reconstruction')
            if self.native_inflight is None or self.native_inflight[0] != data['sequence']:
                return
            native = self.native_inflight[1]
            if self.blank_average is not None:
                self.blank_average.add(native)
            blank = self.blank_average.rgb if self.blank_average is not None else None
            calibrated = bool(self.zero_time and data['calibrated'] and blank is not None and native.shape == blank.shape)
            low, high = data['range']['min'], data['range']['max']
            if not (np.isfinite([low,high]).all() and high > low):
                raise ValueError('Invalid depth display range')
            if calibrated and self.blank_folder is None:
                self.blank_folder = self.blank_archive.save(blank,data['signature'],self.camera_name,
                    simulated_sensor_source(self.machine),frames=self.blank_average.count,
                    image_space='full frame',noise=self.blank_average.noise)
                self.blank_save_status = 'Saving blank'
            self.latest = SensorFrame(rgb,depth,normals,data['stamp'],data['sequence'],calibrated,data['signature'],
                                     (low,high),self.untouched_rgb if calibrated else None,
                                     native,blank,self.blank_average.noise if calibrated else 0.,
                                     self.blank_folder.name if calibrated else None)
            if self.first_camera_frame:
                self.first_camera_frame = False
                self.activity.emit('GelSight reconstruction stream active')
                print(f'Live processed GelSight frame: {data["signature"]}',flush=True)
            for index, image in enumerate(self.latest.images()[1:],start=1):
                self.paint_tile(index,image)
            if calibrated:
                self.report(('Simulator • ' if simulated_sensor_source(self.machine) else '')+
                            f'Calibrated • save {native.shape[1]}×{native.shape[0]} • grid crop 10% per edge • {self.blank_save_status}')
        except Exception as error:
            self.latest = None
            self.report(str(error))

    def shutdown(self):
        self.timer.stop()
        self.stop_devices()
        self.server.shutdown()
        self.server.server_close()
        self.blank_archive.close()
        self.close()


class HeadPositionTable(QTableWidget):
    def __init__(self, rows, columns):
        super().__init__(rows, columns)
        self.head_index = None

    def set_head_cell(self, cell):
        if cell == self.head_index:
            return
        self.head_index = cell
        self.viewport().update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.head_index is None:
            return
        rect = self.visualRect(self.model().index(*self.head_index))
        if rect.intersects(event.rect()):
            painter = QPainter(self.viewport())
            painter.fillRect(rect, QColor(255, 50, 50, 78))
            painter.setPen(QColor(225, 40, 40))
            painter.drawRect(rect.adjusted(0, 0, -1, -1))
            painter.end()


class Gallery(QTabWidget):
    def __init__(self, grid, root=None):
        super().__init__()
        self.setWindowTitle('Cell captures')
        self.resize(780,550)
        self.grid = grid
        self.root = Path(root or Path.cwd()/'captures'/'grid')
        self.tables = []
        self.previews = []
        self.files = ('rgb','depth','normals')
        self.selected_folder = None
        for title in ('GelSight RGB', 'Depth', 'Normals'):
            page = QWidget()
            layout = QHBoxLayout(page)
            table = HeadPositionTable(grid.columns,grid.rows)
            table.setEditTriggers(QTableWidget.NoEditTriggers)
            table.setIconSize(QSize(64,48))
            table.horizontalHeader().setDefaultSectionSize(68)
            table.verticalHeader().setDefaultSectionSize(52)
            table.setHorizontalHeaderLabels([f'Y {grid.origin_y+i*grid.cell_height:g}' for i in reversed(range(grid.rows))])
            table.setVerticalHeaderLabels([f'X {grid.origin_x+i*grid.cell_width:g}' for i in reversed(range(grid.columns))])
            self.tables.append(table)
            layout.addWidget(table, 2)
            preview = QLabel('Waiting for a capture')
            preview.setAlignment(Qt.AlignCenter)
            preview.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
            layout.addWidget(preview, 1)
            self.previews.append(preview)
            table.cellClicked.connect(self.select_cell)
            self.addTab(page,title)
        self.currentChanged.connect(self.update_preview)
        self.set_source(False)

    def set_source(self, simulated):
        self.directory = self.root/(simulated if isinstance(simulated, str) else ('simulator' if simulated else 'artframe'))
        self.selected_folder = None
        for table in self.tables:
            table.clearContents()
        latest = {}
        for manifest in sorted(self.directory.glob('*/*.json')):
            try:
                cell = tuple(json.loads(manifest.read_text())['cell'])
                latest[cell] = manifest.parent
            except (ValueError,KeyError,OSError):
                continue
        for cell, folder in latest.items():
            self.display(cell,folder)
        if latest:
            self.focus_capture(max(latest,key=lambda cell: latest[cell].name))
        else:
            self.update_preview()

    def select_cell(self,row,col):
        item = self.tables[self.currentIndex()].item(row,col)
        self.selected_folder = Path(item.toolTip()) if item else None
        for table in self.tables:
            table.setCurrentCell(row,col)
        self.update_preview()

    def focus_capture(self,cell):
        row, col = self.grid.columns-1-cell[0],self.grid.rows-1-cell[1]
        self.select_cell(row,col)
        for table in self.tables:
            table.scrollToItem(table.item(row,col))

    def update_preview(self):
        index = self.currentIndex()
        preview = self.previews[index]
        if self.selected_folder:
            image = self.cell_pixmap(self.selected_folder,self.files[index],preview.size())
            if not image.isNull():
                preview.setPixmap(image.scaled(preview.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
                return
        preview.setText('No capture for this cell')

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.currentIndex() >= 0:
            self.update_preview()

    def display(self,cell,folder):
        row, col = self.grid.columns-1-cell[0],self.grid.rows-1-cell[1]
        for table, filename in zip(self.tables,self.files):
            item = QTableWidgetItem(QIcon(self.cell_pixmap(folder,filename,table.iconSize())),'')
            item.setToolTip(str(folder))
            table.setItem(row,col,item)

    @staticmethod
    def cell_pixmap(folder,name,size):
        reader = QImageReader(str(folder/f'{name}.png'))
        if not reader.canRead():
            return QPixmap()
        original = reader.size()
        target = original.scaled(size.expandedTo(QSize(64,48))*1.25,Qt.KeepAspectRatio)
        if target.width() < original.width():
            reader.setScaledSize(target)
        image = reader.read()
        metadata = json.loads((folder/'capture.json').read_text())
        if 'cell_roi_xywh' in metadata:
            x,y,w,h = metadata['cell_roi_xywh']
            sx,sy = image.width()/original.width(),image.height()/original.height()
            image = image.copy(round(x*sx),round(y*sy),round(w*sx),round(h*sy))
        return QPixmap.fromImage(image)

    def save(self,cell,position,frame):
        folder = self.directory/str(time.time_ns())
        if frame.native_rgb is not None:
            save_native(folder,cell,position,frame,ROOT/'vendor/gelsight/gelsight_p5/models/nnmini_mlp_weights.bin')
            self.display(cell,folder)
            self.focus_capture(cell)
            return folder
        folder.mkdir(parents=True)
        for name,img in zip(('rgb','depth','normals'),frame.images()):
            if not cv2.imwrite(str(folder/f'{name}.png'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR)):
                raise OSError(f'Could not save {name}')
        reference = {} if frame.untouched_rgb is None else {'untouched_rgb':frame.untouched_rgb}
        np.savez_compressed(folder/'geometry.npz',depth=frame.depth,normals=frame.normals,**reference)
        (folder/'capture.json').write_text(json.dumps(dict(cell=cell,position=position,
                frame=frame.sequence,stamp=frame.stamp,calibration=frame.signature,depth_units='solver units'),indent=2))
        self.display(cell,folder)
        self.focus_capture(cell)
        return folder
