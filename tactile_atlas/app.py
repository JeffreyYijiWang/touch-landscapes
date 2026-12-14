import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from uuid import uuid4

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, QUrl, Signal, Slot, Qt
from PySide6.QtGui import QKeySequence, QShortcut, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QSplitter, QScrollArea, QPlainTextEdit, QFileDialog, QCheckBox, QTabWidget,
    QTableWidget, QTableWidgetItem)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebChannel import QWebChannel

from .engine import Engine
from .motion import Settings, SimMachine, SerialMachine
from .morph import Morph, PadBounds
from .native_gel import write_blank_reference
from .vision import Observation, ForceModel, features

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))


class BlankArchive(QObject):
    finished = Signal(object, str)

    def __init__(self, parent):
        super().__init__(parent)
        self.root = Path.cwd()/'calibrations'/'gelsight'
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gelsight-blank')

    def save(self, rgb, signature, camera, simulated, *, frames, image_space, noise=None):
        now = datetime.now().astimezone()
        root = self.root/'simulator' if simulated else self.root
        if image_space == 'processed crop':
            root = root/'workstation'
        folder = root/(now.strftime('%Y%m%d-%H%M%S-%f')+'-'+uuid4().hex[:8])
        metadata = dict(reference_id=folder.name, camera=camera, time_local=now.isoformat(),
                        size_wh=[rgb.shape[1],rgb.shape[0]], frames=frames, noise_dn=noise,
                        image_space=image_space, simulated=simulated, settings=json.loads(signature))

        def write():
            try:
                write_blank_reference(folder,rgb,metadata)
            except Exception as error:
                self.finished.emit(folder,str(error))
            else:
                self.finished.emit(folder,'')

        self.worker.submit(write)
        return folder

    def close(self):
        self.worker.shutdown(wait=True)


class QuietHandler(SimpleHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass


class ViewerPage(QWebEnginePage):
    console = Signal(str)

    def javaScriptConsoleMessage(self, level, message, line, source):
        self.console.emit(f'Viewer {level.name}: {message} (line {line})')
        print(f'Viewer: {message} ({line})', flush=True)

    def acceptNavigationRequest(self, url, navigation_type, is_main_frame):
        # Keep the native camera bridge attached only to the bundled local viewer.
        return url.host() == '127.0.0.1'


class Bridge(QObject):
    frame = Signal(str)
    result = Signal(str)
    message = Signal(str)
    loaded = Signal()
    consumed = Signal()

    @Slot()
    def idle(self):
        self.consumed.emit()

    @Slot(str)
    def processed(self, value):
        self.result.emit(value)

    @Slot(str)
    def error(self, value):
        self.message.emit(value)

    @Slot()
    def ready(self):
        self.loaded.emit()


class Camera(threading.Thread):
    def __init__(self, machine, index, output, message, size=(640, 480), keep_native=False):
        super().__init__(daemon=True)
        self.size = size
        self.keep_native = keep_native
        self.machine, self.index, self.output, self.message = machine, index, output, message
        self.stop = threading.Event()

    def run(self):
        cap = None
        try:
            if not self.machine.simulated:
                cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    raise RuntimeError("Cannot open camera")
            sequence = 0
            last_emit = 0
            yy, xx = np.mgrid[-1:1:240j, -1:1:320j]
            while not self.stop.is_set():
                stamp = time.monotonic()  # before blocking acquisition, not after processing
                force = 0.
                if cap is None:
                    x, y, z = self.machine.position
                    surface = 48 + .25*np.sin(x/15)*np.cos(y/12)
                    force = max(0, (surface-z)*5)
                    bump = np.exp(-((xx*.9)**2+(yy*1.2)**2)*5) * min(force, 4)
                    rgb = np.stack([110+45*bump*xx, 125+45*bump*yy, 130+30*bump], axis=2)
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                    if self.keep_native:
                        native_rgb = rgb
                    self.stop.wait(.07)
                else:
                    ok, bgr = cap.read()
                    if not ok:
                        raise RuntimeError("Camera stopped delivering frames")
                    if self.keep_native:
                        native_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if sequence == 0:
                        delivered = f'{bgr.shape[1]}x{bgr.shape[0]}'
                        self.message(f'Camera requested {self.size[0]}x{self.size[1]}, delivering {delivered}')
                    # Some Mini drivers acknowledge 640x480 but still deliver 3280x2464.
                    # Bound the native bridge payload before PNG encoding; otherwise
                    # multi-megabyte frames stall Qt/WebChannel and expire feedback.
                    if bgr.shape[1] > 640:
                        height = round(bgr.shape[0] * 640 / bgr.shape[1])
                        bgr = cv2.resize(bgr, (640, height), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sequence += 1
                if stamp - last_emit < .08:
                    continue  # continuously drain camera, even when viewer drops frames
                last_emit = stamp
                ok, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise RuntimeError("Could not encode camera frame")
                packet = json.dumps(dict(image=base64.b64encode(png).decode(), stamp=stamp,
                                            sequence=sequence, force=force,
                                            source=f"{'sim' if cap is None else 'camera'}:{self.index}"))
                self.output((packet, native_rgb) if self.keep_native else packet)
        except Exception as error:
            self.message(f"Camera error: {error}")
        finally:
            if cap is not None:
                cap.release()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Tactile Atlas — GelSight × ArtFrame')
        self.resize(1460, 960)
        self.engine = None
        self.camera = None
        self.morph = None
        self.camera_packet = None
        self.in_flight = False
        self.pending_zero = False
        self.zero_requested_at = 0.
        self.connected_at = time.monotonic()
        self.current_signature = None
        self.bridge = Bridge()
        self.blank_archive = BlankArchive(self)
        self.blank_archive.finished.connect(self.blank_archived)
        self.bridge.result.connect(self.receive)
        self.bridge.message.connect(self.log)
        self.bridge.consumed.connect(self.frame_consumed)
        self.output = Path.cwd() / 'captures'
        handler = partial(QuietHandler, directory=str(ROOT/'vendor/gelsight/gelsight_p5'))
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.web = QWebEngineView()
        self.web.setPage(ViewerPage(self.web))
        self.channel = QWebChannel(self.web.page())
        self.channel.registerObject('atlas', self.bridge)
        self.web.page().setWebChannel(self.channel)
        self.web.setUrl(QUrl(f'http://127.0.0.1:{self.server.server_port}/index.html'))
        self.web.loadFinished.connect(lambda ok: self.try_action(self.connect_device)
                                      if ok and self.engine is None and self.mode.currentIndex() == 0 else None)
        self.build()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)
        QShortcut(QKeySequence('Esc'), self, activated=self.halt)

    def button(self, title, callback, layout):
        b = QPushButton(title)
        b.clicked.connect(lambda: self.try_action(callback))
        layout.addWidget(b)
        return b

    def build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        header = QHBoxLayout()
        title = QLabel('TACTILE ATLAS   /   acquisition workstation')
        title.setStyleSheet('font-size: 20px; font-weight: 600;')
        header.addWidget(title)
        header.addStretch()
        self.mode = QComboBox()
        self.mode.addItems(['Simulator', 'ArtFrame + GelSight'])
        header.addWidget(self.mode)
        header.addWidget(QLabel('ArtFrame COM'))
        self.port = QComboBox()
        self.port.setEditable(True)
        self.port.setMinimumWidth(95)
        self.port.setToolTip('Select or type the ArtFrame port, then click Connect selected port. Changing this field alone does not reconnect.')
        from serial.tools.list_ports import comports
        ports = list(comports())
        self.port.addItems([p.device for p in ports] or ['COM3'])
        artframe = next((p.device for p in ports if (p.vid, p.pid) == (0x303A, 0x1001)), None)
        if artframe:
            self.port.setCurrentText(artframe)
        header.addWidget(self.port)
        self.button('Refresh ports', self.refresh_ports, header)
        header.addWidget(QLabel('Camera'))
        self.camera_index = QSpinBox()
        header.addWidget(self.camera_index)
        self.button('Connect selected port', self.connect_device, header)
        stop = self.button('STOP  ·  Esc', self.halt, header)
        stop.setStyleSheet('background:#b42332;color:white;font-weight:bold;padding:12px;')
        root.addLayout(header)
        self.connection_status = QLabel('Not connected')
        root.addWidget(self.connection_status)
        split = QSplitter()
        root.addWidget(split, 1)
        split.addWidget(self.web)
        panel = QWidget()
        pv = QVBoxLayout(panel)
        self.telemetry = QLabel('Starting local viewer…')
        self.telemetry.setWordWrap(True)
        self.telemetry.setStyleSheet('font-size:18px;padding:12px;background:#172a35;')
        pv.addWidget(self.telemetry)
        controls = QHBoxLayout()
        pv.addLayout(controls)
        self.button('Home machine', lambda: self.command('home'), controls)
        self.button('Zero untouched gel', self.zero, controls)
        self.preparation = QLabel('1 Calibrate untouched gel → 2 Place object → 3 Tare Morph → 4 Capture')
        self.preparation.setWordWrap(True)
        pv.addWidget(self.preparation)
        self.arm = QCheckBox('Setup verified: limits, clearance, camera, model and physical stop')
        self.arm.setToolTip('Hardware is experimental. Verify force calibration on held-out objects with a load cell.')
        self.arm.toggled.connect(self.set_armed)
        pv.addWidget(self.arm)
        tabs = QTabWidget()
        pv.addWidget(tabs)
        manual = QWidget()
        mv = QVBoxLayout(manual)
        self.grid_table = QTableWidget(3, 3)
        self.grid_table.setMaximumHeight(180)
        self.grid_table.cellDoubleClicked.connect(self.cell)
        mv.addWidget(QLabel('Origin bottom-right • +X ↑ • +Y ←\nDouble-click: retract to Z60, then position'))
        mv.addWidget(self.grid_table)
        self.button('Apply grid settings', lambda: self.update_grid(self.get_settings()), mv)
        self.button('Fill full X/Y scan matrix', self.full_grid, mv)
        for title, action, args in [('Z + one step', 'step_z', (1,)), ('Z − one step', 'step_z', (-1,)),
                                    ('Lift to clearance', 'lift', ()), ('Press to target + capture', 'approach', ()),
                                    ('Capture current frame', 'capture', ()), ('Scan all cells', 'scan', ())]:
            self.button(title, lambda a=action, v=args: self.command(a, *v), mv)
        tabs.addTab(manual, 'Motion / grid')
        settings = QWidget()
        form = QFormLayout(settings)
        self.inputs = {}
        labels = {'max_x':'Maximum X (mm)', 'max_y':'Maximum Y (mm)', 'max_z':'Maximum Z (mm)',
                  'clearance':'Clearance Z (mm)', 'floor':'Lowest allowed Z (mm)', 'step':'Z step (mm)',
                  'approach_feed':'Descent (mm/min)', 'travel_feed':'Lift / travel (mm/min)',
                  'target':'Target force (N)', 'limit':'Force stop limit (N)', 'tolerance':'Target tolerance (N)',
                  'settle':'Settle time (s)', 'stale':'Feedback timeout (s)', 'origin_x':'Grid origin X (mm)',
                  'origin_y':'Grid origin Y (mm)', 'cell_width':'Sensor footprint X (mm)',
                  'cell_height':'Long edge Y (mm)', 'overlap':'Overlap fraction', 'rows':'Positions along Y', 'columns':'Positions along X'}
        for field in fields(Settings):
            spin = QSpinBox() if field.name in ('rows','columns') else QDoubleSpinBox()
            if isinstance(spin, QDoubleSpinBox):
                spin.setDecimals(3)
            spin.setRange(0, 10000)
            if field.name == 'floor':
                spin.setRange(-.5, 59.99)
            if field.name in ('max_x', 'max_y', 'max_z', 'clearance'):
                fixed = {'max_x':110, 'max_y':225, 'max_z':60, 'clearance':60}[field.name]
                spin.setRange(fixed, fixed)
            spin.setValue(getattr(Settings(), field.name))
            form.addRow(labels[field.name], spin)
            self.inputs[field.name] = spin
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(settings)
        tabs.addTab(scroll, 'Settings')
        calibration = QWidget()
        cv = QVBoxLayout(calibration)
        note = QLabel('Viewer calibration = geometry baseline.\nForce requires measured loads.\n\n1. Zero with no contact.\n2. Apply known loads using an external jig/load cell.\n3. Save labeled frames at several loads and shapes.\n4. Fit and validate with the calibration CLI.\n5. Load the model and verify on your setup.')
        note.setWordWrap(True)
        cv.addWidget(note)
        self.label_load = QDoubleSpinBox()
        self.label_load.setRange(0, 100)
        self.label_load.setSuffix(' N measured load')
        cv.addWidget(self.label_load)
        self.button('Save force-labeled sample', lambda: self.command('label', self.label_load.value()), cv)
        self.button('Load validated force model…', self.load_force, cv)
        self.button('Capture folder…', self.choose_output, cv)
        cv.addStretch()
        tabs.addTab(calibration, 'Calibration')
        morph_panel = QWidget()
        ml = QVBoxLayout(morph_panel)
        note = QLabel('Windows pressure only • separate Morph COM port\n'
                      'Mount the active rectangle parallel to machine X/Y. Enter its measured edges in machine coordinates. '
                      'These are scan limits, not machine home switches. Set Z clearance/floor in Settings.')
        note.setWordWrap(True)
        ml.addWidget(note)
        self.morph_port = QComboBox()
        self.morph_port.setEditable(True)
        self.morph_port.addItems([p.device for p in comports() if (p.vid, p.pid) == (0x2C2F, 0x0003)
                                 or 'sensel' in (p.description+' '+str(p.manufacturer)).lower()])
        ml.addWidget(self.morph_port)
        self.button('Connect Morph pressure', self.connect_morph, ml)
        self.pressure_view = QLabel('Morph disconnected')
        self.pressure_view.setMinimumHeight(125)
        ml.addWidget(self.pressure_view)
        self.pressure_text = QLabel('No pressure data')
        self.pressure_text.setWordWrap(True)
        ml.addWidget(self.pressure_text)
        self.button('Tare stationary object (probe lifted)', self.tare_morph, ml)
        self.button('Load measured force qualification…', self.qualify_morph, ml)
        self.button('Save pressure measurement…', self.save_pressure, ml)
        edge_form = QFormLayout()
        self.pad_inputs = {}
        for name in ('left', 'right', 'bottom', 'top', 'margin'):
            spin = QDoubleSpinBox()
            spin.setRange(0, 10000)
            spin.setDecimals(3)
            spin.setValue({'left':0, 'right':110, 'bottom':0, 'top':225, 'margin':0}[name])
            self.pad_inputs[name] = spin
            edge_form.addRow(name.capitalize()+' (machine mm)', spin)
        ml.addLayout(edge_form)
        self.pad_aligned = QCheckBox('XY alignment and edges verified')
        self.pad_aligned.setToolTip('The active rectangle must be parallel to machine X/Y; verify all four active-area edge measurements.')
        ml.addWidget(self.pad_aligned)
        self.button('Register edges + set first cell', self.register_pad, ml)
        morph_scroll = QScrollArea()
        morph_scroll.setWidgetResizable(True)
        morph_scroll.setWidget(morph_panel)
        tabs.addTab(morph_scroll, 'Morph pressure')
        self.events = QPlainTextEdit()
        self.events.setReadOnly(True)
        self.events.setMaximumBlockCount(200)
        self.events.setMaximumHeight(150)
        pv.addWidget(self.events)
        split.addWidget(panel)
        split.setSizes([1020, 440])
        panel.setMinimumWidth(380)
        self.statusBar().showMessage('Simulation • No hardware movement on startup')
        self.setStyleSheet('QWidget {background:#101b23;color:#dce5ea;font-family:Segoe UI;font-size:12px;} '
            'QPushButton {background:#263b48;border:1px solid #3b5463;border-radius:3px;padding:7px;} '
            'QPushButton:hover {background:#365464;} QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox {background:#20313e;padding:4px;} '
            'QTabBar::tab {padding:8px;} QHeaderView::section {background:#263b48;}')
        self.update_grid(Settings())

    def try_action(self, callback):
        try:
            callback()
        except Exception as e:
            self.log(str(e))

    def log(self, text):
        self.events.appendPlainText(time.strftime('%H:%M:%S  ') + text)
        self.statusBar().showMessage(text)
        if text.startswith('CAPTURE:'):
            self.web.grab().save(str(Path(text[8:])/'viewer.png'))

    def connect_device(self):
        if self.engine and self.engine.busy:
            raise RuntimeError('Stop the running operation before reconnecting')
        if self.camera:
            self.camera.stop.set()
            self.camera.join(timeout=2)
            if self.camera.is_alive():
                raise RuntimeError('Camera is not responding; close the app before reconnecting')
        if self.engine:
            self.engine.close()
        if self.morph:
            self.morph.close()
            self.morph = None
        machine = SimMachine() if self.mode.currentIndex() == 0 else SerialMachine(self.port.currentText())
        self.engine = Engine(machine, self.bridge.message.emit, self.output)
        self.connected_at = time.monotonic()
        self.arm.setChecked(False)
        self.pending_zero = False
        self.camera_packet = None
        self.in_flight = False
        self.camera = Camera(machine, self.camera_index.value(), self.queue_frame, self.bridge.message.emit)
        self.camera.start()
        self.log('Connected in ' + ('SIMULATION' if machine.simulated else 'HARDWARE — home and verify setup before arming'))

    def refresh_ports(self):
        from serial.tools.list_ports import comports
        selected = self.port.currentText().strip()
        self.port.clear()
        for port in comports():
            self.port.addItem(port.device)
            self.port.setItemData(self.port.count()-1, port.description, Qt.ToolTipRole)
        self.port.setEditText(selected)
        self.log('Port list refreshed. Select the ArtFrame COM port, then Connect selected port.')

    def get_settings(self):
        result = Settings(**{name: spin.value() for name, spin in self.inputs.items()})
        result.validate()
        return result

    def command(self, action, *args):
        if self.engine is None:
            raise RuntimeError('Connect first')
        if self.engine.busy:
            raise RuntimeError('Wait for the current operation')
        self.engine.settings = self.get_settings()
        self.update_grid(self.engine.settings)
        self.engine.submit(action, *args)

    def update_grid(self, settings):
        self.grid_table.setRowCount(settings.columns)
        self.grid_table.setColumnCount(settings.rows)
        for row, col, x, y in settings.grid():
            self.grid_table.setItem(settings.columns-1-col, settings.rows-1-row,
                                   QTableWidgetItem(f'X {x:.1f}\nY {y:.1f}'))
        self.grid_table.resizeRowsToContents()

    def cell(self, row, col):
        def go():
            s = self.get_settings()
            self.command('goto', s.origin_x+(s.columns-1-row)*s.cell_width*(1-s.overlap),
                         s.origin_y+(s.rows-1-col)*s.cell_height*(1-s.overlap))
        self.try_action(go)

    def full_grid(self):
        if self.engine and self.engine.busy:
            raise RuntimeError('Wait for motion to finish')
        s = self.get_settings().full_grid()
        for name, control in self.inputs.items():
            control.setValue(getattr(s, name))
        self.update_grid(s)
        self.log(f'Full matrix: {s.columns} along X × {s.rows} along Y = {s.columns*s.rows} cells; X short edge, Y long edge')

    def zero(self):
        if not self.engine:
            raise RuntimeError('Connect first')
        if self.engine.busy:
            raise RuntimeError('Cannot recalibrate during motion')
        self.arm.setChecked(False)
        self.engine.reference = None
        self.engine.calibrated_at = None
        if self.morph:
            self.morph.clear_tare()
        self.pending_zero = True
        self.zero_requested_at = time.monotonic()
        self.web.page().runJavaScript('atlasCalibrate()')
        self.log('Zeroing: leave gel untouched for 50 processed frames')

    @Slot(object, str)
    def blank_archived(self, folder, error):
        self.log(f'Blank save failed • {folder} • {error}' if error else f'Untouched reference saved • {folder/"untouched.png"}')

    def set_armed(self, enabled):
        if not self.engine:
            return
        if not enabled and self.engine.busy and self.engine.armed:
            self.halt()
        force_ready = self.engine.model is not None
        if self.engine.morph:
            try:
                self.engine.morph.force()
                force_ready = self.engine.pad is not None
            except Exception:
                force_ready = False
        if enabled and not self.engine.machine.simulated and (not self.engine.machine.ready or self.engine.reference is None or not force_ready):
            self.arm.setChecked(False)
            self.log('Home and zero; qualify/tare Morph and register edges, or load an image force model')
            return
        self.engine.armed = enabled

    def load_force(self):
        if self.engine.busy:
            raise RuntimeError('Cannot replace a model during motion')
        path, _ = QFileDialog.getOpenFileName(self, 'Force calibration', '', 'JSON (*.json)')
        if path:
            model = ForceModel(path)
            if model.data.get('simulated', True):
                raise ValueError('Simulation calibration cannot arm hardware')
            self.engine.model = model
            self.arm.setChecked(False)
            self.log(f'Loaded force model; held-out maximum error {model.data["validation_max_error_n"]:.3f} N')

    def choose_output(self):
        if self.engine.busy:
            raise RuntimeError('Wait for acquisition to finish')
        path = QFileDialog.getExistingDirectory(self, 'Capture folder', str(self.output))
        if path:
            self.output = Path(path)
            self.engine.output = self.output

    @Slot(str)
    def receive(self, text):
        if not self.engine:
            return
        try:
            p = json.loads(text)
            if p['stamp'] < self.connected_at:
                return
            rgba = np.frombuffer(base64.b64decode(p['rgba']), np.uint8).reshape(240, 320, 4)
            rgb = rgba[:, :, :3].copy()
            depth, gx, gy = [np.frombuffer(base64.b64decode(p[k]), '<f4').reshape(240, 320).copy() for k in ('depth','gx','gy')]
            signature = p['signature']
            if self.pending_zero and p['calibrated'] and p['stamp'] > self.zero_requested_at:
                self.engine.reference = rgb.copy()
                self.engine.calibration_signature = signature
                self.pending_zero = False
                self.engine.calibrated_at = time.monotonic()
                self.log('Untouched reference and depth baseline acquired')
                self.blank_archive.save(self.engine.reference,signature,json.loads(signature)['source'],
                                       self.engine.machine.simulated,frames=1,image_space='processed crop')
            if not p['calibrated'] or signature != self.engine.calibration_signature:
                self.engine.reference = None
                self.engine.armed = False
                self.engine.calibrated_at = None
                if self.morph:
                    self.morph.clear_tare()
            reference = self.engine.reference
            f = features(rgb, reference if reference is not None else rgb)
            force, error = None, 0.
            if self.engine.machine.simulated:
                force = float(p['simulatedForce'])
            elif not self.engine.morph and self.engine.model and reference is not None:
                if self.engine.model.data.get('processing_signature') != signature:
                    raise ValueError('Camera/crop/processing differs from force model')
                force, error = self.engine.model.predict(f)
            normals = np.stack([-gx, -gy, np.ones_like(gx)], axis=2)
            normals /= np.linalg.norm(normals, axis=2, keepdims=True)
            mask = (np.linalg.norm(rgb.astype(float)-(reference if reference is not None else rgb), axis=2)>15).astype(np.uint8)*255
            obs = Observation(rgb, mask, depth, normals, f, float(p['stamp']), int(p['sequence']), force, error,
                              'Golan / GelSight MLP + DCT baseline; solver units')
            self.engine.publish(obs, signature)
        except Exception as error:
            # Rejected frames cannot refresh the feedback watchdog.
            self.statusBar().showMessage(f'Feedback rejected: {error}')

    def refresh(self):
        selected = self.port.currentText().strip()
        if self.engine is None:
            self.connection_status.setText(f'ArtFrame port selected: {selected} • not connected')
        elif self.engine.machine.simulated:
            self.connection_status.setText(f'SIMULATOR • ArtFrame port selected: {selected}; select ArtFrame + GelSight and connect to use hardware')
        else:
            active = self.engine.machine.serial.port
            pending = f' • selected {selected}: click Connect selected port to switch' if selected.casefold() != active.casefold() else ''
            self.connection_status.setText(f'ArtFrame connection: {active}{pending}')
        if self.camera_packet is not None and not self.in_flight:
            packet, self.camera_packet = self.camera_packet, None
            self.in_flight = True
            self.bridge.frame.emit(packet)
        if not self.engine:
            return
        obs = self.engine.snapshot()
        if self.morph:
            try:
                pf = self.morph.snapshot()
                display = pf.grams
                baseline_map = getattr(self.morph, 'baseline_map', None)
                if baseline_map is not None:
                    display = display - baseline_map
                    colors = np.clip(127.5+display/max(1.,float(np.abs(display).max()))*127.5,0,255).astype(np.uint8)
                    pixels = cv2.applyColorMap(colors, cv2.COLORMAP_TURBO)
                else:
                    pixels = cv2.applyColorMap(np.clip(display/max(1.,float(display.max()))*255,0,255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
                img = QImage(pixels.data, 185, 105, pixels.strides[0], QImage.Format_RGB888).copy()
                self.pressure_view.setPixmap(QPixmap.fromImage(img).scaled(370, 210, Qt.KeepAspectRatio))
                delta = '' if self.morph.baseline is None else f' | nominal Δ {(pf.total-self.morph.baseline)*.00980665:.3f} N'
                map_label = 'CHANGE since tare (sensor-native orientation)' if baseline_map is not None else 'Raw load (sensor-native orientation)'
                self.pressure_text.setText(f'{pf.total:.2f} g equivalent{delta}\n{map_label}\nUSB {self.morph.serial_number}; display auto-scaled')
            except Exception as error:
                self.pressure_text.setText(str(error))
                if self.engine.armed:
                    self.halt()
            if self.engine.morph:
                try:
                    obs = self.engine.observe()
                except Exception as error:
                    obs = None
                    self.statusBar().showMessage(str(error))
                    if self.engine.armed:
                        self.halt()
        stage = 'Calibrate untouched gel first'
        if self.engine.reference is not None:
            stage = 'Gel calibrated. Place object, then tare Morph.'
            if self.morph and self.morph.baseline is not None:
                stage = 'Gel calibrated; object tare stored for this session. Verify limits/force qualification before capture.'
        self.preparation.setText(stage)
        pos = self.engine.machine.position
        coordinate = 'Position unavailable' if pos is None else '  '.join(f'{axis} {v:.3f}' for axis,v in zip('XYZ',pos))
        force = 'Force uncalibrated' if obs is None or obs.force is None else f'{obs.force:.3f} N  ± {obs.uncertainty:.3f} N empirical error'
        age = '' if obs is None else f'  |  frame age {time.monotonic()-obs.stamp:.2f}s'
        mode = 'MORPH FORCE' if self.engine.morph else ('SIMULATED FORCE' if self.engine.machine.simulated else 'IMAGE FORCE ESTIMATE')
        self.telemetry.setText(f'{mode}\n{force}\n{coordinate}\n{"BUSY" if self.engine.busy else "IDLE"}{age}')
        if not self.engine.armed and self.arm.isChecked():
            self.arm.setChecked(False)

    def queue_frame(self, packet):
        # Latest-only mailbox: renderer load must never build a queue of stale camera frames.
        self.camera_packet = packet

    def frame_consumed(self):
        self.in_flight = False

    def halt(self):
        if self.engine:
            self.engine.halt()

    def morph_idle(self):
        if not self.engine or self.engine.busy or self.engine.armed:
            raise RuntimeError('Connect the workstation, finish motion and disarm before changing Morph setup')

    def connect_morph(self):
        self.morph_idle()
        port = self.morph_port.currentText().strip()
        if not port or (not self.engine.machine.simulated and port.casefold() == self.port.currentText().strip().casefold()):
            raise ValueError('Select a separate Morph COM port')
        if self.morph:
            self.morph.close()
        self.engine.morph = None
        self.morph = None
        self.engine.pad = None
        self.morph = Morph(port, self.bridge.message.emit)
        if not self.engine.machine.simulated:
            self.engine.morph = self.morph
        else:
            self.log('Morph pressure preview only; simulator motion still uses simulated force')

    def tare_morph(self):
        self.morph_idle()
        if not self.morph:
            raise RuntimeError('Connect Morph first')
        if self.engine.machine.simulated:
            raise RuntimeError('Select the real workstation to run the calibration → object tare workflow')
        self.command('tare_object')

    def save_pressure(self):
        if not self.morph:
            raise RuntimeError('Connect Morph first')
        frame = self.morph.snapshot()
        path, _ = QFileDialog.getSaveFileName(self, 'Save full pressure measurement', 'morph-pressure.npz', 'NumPy (*.npz)')
        if path:
            np.savez_compressed(path, grams=frame.grams, total_grams=frame.total,
                                baseline_grams=np.nan if self.morph.baseline is None else self.morph.baseline,
                                monotonic_stamp=frame.stamp, device_time=frame.device_time,
                                serial_number=self.morph.serial_number)
            self.log('Saved full-resolution pressure measurement')

    def qualify_morph(self):
        self.morph_idle()
        if not self.morph:
            raise RuntimeError('Connect Morph first')
        path, _ = QFileDialog.getOpenFileName(self, 'Measured Morph qualification', '', 'JSON (*.json)')
        if path:
            self.morph.load_profile(path)
            self.log('Loaded Morph force qualification')

    def register_pad(self):
        self.morph_idle()
        if not self.morph or not self.pad_aligned.isChecked():
            raise RuntimeError('Connect Morph and verify axis alignment and measured active-area edges')
        self.morph.snapshot()
        pad = PadBounds(**{k: v.value() for k, v in self.pad_inputs.items()})
        pad.validate()
        s = self.get_settings()
        for x, y in ((pad.left, pad.bottom), (pad.right, pad.top)):
            s.check((x, y, s.clearance))
        dims = sorted(self.morph.dimensions)
        measured = sorted((pad.right-pad.left, pad.top-pad.bottom))
        if any(a > b+2 for a, b in zip(measured, dims)):
            raise ValueError('Scan region is larger than the device active area')
        x, y = pad.left+pad.margin+s.cell_width/2, pad.bottom+pad.margin+s.cell_height/2
        pad.check(x, y, s.cell_width, s.cell_height)
        self.engine.pad = pad
        self.inputs['origin_x'].setValue(x)
        self.inputs['origin_y'].setValue(y)
        self.update_grid(self.get_settings())
        self.log('Morph XY edges registered. Machine home and Z limits remain separate.')

    def closeEvent(self, event):
        if self.camera:
            self.camera.stop.set()
        if self.engine:
            self.engine.close()
        if self.morph:
            self.morph.close()
        self.server.shutdown()
        self.server.server_close()
        self.blank_archive.close()
        event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke-screenshot', type=Path)
    parser.add_argument('--full-grid-preview', action='store_true')
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    window = Window()
    window.show()
    if args.full_grid_preview:
        window.setWindowTitle('Tactile Atlas — SIMULATION / full scan preview')
        window.full_grid()
    if args.smoke_screenshot:
        def finish():
            args.smoke_screenshot.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(args.smoke_screenshot))
            obs = window.engine.snapshot() if window.engine else None
            print('SMOKE_FRAME', obs.sequence if obs else None, flush=True)
            window.close()
            app.exit(0 if obs is not None else 2)
        QTimer.singleShot(20000, finish)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
