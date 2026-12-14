"""Motion-only ArtFrame grid remote. Run with python -m tactile_atlas.grid_remote."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

# Sensor processing must continue when another native window covers the viewer.
# Preserve user-supplied Chromium flags; these only disable background throttling.
_preview_flags = ('--disable-background-timer-throttling', '--disable-renderer-backgrounding',
                  '--disable-backgrounding-occluded-windows')
os.environ['QTWEBENGINE_CHROMIUM_FLAGS'] = ' '.join(dict.fromkeys(
    os.environ.get('QTWEBENGINE_CHROMIUM_FLAGS','').split()+list(_preview_flags)))

from PySide6.QtCore import qInstallMessageHandler, QEvent, QObject, QProcess, QTimer, Qt, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout,
    QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMenu, QPlainTextEdit, QPushButton, QSlider, QTableWidget, QTableWidgetItem, QWidget, QVBoxLayout)
from serial.tools.list_ports import comports

from .motion import SerialMachine, Settings, SimMachine, Stopped
from .grid_views import Gallery, HeadPositionTable, SensorWindow
from .app import ROOT
from .native_gel import save_native


GRID = Settings().full_grid()
CELLS = {(x_index, y_index): (x, y) for y_index, x_index, x, y in GRID.grid()}
DIRECTIONS = {'8': (1, 0), '2': (-1, 0), '4': (0, 1), '6': (0, -1)}


def nearest(position):
    x, y = position[:2]
    return min(CELLS, key=lambda key: (CELLS[key][0]-x)**2 + (CELLS[key][1]-y)**2)


class GridMotion:
    def __init__(self, machine, report=lambda message: None):
        self.report = report
        self.speed_multiplier = 1
        self.machine = machine
        self.stopped = threading.Event()
        self.faulted = False

    def guard(self):
        if self.stopped.is_set():
            raise Stopped('Stopped')

    def halt(self):
        self.stopped.set()

    def confirm_stop(self):
        m = self.machine
        if not m.simulated:
            # The worker owns all serial writes, including cancellation. A queued
            # UI stop therefore cannot race a command dispatched just afterwards.
            deadline = time.monotonic()+5
            idle_reports = 0
            while idle_reports < 2:
                m.write(b'\x85')
                state, _ = m.query_status()
                if state not in ('Idle', 'Jog'):
                    raise RuntimeError(f'Controller stopped in {state}')
                idle_reports = idle_reports+1 if state == 'Idle' else 0
                if time.monotonic() > deadline:
                    raise TimeoutError('Could not verify end of jog')
                time.sleep(.05)
        return 'Stopped • press 5 to snap to the nearest cell'

    def move(self, target, feed):
        m = self.machine
        GRID.check(target)
        base_feed = feed
        feed *= self.speed_multiplier
        self.report(f"Move target XYZ {target} mm at {feed:g} mm/min")
        if m.simulated:
            m.move(target, feed, self.guard)
            self.report(f"Simulator reached {m.position}")
            return
        x, y, z = target
        # The controller can cap a requested feed at its axis rate.
        timeout = max(10, math.dist(m.position, target)/base_feed*60+10)
        m.command(f'$J=G21 G90 G53 X{x:.4f} Y{y:.4f} Z{z:.4f} F{feed:.3f}',
                  self.guard, target, timeout=timeout)
        self.report(f"ArtFrame reached {m.position}")

    def run(self, key, progress, model_step=None):
        self.guard()
        m = self.machine
        if not m.simulated:
            state, _ = m.query_status(self.guard)
            if state != 'Idle':
                return f'Controller is {state}. Move skipped.'
        try:
            GRID.check(m.position)
        except ValueError as error:
            return f'Move skipped • {error}'
        start = nearest(m.position)
        if key in DIRECTIONS:
            dx, dy = DIRECTIONS[key]
            target = start[0]+dx, start[1]+dy
            if target not in CELLS:
                return 'Grid edge reached'
            route = [target]
        elif key == 'run':
            route = list(CELLS)
        elif key == 'model':
            cell, height = model_step
            if cell not in CELLS or not 0 <= height <= GRID.clearance:
                raise ValueError('Invalid model cell or height')
            route = [cell]
        elif key == 'finish_model':
            if abs(m.position[2]-GRID.clearance)>.005:
                self.move((*m.position[:2],GRID.clearance),350)
            return 'Model route complete at Z60'
        elif key == '5':
            route = [start]
        elif key in ('3', '9'):
            x, y, z = m.position
            target = (x, y, round(z + (5 if key == '9' else -5), 3))
            if not GRID.floor <= target[2] <= GRID.clearance:
                return 'A full 5 mm jog would cross the Z limit'
            if key == '3':
                try:
                    GRID.check_footprint(x, y)
                except ValueError:
                    return 'Down jog skipped • press 5 to center the head on a valid cell'
            route = []
        else:
            raise ValueError('Unknown control')
        if not route:
            self.move(target, 60)
            return 'Z jog complete'
        for n, cell in enumerate(route, 1):
            self.guard()
            x, y, z = m.position
            if abs(z-GRID.clearance) > .005:
                self.move((x, y, GRID.clearance), 350 if key=='model' else 60)
            x, y = CELLS[cell]
            if key != '5' or max(abs(m.position[0]-x), abs(m.position[1]-y)) > .005:
                self.move((x, y, GRID.clearance), 350)
            if key=='model' and height<GRID.clearance:
                self.move((x,y,height),5)
            progress(cell, n, len(route))
        if key=='model':
            return f'At X{x:g} Y{y:g} Z{height:g} • Enter captures • + confirms and retracts'
        if key == '5':
            return f'Centered on X {x:g}, Y {y:g} • ready for keyboard movement'
        return f'Visited {len(route)} of {len(route)} cells'


class Events(QObject):
    activity = Signal(str)
    visited = Signal(object, int, int)
    finished = Signal(str)
    capture_written = Signal(object, object, object, str)


class ManualGridMachine(SimMachine):
    """Virtual grid coordinates with real sensors; never opens an ArtFrame port."""
    manual_capture = True

    def __init__(self):
        super().__init__()
        self.position = (*CELLS[0, 0], GRID.clearance)
        self.ready = True


class Remote(QWidget):
    def __init__(self, detect=False, manual=False):
        super().__init__()
        self.setWindowTitle('ArtFrame • Motion-only grid')
        self.resize(790, 590)
        self.motion = None
        self.busy = False
        self.closing = False
        self.settled_at = time.monotonic()
        self.last_poll = 0.
        self.position_valid = False
        self.pending_capture = None
        self.saving_capture = self.close_after_save = False
        self.plan = []
        self.next_model = None
        self.pending_model = None
        self.manual_route = None
        self.importer = QProcess(self)
        self.importer.finished.connect(self.import_finished)
        self.sensors = SensorWindow()
        from .video_recorder import RecorderWindow
        self.recorder = RecorderWindow(self.sensors)
        from .wrinkle_live import WrinkleWindow
        self.wrinkles = WrinkleWindow(self.sensors, capture=self.capture_cell)
        self.gallery = Gallery(GRID)
        self.legacy_root = self.gallery.root
        self.project_root = self.legacy_root.parent/'projects'
        self.project_state = self.legacy_root/'active-project.txt'
        if self.project_state.is_file():
            saved = self.project_root/self.project_state.read_text(encoding='utf8').strip()
            if saved.parent == self.project_root and saved.is_dir():
                self.gallery.root = saved
                self.gallery.set_source(False)
        self.reconstruction = QProcess(self)
        self.reconstruction.finished.connect(self.reconstruction_finished)
        self.reconstruction.readyReadStandardOutput.connect(self.reconstruction_output)
        self.close_after_processing = False
        self.events = Events()
        self.terminal = QPlainTextEdit()
        self.terminal.setWindowTitle('Activity terminal • ArtFrame and sensors')
        self.terminal.resize(720,320)
        self.log_file = None
        try:
            logs = Path(__file__).resolve().parents[1]/'logs'
            logs.mkdir(exist_ok=True)
            name = datetime.now().strftime('artframe-%Y%m%d-%H%M%S-%f.log')
            self.log_file = (logs/name).open('x', encoding='utf-8', buffering=1)
            self.terminal.setToolTip(str(logs/name))
        except OSError as error:
            self.log_activity(f'Cannot open activity log: {error}')
        self.terminal.setReadOnly(True)
        self.terminal.setMaximumBlockCount(5000)
        self.events.activity.connect(self.log_activity)
        self.sensors.activity.connect(self.log_activity)
        self.events.visited.connect(self.visited)
        self.events.finished.connect(self.finished)
        self.events.capture_written.connect(self.capture_written)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        layout.addLayout(header)
        header.addWidget(QLabel('ArtFrame adapter'))
        self.port = QComboBox()
        header.addWidget(self.port, 1)
        self.refresh_button = QPushButton('Refresh')
        self.refresh_button.clicked.connect(self.refresh_ports)
        header.addWidget(self.refresh_button)
        self.connect_button = QPushButton('Connect all devices')
        self.connect_button.clicked.connect(self.connect_port)
        header.addWidget(self.connect_button)
        self.homed = QCheckBox('Machine is homed and the Z60 travel path is clear')
        layout.addWidget(self.homed)
        speeds = QHBoxLayout()
        layout.addLayout(speeds)
        self.speed_label = QLabel('Motion speed 1× • Z jog 60 mm/min')
        speeds.addWidget(self.speed_label)
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(1,20)
        self.speed.setValue(1)
        self.speed.setToolTip('Applies to each new XY or Z move, including descent')
        self.speed.valueChanged.connect(self.set_speed)
        speeds.addWidget(self.speed)
        models = QHBoxLayout()
        layout.addLayout(models)
        self.load_button = QPushButton('Load model / height plan')
        self.load_button.clicked.connect(self.choose_model)
        models.addWidget(self.load_button)
        self.clear_button = QPushButton('Clear model')
        self.clear_button.clicked.connect(self.clear_model)
        models.addWidget(self.clear_button)
        advance = QPushButton('+  Confirm and advance')
        advance.clicked.connect(lambda: self.action('+'))
        models.addWidget(advance)
        self.registered = QCheckBox('Model aligned to the fixed test object in machine X, Y and Z')
        self.registered.hide()
        layout.addWidget(self.registered)
        self.coords = QLabel()
        layout.addWidget(self.coords)
        self.grid = HeadPositionTable(GRID.columns, GRID.rows)
        self.grid.setSelectionMode(QTableWidget.NoSelection)
        self.grid.setHorizontalHeaderLabels([f'Y {CELLS[0,i][1]:g}' for i in reversed(range(GRID.rows))])
        self.grid.setVerticalHeaderLabels([f'X {CELLS[i,0][0]:g}' for i in reversed(range(GRID.columns))])
        self.grid.horizontalHeader().setDefaultSectionSize(42)
        self.grid.setEditTriggers(QTableWidget.NoEditTriggers)
        self.grid.setFocusPolicy(Qt.NoFocus)
        self.grid.cellClicked.connect(self.select_manual_cell)
        matrix_layout = QHBoxLayout()
        layout.addLayout(matrix_layout,1)
        matrix_layout.addWidget(self.grid,1)
        z_layout = QVBoxLayout()
        matrix_layout.addLayout(z_layout)
        self.z_label = QLabel('Z —')
        z_layout.addWidget(self.z_label)
        z_layout.addWidget(QLabel('60 mm'))
        self.z_slider = QSlider(Qt.Vertical)
        self.z_slider.setRange(-50,6000)
        self.z_slider.setFocusPolicy(Qt.NoFocus)
        self.z_slider.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.z_slider.setToolTip('Reported machine Z')
        self.z_slider.wheelEvent = lambda event: event.ignore()
        z_layout.addWidget(self.z_slider,1,Qt.AlignHCenter)
        z_layout.addWidget(QLabel('−0.5 mm'))
        view_controls = QHBoxLayout()
        layout.addLayout(view_controls)
        self.project_button = QPushButton(self.project_caption())
        menu = QMenu(self.project_button)
        menu.addAction('New collection…', self.new_project)
        menu.addAction('Open collection…', self.open_project)
        menu.addAction('Open original captures', lambda: self.switch_project(self.legacy_root))
        menu.addAction('Reconstruct collection…', self.build_collection)
        menu.addAction('Update mesh • new / changed cells only', self.update_collection)
        menu.addAction('Export selected full-resolution RGB / depth / normals…', self.export_capture)
        menu.addAction('Export native-resolution meshes…', self.export_native_meshes)
        menu.addAction('Reconstruct with wrinkle CNN…', lambda: self.build_collection(True))
        menu.addAction('Align cell photos…', self.open_alignment)
        menu.addAction('GelSight video recorder…', lambda: (self.recorder.show(),self.recorder.raise_()))
        self.project_button.setMenu(menu)
        view_controls.addWidget(self.project_button)
        for title,window in [('Live sensors',self.sensors),('Wrinkles',self.wrinkles),('Cell captures',self.gallery),('Activity terminal',self.terminal)]:
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False,w=window: (w.show(), w.raise_()))
            view_controls.addWidget(button)
        capture_button = QPushButton('Enter  Capture cell')
        capture_button.clicked.connect(self.capture_cell)
        view_controls.addWidget(capture_button)
        self.auto_update = QCheckBox('Update mesh after each capture')
        post_controls = QHBoxLayout()
        post_controls.addWidget(self.auto_update)
        update_button = QPushButton('Update changed mesh cells')
        update_button.clicked.connect(self.update_collection)
        post_controls.addWidget(update_button)
        layout.addLayout(post_controls)
        self.update_pending = False
        buttons = QGridLayout()
        layout.addLayout(buttons)
        for key, title, row, col in [('8','8  Up',0,1), ('2','2  Down',1,1),
                                     ('4','4  Left',1,0), ('6','6  Right',1,2),
                                     ('9','9  Z +5 mm',0,3), ('3','3  Z −5 mm',1,3),
                                     ('run','7  Run all 176 cells',0,0), ('0','0  Stop route / jog',0,2),
                                     ('5','5  Snap to nearest cell',2,1)]:
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False,k=key:self.action(k))
            if key == '0':
                button.setStyleSheet('background:#aa2028;color:white;font-weight:bold')
            buttons.addWidget(button,row,col)
        self.status = QLabel('Select an adapter and connect.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.refresh_ports()
        QApplication.instance().installEventFilter(self)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_position)
        self.timer.start(100)
        if manual:
            self.port.setCurrentIndex(self.port.findData('manual'))
            QTimer.singleShot(0, self.connect_port)
        elif detect and self.port.currentData() not in ('manual', ''):
            QTimer.singleShot(0, self.connect_port)

    def log_activity(self, message):
        stamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        line = f'{stamp}  {message}'
        self.terminal.appendPlainText(line)
        if self.log_file:
            try:
                self.log_file.write(line+'\n')
            except OSError as error:
                self.log_file.close()
                self.log_file = None
                self.terminal.appendPlainText(f'Cannot write session log: {error}')

    def report(self, message):
        self.status.setText(message)
        self.log_activity(message)

    def project_caption(self):
        return 'Collection • '+('Original' if self.gallery.root == self.legacy_root else self.gallery.root.name)

    def capture_source(self):
        if self.motion and getattr(self.motion.machine, 'manual_capture', False):
            return 'manual'
        return bool(self.motion and self.motion.machine.simulated)

    def select_manual_cell(self, row, column):
        if self.capture_source() != 'manual' or self.saving_capture:
            return
        cell = GRID.columns-1-row, GRID.rows-1-column
        self.cancel_capture('Grid selection changed')
        self.motion.machine.position = (*CELLS[cell], self.motion.machine.position[2])
        self.settled_at = time.monotonic()
        self.update_position()
        self.report(f'Manual cell {cell} • place the sensor, Enter captures; no machine motion')

    def manual_action(self, key):
        if self.saving_capture:
            self.report('Finish saving before changing the manual cell')
            return
        self.cancel_capture('Manual grid selection changed')
        machine = self.motion.machine
        cell = nearest(machine.position)
        height = machine.position[2]
        if key == '0':
            self.manual_route = None
            self.report('Manual route stopped • select any cell to continue')
            return
        if key == 'run':
            self.manual_route = iter(self.plan or [(c, GRID.clearance) for c in CELLS])
            key = '+'
        if key == '+':
            if self.manual_route is None:
                route = list(CELLS)
                index = route.index(cell)+1
                if index == len(route):
                    self.report('Last cell reached')
                    return
                cell = route[index]
            else:
                step = next(self.manual_route, None)
                if step is None:
                    self.manual_route = None
                    self.report('Manual grid route complete')
                    return
                cell, height = step
        elif key in DIRECTIONS:
            delta = DIRECTIONS[key]
            target = cell[0]+delta[0], cell[1]+delta[1]
            if target not in CELLS:
                self.report('Grid edge reached • selection unchanged')
                return
            cell = target
        elif key in ('3', '9'):
            height = min(GRID.clearance, max(GRID.floor, height+(5 if key=='9' else -5)))
        elif key != '5':
            return
        machine.position = (*CELLS[cell], height)
        self.settled_at = time.monotonic()
        self.update_position()
        self.report(f'Manual cell {cell} • Enter captures • + next • Z is an annotation, no machine motion')

    def export_capture(self):
        folder = self.gallery.selected_folder
        if folder is None:
            self.report('Select a saved cell in Cell captures first')
            return
        self.wrinkles.saved_folder = folder
        self.wrinkles.show()
        self.wrinkles.export()

    def update_collection(self):
        if self.reconstruction.state() != QProcess.NotRunning:
            self.update_pending = True
            self.report('Mesh update queued after the current job')
            return
        if not any(self.gallery.directory.glob('*/capture.json')):
            self.report('Capture a cell first')
            return
        self.update_pending = False
        self.build_path = self.gallery.root/'incremental'/self.gallery.directory.name
        self.reconstruction.start(sys.executable, ['-m', 'tactile_atlas.incremental',
                                  str(self.gallery.directory), str(self.build_path)])
        self.report(f'Updating changed cells and affected mesh sections • {self.build_path}')

    def switch_project(self, path):
        if self.saving_capture:
            self.report('Finish saving before changing collections')
            return
        self.cancel_capture('Collection changed')
        self.legacy_root.mkdir(parents=True,exist_ok=True)
        state = self.project_state.with_suffix('.tmp')
        state.write_text('' if path == self.legacy_root else path.name,encoding='utf8')
        state.replace(self.project_state)
        self.gallery.root = path
        self.gallery.set_source(self.capture_source())
        self.project_button.setText(self.project_caption())
        self.report(f'Capture destination • {self.gallery.directory}')

    def new_project(self):
        name, ok = QInputDialog.getText(self,'New collection','Collection name')
        if not ok:
            return
        name = name.strip()
        if not name or not all(c.isalnum() or c in ' -_' for c in name):
            self.report('Use letters, numbers, spaces, hyphens or underscores in the collection name')
            return
        try:
            path = self.project_root/name
            path.mkdir(parents=True,exist_ok=False)
            self.switch_project(path)
        except OSError as error:
            self.report(str(error))

    def open_project(self):
        choices = sorted(p.name for p in self.project_root.glob('*') if p.is_dir())
        if not choices:
            self.report('No saved collections yet')
            return
        name, ok = QInputDialog.getItem(self,'Open collection','Collection',choices,0,False)
        if ok:
            self.switch_project(self.project_root/name)

    def open_alignment(self):
        scans = list((self.gallery.root/'reconstructions').glob('*/reconstruction.json'))
        if scans:
            scan = max(scans,key=lambda path:path.stat().st_mtime)
        else:
            file,_ = QFileDialog.getOpenFileName(self,'Choose a reconstructed scan',str(self.gallery.root),'Reconstruction (reconstruction.json)')
            if not file:
                return
            scan = Path(file)
        started,_ = QProcess.startDetached(sys.executable,['-m','tactile_atlas.alignment_editor',str(scan.parent)])
        if not started:
            self.report('Could not start the wrinkle alignment editor')

    def export_native_meshes(self):
        if self.reconstruction.state() != QProcess.NotRunning:
            self.report('Reconstruction already running')
            return
        if not any(self.gallery.directory.glob('*/capture.json')):
            self.report('Capture a cell in this collection first')
            return
        self.build_path = self.gallery.root/'native-meshes'/str(time.time_ns())
        self.reconstruction.start(sys.executable,['-m','tactile_atlas.mesh_export',
            str(self.gallery.directory),str(self.build_path),'--batch','--full-sensor'])
        self.report(f'Exporting every native sensor sample • {self.build_path}')

    def build_collection(self, with_cnn=False):
        if self.reconstruction.state() != QProcess.NotRunning:
            self.report('Reconstruction already running')
            return
        if not any(self.gallery.directory.glob('*/capture.json')):
            self.report('Capture a cell in this collection first')
            return
        extra = []
        if with_cnn:
            weights = Path(__file__).resolve().parents[1]/'research/py3dcal/gsmini.onnx'
            if not weights.is_file():
                chosen, _ = QFileDialog.getOpenFileName(self,'GS Mini TouchNet weights','','ONNX (*.onnx)')
                if not chosen:
                    return
                weights = Path(chosen)
            extra = ['--touchnet',str(weights)]
        model, _ = QFileDialog.getOpenFileName(self,'Textured scan (Cancel for tactile-only)','', 'OBJ (*.obj)')
        self.build_path = self.gallery.root/'reconstructions'/str(time.time_ns())
        self.reconstruction.start(sys.executable,['-m','tactile_atlas.reconstruct',str(self.gallery.directory),
                                  str(self.build_path)]+(['--model',model] if model else [])+extra)
        self.report(f'Reconstructing • {self.build_path}')

    def reconstruction_finished(self, code, status):
        if code == 0:
            self.report(f'Reconstruction saved • {self.build_path}')
            upload = self.build_path/'surface-upload.glb'
            if upload.is_file():
                self.report(f'Three.js upload ready • {upload} • Source up axis: Z')
            summary = self.build_path/'wrinkles-touchnet'/'analysis.json'
            if summary.is_file():
                counts = json.loads(summary.read_text())
                self.report(f"Wrinkle CNN processed {counts['processed']} of {counts['total']} captures"
                            " • see per-capture.csv for skipped references")
        else:
            self.report(bytes(self.reconstruction.readAllStandardError()).decode(errors='replace')[-1200:])
        output = bytes(self.reconstruction.readAllStandardOutput()).decode(errors='replace').strip()
        if output:
            self.log_activity(output[-2000:])
        if self.close_after_processing:
            QTimer.singleShot(0, self.close)
        elif self.update_pending:
            QTimer.singleShot(0, self.update_collection)

    def reconstruction_output(self):
        message = bytes(self.reconstruction.readAllStandardOutput()).decode(errors='replace').strip()
        if message:
            self.log_activity(message)

    def set_speed(self, value):
        self.speed_label.setText(f'Motion speed {value}× • Z jog {60*value} mm/min')
        if self.motion:
            self.motion.speed_multiplier = value
        self.log_activity(f'Motion speed {value}× from next move')

    def refresh_ports(self):
        previous = self.port.currentData()
        self.port.clear()
        self.port.addItem('Simulator', '')
        self.port.addItem('Manual grid / real sensors • no ArtFrame', 'manual')
        preferred = ''
        for p in comports():
            if (p.vid,p.pid) == (0x2C2F,0x0003):
                continue
            self.port.addItem(f'{p.device} — {p.description}',p.device)
            if (p.vid,p.pid) == (0x303A,0x1001):
                preferred = p.device
        index = self.port.findData(previous or preferred)
        self.port.setCurrentIndex(max(0,index))

    def clear_model(self):
        if self.busy or self.importer.state()!=QProcess.NotRunning:
            return
        self.plan = []
        self.next_model = self.pending_model = None
        self.grid.clearContents()
        self.registered.setChecked(False)
        self.registered.hide()
        self.report('Clearance-only route selected')

    def choose_model(self):
        if self.busy or self.importer.state()!=QProcess.NotRunning:
            return
        filename,_ = QFileDialog.getOpenFileName(self,'Select mesh, height image, or exported plan','','Models and plans (*.obj *.stl *.fbx *.ply *.glb *.gltf *.dae *.png *.tif *.tiff *.jpg *.jpeg *.bmp *.json)')
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower()=='.json':
            self.load_plan(path)
            return
        self.export_folder = Path.cwd()/'height_plans'/f'{path.stem}-{time.time_ns()}'
        self.report(f'Processing {path.name} and rendering height views…')
        self.importer.start(sys.executable,['-m','tactile_atlas.model_grid',str(path),str(self.export_folder)])

    def import_finished(self,code,status):
        if code==0:
            self.load_plan(self.export_folder/'plan.json')
        else:
            self.report('Model import failed • '+bytes(self.importer.readAllStandardError()).decode(errors='replace').strip().split('\n')[-1])

    def load_plan(self,path):
        try:
            data = json.loads(Path(path).read_text(encoding='utf-8'))
            entries = data['cells']
            if len(entries)!=len(CELLS):
                raise ValueError('Expected 176 cells')
            plan = []
            for expected,item in zip(CELLS,entries):
                z = float(item['z'])
                if (item['i'],item['j'])!=expected or (item['x'],item['y'])!=CELLS[expected] or not 0<=z<=60:
                    raise ValueError('Invalid grid coordinates or height')
                plan.append((expected,z))
            source = str(data['source'])
        except (OSError,KeyError,TypeError,ValueError) as error:
            self.report(f'Invalid plan • {error}')
            return
        self.plan = plan
        self.next_model = self.pending_model = None
        self.registered.setChecked(False)
        self.registered.show()
        for (i,j),height in plan:
            self.grid.setItem(GRID.columns-1-i,GRID.rows-1-j,QTableWidgetItem(f'{height:.1f}'))
        self.report(f'{source} • target Z in mm • 7 starts the first cell, + advances')

    def connect_port(self):
        if self.busy or self.saving_capture:
            return
        self.cancel_capture('Connection changed')
        if self.motion:
            self.next_model = None
            self.registered.setChecked(False)
            self.motion.machine.close()
            self.motion = None
            self.manual_route = None
            self.position_valid = False
            self.sensors.stop_devices()
            self.sensors.machine = self.sensors.latest = self.sensors.packet = None
            self.sensors.web.hide()
            self.sensors.tiles[0].show()
            for tile in self.sensors.tiles:
                tile.setText('Disconnected')
            self.sensors.info.setText('Sensors disconnected')
            self.sensors.morph_info.setText('Morph disconnected')
            self.connect_button.setText('Connect all devices')
            self.port.setEnabled(True)
            self.refresh_button.setEnabled(True)
            self.homed.setChecked(False)
            self.report('Disconnected')
            return
        device = self.port.currentData()
        machine = None
        try:
            machine = ManualGridMachine() if device == 'manual' else (SerialMachine(device) if device else SimMachine())
            if device and device != 'manual':
                state, position = machine.query_status()
                self.report(f'{device} • controller {state} • machine position {position}')
                print(f'ArtFrame {device}: {state} at {position}', flush=True)
            elif device != 'manual':
                self.report('Simulator connected')
            self.motion = GridMotion(machine,self.events.activity.emit)
            self.motion.speed_multiplier = self.speed.value()
            self.position_valid = True
            self.sensors.set_machine(machine)
            self.gallery.set_source(self.capture_source())
            self.homed.setVisible(device != 'manual')
            self.speed.setEnabled(device != 'manual')
            if device == 'manual':
                self.speed_label.setText('Manual placement • cell and Z controls change annotations only')
            else:
                self.set_speed(self.speed.value())
            self.setWindowTitle('ArtFrame • Manual grid / real sensors' if device == 'manual' else 'ArtFrame • Motion-only grid')
            if device == 'manual':
                self.report('Manual capture ready • real sensors, no ArtFrame connection • select a cell and press Enter')
            self.connect_button.setText('Disconnect')
            self.port.setEnabled(False)
            self.refresh_button.setEnabled(False)
        except Exception as error:
            if machine:
                machine.close()
            self.report(f'Connection failed • {error}')
            print(f'Connection failed: {error}', flush=True)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and QApplication.activeWindow() in (self,self.sensors,self.gallery,self.wrinkles):
            if event.key()==Qt.Key_Plus or event.text()=='+':
                if not event.isAutoRepeat():
                    self.action('+')
                return True
            if event.key() in (Qt.Key_Enter,Qt.Key_Return):
                if not event.isAutoRepeat():
                    self.capture_cell()
                return True
            if event.key() == Qt.Key_0 and self.busy:
                self.action('0')
                return True
        if event.type() == QEvent.KeyPress and QApplication.activeWindow() in (self,self.sensors,self.gallery,self.wrinkles):
            key = event.key()
            if Qt.Key_0 <= key <= Qt.Key_9 and not (event.modifiers() & (Qt.ControlModifier|Qt.AltModifier|Qt.MetaModifier)):
                digit = str(int(key)-int(Qt.Key_0))
                if digit in ('082469357' if self.isActiveWindow() or self.capture_source() == 'manual' else '39'):
                    if not event.isAutoRepeat():
                        self.action('run' if digit == '7' else digit)
                    return True
        return super().eventFilter(obj,event)

    def action(self, key):
        self.log_activity(f"Requested grid action {key}")
        if not self.motion:
            self.report('Connect first')
            return
        if self.capture_source() == 'manual':
            self.manual_action(key)
            return
        if key == '0':
            self.cancel_capture('Stop requested')
            self.next_model = self.pending_model = None
            self.motion.halt()
            self.report('Stopping…' if self.busy else 'Stopped • press 5 to snap to the nearest cell')
            return
        if self.busy:
            self.report('Jog or route in progress • wait for completion')
            return
        if self.importer.state()!=QProcess.NotRunning:
            self.report('Wait for the model export to finish')
            return
        model_step = None
        if self.next_model is not None and key in DIRECTIONS:
            self.report('Press + to advance the model route, or 0 to leave it')
            return
        if key=='+' and self.next_model is None:
            self.report('Press 7 to start a loaded model first')
            return
        if self.plan and key in ('run','+'):
            if key=='run' and self.next_model is not None:
                self.report('Press + to confirm this cell')
                return
            if not self.motion.machine.simulated and not self.registered.isChecked():
                self.report('Verify model registration on the fixed test object before running')
                return
            index = 0 if key=='run' else self.next_model
            if index==len(self.plan):
                key = 'finish_model'
            else:
                key = 'model'
                model_step = self.plan[index]
        if self.motion.faulted:
            self.report('Controller fault • check the machine and reconnect')
            return
        if self.motion.stopped.is_set() and key != '5':
            self.report('Stopped • press 5 to snap to the nearest cell')
            return
        if not self.motion.machine.simulated and not self.homed.isChecked():
            self.report('Confirm the homed position and clearance before motion')
            return
        self.motion.machine.ready = True
        self.pending_model = index if key=='model' else None
        if key=='finish_model':
            self.next_model = None
        self.motion.stopped.clear()
        self.cancel_capture('Motion requested')
        self.busy = True
        self.connect_button.setEnabled(False)
        self.homed.setEnabled(False)
        self.report('Running grid' if key == 'run' else 'Moving')
        def execute():
            try:
                try:
                    message = self.motion.run(key,self.events.visited.emit,model_step)
                    self.motion.guard()
                except Stopped:
                    message = self.motion.confirm_stop()
            except Exception as error:
                message = f"Controller fault: {error}"
                try:
                    self.motion.faulted = True
                    self.motion.machine.hold()
                except Exception as hold_error:
                    message += f' • hold failed: {hold_error}'
            self.events.finished.emit(message)
        threading.Thread(target=execute,daemon=True).start()

    def visited(self, cell, n, total):
        if self.pending_model is not None:
            self.next_model = self.pending_model+1
            self.pending_model = None
        self.grid.setCurrentCell(GRID.columns-1-cell[0],GRID.rows-1-cell[1])
        self.report(f'Visited {n} of {total}')

    def finished(self, message):
        self.pending_model = None
        self.busy = False
        self.settled_at = time.monotonic()
        self.homed.setEnabled(True)
        self.connect_button.setEnabled(True)
        self.report(message)
        if self.closing:
            self.close()

    def update_position(self):
        if self.motion and not self.motion.machine.simulated and not self.busy and time.monotonic()-self.last_poll > 1:
            self.last_poll = time.monotonic()
            try:
                previous = self.motion.machine.position
                _, position = self.motion.machine.query_status(timeout=.35)
                self.position_valid = True
                if position != previous:
                    self.settled_at = time.monotonic()
            except Exception as error:
                if self.position_valid:
                    self.log_activity(f"Controller status warning: {error}")
                self.position_valid = False
        p = self.motion.machine.position if self.motion else None
        if not self.position_valid:
            p = None
        head_index = None
        if p is not None and all(math.isfinite(v) for v in p[:2]):
            i, j = nearest(p)
            x, y = CELLS[i, j]
            if abs(p[0]-x) <= GRID.cell_width/2 and abs(p[1]-y) <= GRID.cell_height/2:
                head_index = GRID.columns-1-i, GRID.rows-1-j
        for table in (self.grid, *self.gallery.tables):
            table.set_head_cell(head_index)
        self.z_slider.setEnabled(p is not None)
        self.z_label.setText('Z —' if p is None else f'Z {p[2]:.2f}')
        self.z_slider.setToolTip('Nominal Z annotation; no machine connected' if self.capture_source() == 'manual' else 'Reported machine Z')
        if p is not None:
            self.z_slider.setValue(round(p[2]*100))
        self.coords.setText('Position unavailable' if p is None else
                            ('Nominal grid • ' if self.capture_source() == 'manual' else '')+
                            f'X {p[0]:.3f}    Y {p[1]:.3f}    Z {p[2]:.3f} mm')
        if self.pending_capture is not None:
            self.finish_capture(p)

    def capture_status(self, message):
        self.sensors.capture_info.setText(message)
        self.report(message)

    def cancel_capture(self, reason):
        if self.pending_capture is not None:
            self.pending_capture = None
            self.capture_status(f'Capture canceled • {reason}')

    def capture_cell(self):
        if self.saving_capture:
            self.capture_status('Finishing the previous native-resolution capture')
            return
        if self.pending_capture is not None:
            return
        try:
            if not self.motion or self.busy:
                raise ValueError('Connect and stop at the cell before capture')
            machine = self.motion.machine
            position = machine.position
            if not machine.simulated:
                state, position = machine.query_status(timeout=.6)
                if state != 'Idle':
                    raise ValueError(f'Controller is {state}. Capture requires a stationary cell.')
            GRID.check(position)
            cell = nearest(position)
            x, y = CELLS[cell]
            if abs(x-position[0]) > .05 or abs(y-position[1]) > .05:
                raise ValueError('Press 5 to center on a cell before capturing')
            frame = self.sensors.latest
            if frame is None or not frame.calibrated:
                raise ValueError('Calibrate untouched gel in Live sensors before capturing')
            self.pending_capture = (time.monotonic(), tuple(position), cell, self.sensors.revision)
            message = f'Capturing X {x:g}, Y {y:g} • waiting for next GelSight frame'
        except Exception as error:
            message = str(error)
        self.capture_status(message)

    def finish_capture(self, position):
        requested, expected, cell, revision = self.pending_capture
        if position is None or self.busy or math.dist(position, expected) > .05 or self.settled_at > requested:
            self.cancel_capture('Head position changed or unavailable')
            return
        if self.sensors.revision != revision or self.sensors.zero_time > requested:
            self.cancel_capture('Sensor settings or calibration changed')
            return
        if time.monotonic()-requested > 15:
            self.cancel_capture('No new calibrated frame within 15 seconds • refresh Live sensors')
            return
        frame = self.sensors.latest
        if frame is None or not frame.calibrated or frame.stamp < requested:
            return
        self.pending_capture = None
        try:
            machine = self.motion.machine
            if not machine.simulated:
                state, actual = machine.query_status(timeout=.6)
                if state != 'Idle' or math.dist(actual, expected) > .05:
                    raise ValueError('Capture canceled • machine moved')
            folder = self.gallery.directory/str(time.time_ns())
            self.saving_capture = True
            acquisition_mode = 'manual' if self.capture_source() == 'manual' else ('simulator' if machine.simulated else 'artframe')
            self.capture_status(f'Processing {frame.native_rgb.shape[1]}×{frame.native_rgb.shape[0]} cell capture')
            def write_frame():
                error = ''
                try:
                    save_native(folder,cell,expected,frame,ROOT/'vendor/gelsight/gelsight_p5/models/nnmini_mlp_weights.bin', acquisition_mode=acquisition_mode)
                except Exception as exc:
                    error = str(exc)
                self.events.capture_written.emit(folder,cell,expected,error)
            threading.Thread(target=write_frame).start()
        except Exception as error:
            self.saving_capture = False
            self.capture_status(str(error))

    def capture_written(self, folder, cell, position, error):
        self.saving_capture = False
        if error:
            self.capture_status(f'Capture failed • {error}')
        else:
            if folder.parent == self.gallery.directory:
                self.gallery.display(cell,folder)
                self.gallery.focus_capture(cell)
            self.capture_status(f'Saved X {position[0]:g}, Y {position[1]:g}, Z {position[2]:g} • {folder}')
            self.wrinkles.saved_folder = folder
            if self.auto_update.isChecked() and folder.parent == self.gallery.directory:
                self.update_collection()
        if self.close_after_save:
            self.close()

    def closeEvent(self,event):
        if self.busy:
            self.closing = True
            self.action('0')
            event.ignore()
        elif self.saving_capture:
            self.close_after_save = True
            self.capture_status('Finishing capture before closing')
            event.ignore()
        elif self.reconstruction.state() != QProcess.NotRunning:
            self.close_after_processing = True
            self.report('Finishing the background mesh update before closing')
            event.ignore()
        else:
            if self.motion:
                self.motion.machine.close()
            self.recorder.close()
            self.wrinkles.shutdown()
            self.sensors.shutdown()
            self.gallery.close()
            self.terminal.close()
            if self.log_file:
                self.log_file.close()
                self.log_file = None
            event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--detect', action='store_true', help='Connect to the detected ArtFrame and read its position')
    parser.add_argument('--manual', action='store_true', help='Real sensors and manual grid capture, without an ArtFrame')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--calibrate-clear',action='store_true',help='Calibrate once on startup with an explicitly cleared gel')
    args = parser.parse_args()
    app = QApplication([])
    window = Remote(args.detect, manual=args.manual)
    if args.calibrate_clear:
        def start_blank():
            if window.sensors.camera is None:
                window.sensors.refresh_devices()
            if window.sensors.camera is None:
                window.report('GelSight unavailable for calibration')
                return
            if window.sensors.latest is None:
                QTimer.singleShot(300,start_blank)
            else:
                window.sensors.calibrate()
        QTimer.singleShot(1200,start_blank)
    def qt_message(kind, context, message):
        window.events.activity.emit(f'Qt {kind.name}: {message}')
    previous_handler = qInstallMessageHandler(qt_message)
    if args.plan:
        window.load_plan(args.plan)
    area = app.primaryScreen().availableGeometry()
    half = area.width()//2
    height = area.height()//2
    window.setGeometry(area.x(),area.y()+30,half-12,area.height()-65)
    window.sensors.setGeometry(area.x()+half,area.y()+30,half-12,height-55)
    window.gallery.setGeometry(area.x()+half,area.y()+height+25,half-12,height-60)
    window.terminal.show()
    window.sensors.show()
    if args.manual:
        window.wrinkles.show()
    window.gallery.show()
    window.show()
    try:
        return app.exec()
    finally:
        qInstallMessageHandler(previous_handler)


if __name__ == '__main__':
    raise SystemExit(main())
