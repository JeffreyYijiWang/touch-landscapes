"""Native tactile library: calibrated still capture, nearest textures, t-SNE and SVG."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer, QSize, QUrl
from PySide6.QtGui import QPixmap, QIcon, QDesktopServices, QColor, QPen
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog, QLineEdit, QListWidget, QListWidgetItem, QSplitter, QTabWidget,
    QFormLayout, QDoubleSpinBox, QSpinBox, QGraphicsView, QGraphicsScene, QScrollArea)

from .touch_library import TouchLibrary, DEFAULT_LIBRARY, ContourSettings, export_contours


class MapView(QGraphicsView):
    on_pick = None
    def wheelEvent(self, event):
        self.scale(1.15 if event.angleDelta().y()>0 else 1/1.15, 1.15 if event.angleDelta().y()>0 else 1/1.15)

    def mouseDoubleClickEvent(self,event):
        item=self.itemAt(event.position().toPoint())
        if item and item.data(0) and self.on_pick:self.on_pick(item.data(0))
        else:super().mouseDoubleClickEvent(event)


class LibraryWindow(QWidget):
    def __init__(self, root=DEFAULT_LIBRARY, sensors=None):
        super().__init__()
        self.setWindowTitle('Touch library - GelSight, nearest textures and SVG contours')
        self.resize(1280, 850)
        self.library = TouchLibrary(root); self.sensors = sensors
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None; self.query = None; self.output = None; self.points = {}
        self.message = 'Ready. Everything stays in the local library.'
        layout = QVBoxLayout(self)
        bar = QHBoxLayout(); layout.addLayout(bar)
        self.buttons = []
        for name, callback in [('Import image + find similar', self.import_image),
                               ('Import folder', self.import_folder), ('Refresh library', self.refresh),
                               ('Capture live touch', self.capture)]:
            b = QPushButton(name); b.clicked.connect(callback); bar.addWidget(b); self.buttons.append(b)
        self.capture_button = self.buttons[-1]
        b = QPushButton('Open local storage'); b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.library.root.resolve())))); bar.addWidget(b)
        self.notice = QLabel('Nearest = texture similarity, not anatomical recognition. t-SNE is a visual map. SVG lines represent wrinkle strength, not depth or pressure.')
        self.notice.setWordWrap(True); layout.addWidget(self.notice)
        split = QSplitter(); layout.addWidget(split, 1)
        left = QWidget(); form = QVBoxLayout(left)
        form.addWidget(QLabel('Local images (double-click to compare)'))
        self.items = QListWidget(); self.items.setIconSize(QSize(92,70)); self.items.itemDoubleClicked.connect(lambda item: self.compare(item.data(Qt.UserRole)))
        form.addWidget(self.items, 1)
        self.label = QLineEdit(); self.label.setPlaceholderText('Optional label: knuckle, palm, fingertip...')
        form.addWidget(self.label)
        rename = QPushButton('Save label on current query'); rename.clicked.connect(self.rename); form.addWidget(rename)
        self.raw = QLabel('Select an image'); self.raw.setAlignment(Qt.AlignCenter); self.raw.setMinimumHeight(150); form.addWidget(self.raw)
        split.addWidget(left)
        self.tabs = QTabWidget(); split.addWidget(self.tabs)
        match_tab = QWidget(); match_layout = QVBoxLayout(match_tab)
        self.results = QListWidget(); self.results.setIconSize(QSize(220,165)); self.results.itemDoubleClicked.connect(lambda item: self.compare(item.data(Qt.UserRole)))
        match_layout.addWidget(QLabel('Closest saved textures - smaller cosine distance is closer. This is not a confidence percentage.'))
        match_layout.addWidget(self.results); self.tabs.addTab(match_tab,'Closest images')
        self.scene = QGraphicsScene(); self.map = MapView(self.scene); self.map.setDragMode(QGraphicsView.ScrollHandDrag)
        self.map.on_pick=self.compare
        self.map.setBackgroundBrush(QColor('#fafafa')); self.tabs.addTab(self.map,'t-SNE map')
        contour_tab = QWidget(); contour_layout = QVBoxLayout(contour_tab)
        settings_widget = QWidget(); settings_form = QFormLayout(settings_widget); self.controls = {}
        for key, title, low, high, value, step in [
            ('width_mm','Print width (mm)',5,1000,100,5), ('levels','Contour levels',1,30,6,1),
            ('low','Minimum strength (%)',1,98,25,1), ('high','Maximum strength (%)',2,99,85,1),
            ('smooth_px','Smoothing (analysis pixels)',0,20,1.2,.2),
            ('simplify_mm','Line simplification (mm)',0,5,.12,.02),
            ('minimum_length_mm','Minimum line length (mm)',0,100,1.5,.5)]:
            box = QSpinBox() if key=='levels' else QDoubleSpinBox()
            box.setRange(low, high); box.setValue(value); box.setSingleStep(step)
            settings_form.addRow(title,box); self.controls[key] = box
        contour_layout.addWidget(settings_widget)
        regenerate = QPushButton('Regenerate printable SVG'); regenerate.clicked.connect(self.regenerate); contour_layout.addWidget(regenerate); self.buttons.append(regenerate)
        self.svg = QSvgWidget(); self.svg.setStyleSheet('background:white'); self.svg.setMinimumSize(380,220); contour_layout.addWidget(self.svg,1)
        self.svg_info = QLabel('SVG export starts automatically after importing or selecting a query.'); self.svg_info.setWordWrap(True); contour_layout.addWidget(self.svg_info)
        open_svg = QPushButton('Open SVG output folder'); open_svg.clicked.connect(self.show_output); contour_layout.addWidget(open_svg)
        self.tabs.addTab(contour_tab,'Printable SVG')
        split.setSizes([330,950])
        self.status = QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.timer = QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(150)
        self.load_items(); self.refresh()

    def settings(self):
        values = {k:v.value() for k,v in self.controls.items()}
        values['low']/=100; values['high']/=100
        s = ContourSettings(**values); s.validate(); return s

    def load_items(self):
        self.items.clear(); self.rows = self.library.rows()
        for row in self.rows:
            item = QListWidgetItem(QIcon(str(self.library.folder(row['id'])/'thumbnail.png')), row['label'])
            item.setData(Qt.UserRole,row['id']); item.setToolTip(f"{row['width']} x {row['height']} pixels\n{row['source']}")
            self.items.addItem(item)

    def submit(self, fn, *args):
        if self.future: return
        self.message = 'Working locally...'; self.future = self.pool.submit(fn,*args)
        for b in self.buttons: b.setEnabled(False)

    def make_result(self, item_id, settings, embed=True):
        self.message = 'Finding closest textures and generating SVG contours...'
        matches = self.library.nearest(item_id)
        out = self.library.root/'exports'/f'{datetime.now():%Y%m%d-%H%M%S-%f}-{item_id[:8]}'/'wrinkle-contours.svg'
        info = export_contours(np.load(self.library.folder(item_id)/'strength.npy',allow_pickle=False),out,settings,{'library_id':item_id})
        points = self.library.embedding() if embed else None
        return dict(query=item_id,matches=matches,svg=str(out),info=info,points=points)

    def import_image(self):
        if self.future:return
        path,_ = QFileDialog.getOpenFileName(self,'Import touch image','','Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)')
        if not path:return
        try: settings=self.settings()
        except ValueError as e:self.message=str(e);return
        label=self.label.text().strip()
        def work():
            item_id=self.library.add(path,label)
            return self.make_result(item_id,settings)
        self.submit(work)

    def import_folder(self):
        if self.future:return
        path=QFileDialog.getExistingDirectory(self,'Import images directly inside this folder')
        if not path:return
        files=sorted(p for p in Path(path).iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff'))
        def work():
            failures=[]
            for i,p in enumerate(files):
                self.message=f'Importing {i+1}/{len(files)}: {p.name}'
                try:self.library.add(p)
                except Exception as error:failures.append(f'{p.name}: {error}')
            return dict(points=self.library.embedding(),message=f'Imported folder: {len(files)-len(failures)} readable images; {len(failures)} failed.', failures=failures)
        self.submit(work)

    def refresh(self):
        self.submit(lambda:dict(points=self.library.embedding(),message='Local library refreshed.'))

    def compare(self,item_id):
        if self.future:return
        try:settings=self.settings()
        except ValueError as e:self.message=str(e);return
        self.submit(self.make_result,item_id,settings,False)

    def capture(self):
        if self.future or self.sensors is None:return
        frame=self.sensors.latest
        if frame is None or time.monotonic()-frame.stamp>2 or not frame.calibrated or frame.native_blank is None:
            self.message='A fresh live frame and untouched-gel calibration are required before capturing.';return
        if frame.native_rgb is None:self.message='Native camera image unavailable.';return
        try:settings=self.settings()
        except ValueError as e:self.message=str(e);return
        rgb,blank=frame.native_rgb.copy(),frame.native_blank.copy()
        metadata=dict(calibration=frame.signature,blank_reference_id=frame.blank_reference_id,
                      frame_sequence=frame.sequence,acquisition='manual touch; no machine movement')
        label=self.label.text().strip() or f'Touch {datetime.now():%Y-%m-%d %H:%M:%S}'
        def work():
            item_id=self.library.add_rgb(rgb,'live GelSight',label,blank,metadata)
            return self.make_result(item_id,settings)
        self.submit(work)

    def regenerate(self):
        if self.query:self.compare(self.query)

    def rename(self):
        if self.query and not self.future and self.label.text().strip():
            self.library.rename(self.query,self.label.text().strip());self.load_items()

    def draw_map(self,points):
        self.points=points
        self.scene.clear()
        if not points:return
        xy=np.array(list(points.values())); low=xy.min(0); span=np.maximum(xy.max(0)-low,1e-8)
        positions={k:(np.array(v)-low)/span*1000 for k,v in points.items()}
        labels={r['id']:r['label'] for r in self.rows}
        for item_id,position in positions.items():
            thumb=QPixmap(str(self.library.folder(item_id)/'thumbnail.png')).scaled(65,48,Qt.KeepAspectRatio,Qt.SmoothTransformation)
            item=self.scene.addPixmap(thumb);item.setPos(*position);item.setToolTip(labels.get(item_id,item_id))
            item.setData(0,item_id)
            if item_id==self.query:
                border=self.scene.addRect(position[0]-2,position[1]-2,69,52,QPen(QColor('red'),3));border.setZValue(2)
        caption=self.scene.addText(f't-SNE: {len(points)} images (maximum 1000). Axes have no physical units.');caption.setPos(0,-50)
        self.map.fitInView(self.scene.itemsBoundingRect(),Qt.KeepAspectRatio)

    def tick(self):
        if self.future and self.future.done():
            try:
                result=self.future.result();self.load_items()
                if 'query' in result:
                    self.query=result['query'];self.output=Path(result['svg'])
                    row=next(r for r in self.rows if r['id']==self.query);self.label.setText(row['label'])
                    self.raw.setPixmap(QPixmap(str(self.library.folder(self.query)/'thumbnail.png')).scaled(300,200,Qt.KeepAspectRatio,Qt.SmoothTransformation))
                    self.results.clear()
                    for match in result['matches']:
                        item=QListWidgetItem(QIcon(str(self.library.folder(match['id'])/'thumbnail.png')),f"{match['label']}\nTexture distance {match['distance']:.4f}")
                        item.setData(Qt.UserRole,match['id']);self.results.addItem(item)
                    self.svg.load(str(self.output));info=result['info']
                    self.svg_info.setText(f"{info['paths']} paths | {info['width_mm']:.1f} x {info['height_mm']:.1f} mm | {info['total_line_length_mm']:.0f} mm total line length\n{self.output}")
                    self.message=f"Saved query and SVG. Found {len(result['matches'])} closest textures. No automatic anatomical label is assigned."
                else:self.message=result.get('message','Map updated.')
                if result.get('points') is not None:self.draw_map(result['points'])
                elif self.points:self.draw_map(self.points)
                if result.get('failures'):
                    (self.library.root/'last-import-errors.txt').write_text('\n'.join(result['failures']),encoding='utf8')
            except Exception as error:self.message=f'Error: {error}'
            self.future=None
            for b in self.buttons:b.setEnabled(True)
        self.capture_button.setEnabled(self.future is None and self.sensors is not None)
        self.status.setText(self.message)

    def show_output(self):
        if self.output:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output.parent.resolve())))

    def closeEvent(self,event):
        if self.future:
            self.message='Wait for the current save/export to finish before closing.';event.ignore();return
        self.pool.shutdown(wait=False);event.accept()


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,default=DEFAULT_LIBRARY)
    p.add_argument('--live',action='store_true')
    p.add_argument('--calibrate-clear-gel',action='store_true',help='Explicitly requested untouched calibration on startup')
    args=p.parse_args()
    app=QApplication(sys.argv)
    sensors=None
    if args.live:
        from .grid_views import SensorWindow
        sensors=SensorWindow();sensors.set_machine(None);sensors.show()
        app.aboutToQuit.connect(sensors.shutdown)
    window=LibraryWindow(args.library,sensors);window.show()
    if sensors:
        state={'calibration_requested':args.calibrate_clear_gel,'calibration_started':False}
        def diagnostics():
            f=sensors.latest
            packet=json.loads(sensors.packet[0]) if sensors.packet else None
            info=dict(pid=os.getpid(), camera_alive=bool(sensors.camera and sensors.camera.is_alive()),
                      sequence=f.sequence if f else None, age_s=time.monotonic()-f.stamp if f else None,
                      packet_sequence=packet.get('sequence') if packet else None,
                      packet_age_s=time.monotonic()-packet['stamp'] if packet else None,
                      ready=sensors.ready,inflight=sensors.inflight,status=sensors.info.text(),
                      calibrated=bool(f and f.calibrated),blank_saved=str(sensors.last_saved_blank or ''))
            status_path=window.library.root/f'.live-status-{os.getpid()}.tmp'
            status_path.write_text(json.dumps(info),encoding='utf8')
            try:status_path.replace(window.library.root/'live-status.json')
            except PermissionError:pass  # A brief external reader must not interrupt acquisition.
            if state['calibration_requested'] and not state['calibration_started'] and f and time.monotonic()-f.stamp<2:
                sensors.calibrate();state['calibration_started']=True
        diagnostic_timer=QTimer(window);diagnostic_timer.timeout.connect(diagnostics);diagnostic_timer.start(1000)
    app.exec()


if __name__=='__main__':main()
