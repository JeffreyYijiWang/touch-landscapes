"""Windows desktop editor for aligning any number of captured GelSight cells."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsItem,
    QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSlider, QSplitter, QToolBar, QVBoxLayout, QWidget,
)

from .alignment_data import Archive, COLORS, Layer, OVERLAYS, PHOTOS, load_layout, save_layout
from .wrinkle_edges import STANDARD, Thresholds


PPM = 40  # One scene unit is 1/40 mm along either canvas axis.
FLAGS = QGraphicsItem.GraphicsItemFlag


def button(text, slot):
    b = QPushButton(text)
    b.clicked.connect(slot)
    return b


def row(*widgets):
    box = QHBoxLayout()
    for widget in widgets:
        box.addWidget(widget)
    return box


class TileItem(QGraphicsPixmapItem):
    def __init__(self, editor, capture, pix):
        super().__init__(pix)
        self.editor,self.capture = editor,capture
        self.setOffset(-pix.width()/2,-pix.height()/2)
        self.setFlags(FLAGS.ItemIsMovable|FLAGS.ItemSendsGeometryChanges)
        self.setTransformationMode(Qt.SmoothTransformation)
        self.setShapeMode(QGraphicsPixmapItem.BoundingRectShape)

    def mousePressEvent(self,event):
        self.editor.select(self.capture)
        super().mousePressEvent(event)

    def itemChange(self,change,value):
        if change==QGraphicsItem.ItemPositionHasChanged:
            self.editor.dragged(self.capture,value)
        return super().itemChange(change,value)


class Canvas(QGraphicsView):
    def __init__(self,editor):
        super().__init__(QGraphicsScene(editor))
        self.editor = editor
        self.setBackgroundBrush(QColor('#202428'))
        self.setRenderHints(QPainter.Antialiasing|QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.pan = self.turn = self.drag = None

    def wheelEvent(self,event):
        factor = 1.2 if event.angleDelta().y()>0 else 1/1.2
        if .015 < self.transform().m11()*factor < 18:
            self.scale(factor,factor)
        event.accept()

    def bearing(self,event):
        delta = self.mapToScene(event.position().toPoint())-self.turn[0]
        return math.degrees(math.atan2(delta.y(),delta.x()))

    def mousePressEvent(self,event):
        if event.button()==Qt.MiddleButton:
            self.pan = event.position()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button()==Qt.LeftButton and event.modifiers() & Qt.ShiftModifier and self.editor.current:
            s = self.editor.current
            self.turn = (self.editor.items[s.capture].pos(),s.angle,0.)
            self.turn = (*self.turn[:2],self.bearing(event))
        elif event.button()==Qt.LeftButton and self.editor.current:
            item = self.editor.items[self.editor.current.capture]
            point = self.mapToScene(event.position().toPoint())
            if item.isVisible() and item.contains(item.mapFromScene(point)) and self.itemAt(event.position().toPoint()) is not item:
                self.drag = item,point,item.pos()
            else:
                super().mousePressEvent(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self,event):
        if self.pan is not None:
            delta = event.position()-self.pan
            self.pan = event.position()
            for bar,d in ((self.horizontalScrollBar(),delta.x()),(self.verticalScrollBar(),delta.y())):
                bar.setValue(bar.value()-round(d))
        elif self.turn is not None:
            self.editor.angle.setValue((self.turn[1]+self.bearing(event)-self.turn[2]+180)%360-180)
        elif self.drag is not None:
            item,start,origin = self.drag
            item.setPos(origin+self.mapToScene(event.position().toPoint())-start)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event):
        if self.pan is not None or self.turn is not None or self.drag is not None:
            self.pan = self.turn = self.drag = None
            self.unsetCursor()
        else:
            super().mouseReleaseEvent(event)


class Dial(QWidget):
    def __init__(self, low, high, fmt, callback):
        super().__init__()
        self.slide = QSlider(Qt.Horizontal)
        self.slide.setRange(low,high)
        self.text = QLabel()
        self.text.setMinimumWidth(56)
        layout = row(self.slide,self.text)
        layout.setContentsMargins(0,0,0,0)
        self.setLayout(layout)
        self.fmt = fmt
        self.slide.valueChanged.connect(lambda v:self.text.setText(fmt(v)))
        self.slide.valueChanged.connect(callback)

    def set(self,v):
        self.slide.setValue(v)
        self.text.setText(self.fmt(self.slide.value()))


class Editor(QMainWindow):
    def __init__(self,archive,states=None,session=None):
        super().__init__()
        self.resize(1290,840)
        self.setWindowTitle('Wrinkle Alignment')
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='wrinkle-preview')
        self.future = None
        self.export_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='edge-touchnet')
        self.trace_job = None
        self.edge_dialog = None
        self.syncing = False
        self.dirty = False
        self.items,self.states,self.results,self.failed = {},{},{},{}
        self.archive = None
        self.session = None
        self.canvas = Canvas(self)
        tools = QToolBar('Alignment')
        tools.setMovable(False)
        self.addToolBar(tools)
        for title,slot in [('Open scan',self.open_scan),('Open layout',self.open_layout),
                           ('Save layout',self.save),('Export composite PNG',self.export),
                           ('Fit layers',self.fit),('Zoom to cell',self.zoom_cell)]:
            tools.addAction(title,slot)
        self.trace_action = tools.addAction('Trace with TouchNet',self.trace_edges)
        self.tile_action = tools.addAction('Export native tiles',self.export_tiles)
        panel = QWidget()
        side = QVBoxLayout(panel)
        self.project = QLabel()
        self.project.setWordWrap(True)
        side.addWidget(self.project)
        self.list = QListWidget()
        self.list.setMinimumHeight(108)
        self.list.setMaximumHeight(174)
        self.list.currentRowChanged.connect(self.sync)
        self.list.itemChanged.connect(self.visibility)
        side.addWidget(self.list)
        self.picker = QComboBox()
        side.addLayout(row(self.picker,button('Add cell',self.add_cell),button('Add all cells',self.add_all)))
        side.addLayout(row(button('Remove',self.remove),button('Bring front',lambda:self.reorder(self.list.currentRow())),
                           button('Raise',lambda:self.reorder(1)),
                           button('Lower',lambda:self.reorder(-1))))
        side.addLayout(row(button('Stack all here',self.stack_all),button('Restore grid',self.restore_grid)))
        side.addLayout(row(button('Solo selected',lambda:self.show_layers(True)),
                           button('Show all',lambda:self.show_layers(False)),button('Equal blend',self.equal_blend)))
        self.layer_box = QGroupBox('Selected layer')
        form = QFormLayout(self.layer_box)
        self.photo = QComboBox()
        self.photo.addItems(PHOTOS)
        self.overlay = QComboBox()
        self.overlay.addItems(OVERLAYS)
        self.photo.currentTextChanged.connect(self.appearance)
        self.overlay.currentTextChanged.connect(self.appearance)
        self.opacity = Dial(0,100,lambda v:f'{v}%',self.appearance)
        form.addRow('Photo',self.photo)
        form.addRow('Overlay',self.overlay)
        form.addRow('Opacity',self.opacity)
        def number(lo,hi,step,suffix):
            w = QDoubleSpinBox()
            w.setRange(lo,hi)
            w.setDecimals(2)
            w.setSingleStep(step)
            w.setSuffix(suffix)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self.transform_layer)
            return w
        self.dx = number(-10000,10000,.05,' mm')
        self.dy = number(-10000,10000,.05,' mm')
        self.angle = number(-180,180,.25,'°')
        form.addRow('Shift right',self.dx)
        form.addRow('Shift down',self.dy)
        form.addRow('Rotate',self.angle)
        side.addWidget(self.layer_box)
        self.detector_box = QGroupBox('Wrinkle thresholds')
        wf = QFormLayout(self.detector_box)
        self.edge = Dial(15,200,lambda v:f'{v}%',self.tune)
        self.prominence = Dial(10,200,lambda v:f'{v}%',self.tune)
        self.extent = Dial(5,120,lambda v:f'{v/100:.2f} mm',self.tune)
        wf.addRow('Edge strength',self.edge)
        wf.addRow('Valley prominence',self.prominence)
        wf.addRow('Minimum extent',self.extent)
        wf.addRow(button('Fine TouchNet edge controls…',self.open_edges))
        wf.addRow(row(button('Original',lambda:self.preset(STANDARD)),button('Sensitive',lambda:self.preset(Thresholds())),
                      button('Apply to all',self.apply_thresholds)))
        hint = QLabel('Lower thresholds admit fainter or shorter lines.')
        wf.addRow(hint)
        side.addWidget(self.detector_box)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        side.addWidget(self.detail)
        side.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(345)
        split = QSplitter()
        split.addWidget(self.canvas)
        split.addWidget(scroll)
        split.setSizes([900,375])
        self.setCentralWidget(split)
        self.statusBar().showMessage('Drag to translate · Shift-drag to rotate · Wheel to zoom · Middle-drag to pan')
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.work)
        self.timer.start(85)
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(160)
        self.set_project(archive,states,session)

    @property
    def current(self):
        it = self.list.currentItem()
        return self.states.get(it.data(Qt.UserRole)) if it else None

    def label(self,key):
        x,y = self.archive.tiles[key]['cell']
        return f'X {x:02d}   Y {y:02d}'

    def set_project(self,archive,states=None,session=None):
        self.syncing = True
        self.list.clear()
        self.canvas.scene().clear()
        self.states,self.items,self.results,self.failed = {},{},{},{}
        self.archive,self.session = archive,session
        self.picker.clear()
        for k in sorted(archive.tiles,key=lambda k:archive.tiles[k]['cell']):
            self.picker.addItem(self.label(k),k)
        self.previews = next((p for p in sorted(archive.root.glob('wrinkle-matrix*/tiles'),reverse=True) if p.is_dir()),None)
        self.syncing = False
        if states is None:
            self.add_all()
            self.select(archive.starting_pair()[0])
        else:
            for s in states:
                self.add(s)
            if states:
                self.select(states[-1].capture)
        self.project.setText(f'{archive.root.name}   ·   {len(archive.tiles)} captured cells')
        self.sync()
        self.dirty = False
        QTimer.singleShot(0,self.fit)

    def add(self,s):
        key = s.capture
        if key in self.states:
            return
        w,h = (round(k*PPM) for k in self.archive.mm)
        pix = QPixmap()
        if self.previews:
            x,y = self.archive.tiles[key]['cell']
            pix = QPixmap(str(self.previews/f'x{x:02d}_y{y:02d}-rgb.png'))
        if pix.isNull():
            pix = QPixmap(w,h)
            pix.fill(QColor('#323a3c'))
        else:
            pix = pix.scaled(w,h,Qt.IgnoreAspectRatio,Qt.SmoothTransformation)
        item = TileItem(self,key,pix)
        self.states[key],self.items[key] = s,item
        self.canvas.scene().addItem(item)
        pos = self.archive.nominal_center(key)+[s.dx,s.dy]
        item.setPos(QPointF(*pos)*PPM)
        item.setRotation(s.angle)
        item.setOpacity(s.opacity/100)
        item.setVisible(s.visible)
        entry = QListWidgetItem(self.label(key))
        entry.setData(Qt.UserRole,key)
        chip = QPixmap(12,12)
        chip.fill(QColor(s.color))
        entry.setIcon(QIcon(chip))
        entry.setFlags(entry.flags()|Qt.ItemIsUserCheckable)
        entry.setCheckState(Qt.Checked if s.visible else Qt.Unchecked)
        self.list.insertItem(0,entry)
        self.order()
        self.dirty = True

    def new_layer(self,key):
        n = len(self.states)
        return Layer(key,color=COLORS[n%len(COLORS)],opacity=70 if n else 100)

    def add_cell(self):
        key = self.picker.currentData()
        self.add(self.new_layer(key))
        self.select(key)

    def add_all(self):
        for i in range(self.picker.count()):
            key = self.picker.itemData(i)
            self.add(self.new_layer(key))
        if self.current is None and self.list.count():
            self.list.setCurrentRow(0)
        self.fit()

    def select(self,key):
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole)==key:
                self.list.setCurrentRow(i)
                break

    def sync(self,*_):
        if self.syncing:
            return
        s = self.current
        self.layer_box.setEnabled(bool(s))
        self.detector_box.setEnabled(bool(s))
        self.syncing = True
        if s:
            self.photo.setCurrentText(s.photo)
            self.overlay.setCurrentText(s.overlay)
            self.opacity.set(s.opacity)
            self.dx.setValue(s.dx)
            self.dy.setValue(s.dy)
            self.angle.setValue(s.angle)
            self.edge.set(s.thresholds.edge_percent)
            self.edge.setEnabled(s.thresholds.feed_levels is None)
            self.prominence.set(s.thresholds.prominence_percent)
            self.extent.set(round(100*s.thresholds.min_extent_mm))
        self.syncing = False
        self.info()

    def order(self):
        for i in range(self.list.count()):
            self.items[self.list.item(i).data(Qt.UserRole)].setZValue(-i)

    def reorder(self,direction):
        idx = self.list.currentRow()
        dest = idx-direction
        if idx<0 or not 0<=dest<self.list.count():
            return
        entry = self.list.takeItem(idx)
        self.list.insertItem(dest,entry)
        self.list.setCurrentRow(dest)
        self.order()
        self.dirty = True

    def remove(self):
        s = self.current
        if s:
            self.canvas.scene().removeItem(self.items.pop(s.capture))
            self.states.pop(s.capture)
            self.results.pop(s.capture,None)
            self.failed.pop(s.capture,None)
            self.list.takeItem(self.list.currentRow())
            self.order()
            self.sync()
            self.dirty = True

    def visibility(self,entry):
        s = self.states.get(entry.data(Qt.UserRole))
        if s:
            s.visible = entry.checkState()==Qt.Checked
            self.items[s.capture].setVisible(s.visible)
            self.dirty = True

    def show_layers(self,solo):
        for i in range(self.list.count()):
            self.list.item(i).setCheckState(Qt.Checked if not solo or i==self.list.currentRow() else Qt.Unchecked)

    def equal_blend(self):
        visible = [self.states[self.list.item(i).data(Qt.UserRole)] for i in reversed(range(self.list.count()))
                   if self.list.item(i).checkState()==Qt.Checked]
        for i,s in enumerate(visible,1):
            s.opacity = max(1,round(100/i))
            self.items[s.capture].setOpacity(s.opacity/100)
        self.sync()
        self.dirty = True

    def appearance(self,*_):
        s = self.current
        if s and not self.syncing:
            changed = (s.photo,s.overlay)!=(self.photo.currentText(),self.overlay.currentText())
            s.photo,s.overlay,s.opacity = self.photo.currentText(),self.overlay.currentText(),self.opacity.slide.value()
            self.items[s.capture].setOpacity(s.opacity/100)
            if changed:
                self.paint_tile(s.capture)
            self.dirty = True
            self.info()

    def transform_layer(self,*_):
        s = self.current
        if s and not self.syncing:
            s.dx,s.dy,s.angle = self.dx.value(),self.dy.value(),self.angle.value()
            item = self.items[s.capture]
            item.setPos(QPointF(*(self.archive.nominal_center(s.capture)+[s.dx,s.dy]))*PPM)
            item.setRotation(s.angle)
            self.dirty = True

    def dragged(self,key,pos):
        if key not in self.states:
            return
        s = self.states[key]
        s.dx,s.dy = (np.array([pos.x(),pos.y()])/PPM-self.archive.nominal_center(key)).tolist()
        if self.current is s:
            self.sync()
        self.dirty = True

    def stack_all(self):
        key = self.current.capture if self.current else self.archive.starting_pair()[0]
        self.add_all()
        center = self.items[key].pos()
        for item in self.items.values():
            item.setPos(center)
        self.select(key)
        self.show_layers(False)
        self.fit()
        self.dirty = True

    def restore_grid(self):
        for key,item in self.items.items():
            self.states[key].angle = 0.
            item.setPos(QPointF(*self.archive.nominal_center(key))*PPM)
            item.setRotation(0)
        self.sync()
        self.fit()
        self.dirty = True

    def fit(self):
        rect = QRectF()
        for item in self.items.values():
            if item.isVisible():
                rect = rect.united(item.sceneBoundingRect())
        if not rect.isEmpty():
            self.canvas.fitInView(rect.adjusted(-22,-22,22,22),Qt.KeepAspectRatio)

    def zoom_cell(self):
        if self.current:
            rect = self.items[self.current.capture].sceneBoundingRect()
            self.canvas.fitInView(rect.adjusted(-12,-12,12,12),Qt.KeepAspectRatio)

    def tune(self,*_):
        if self.current and not self.syncing:
            self.preset(Thresholds(self.edge.slide.value(),self.prominence.slide.value(),self.extent.slide.value()/100,
                                   self.current.thresholds.feed_levels))

    def preset(self,settings):
        if self.current:
            self.current.thresholds = settings
            self.debounce.start()
            self.sync()
            self.dirty = True

    def apply_thresholds(self):
        if self.current:
            for s in self.states.values():
                s.thresholds = self.current.thresholds
            self.dirty = True
            self.info()

    def ready(self,key):
        return key in self.results and self.results[key][0]==self.states[key].thresholds

    def work(self):
        if self.trace_job and self.trace_job.done():
            self.trace_action.setEnabled(True)
            self.tile_action.setEnabled(True)
            future,self.trace_job = self.trace_job,None
            try:
                future.result()
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.trace_output)))
                self.statusBar().showMessage(f'Images saved in {self.trace_path}',15000)
            except Exception as e:
                QMessageBox.warning(self,'Image processing failed',str(e))
        if self.future:
            if not self.future.done():
                return
            archive,key,settings = self.job
            if archive is self.archive and key in self.states and settings==self.states[key].thresholds:
                try:
                    self.results[key] = (settings,*self.future.result())
                    self.paint_tile(key)
                except Exception as e:
                    self.failed[key] = (settings,str(e))
            self.future = None
            self.info()
        if self.debounce.isActive():
            return
        keys = list(self.states)
        if self.current:
            keys.insert(0,self.current.capture)
        for key in keys:
            settings = self.states[key].thresholds
            if not self.ready(key) and self.failed.get(key,(None,))[0]!=settings:
                self.job = self.archive,key,settings
                self.future = self.pool.submit(self.archive.detect,key,settings)
                break

    def paint_tile(self,key):
        if key not in self.results:
            return
        _,photos,masks = self.results[key]
        s = self.states[key]
        pixels = photos[s.photo].copy()
        mask = masks[s.overlay]
        if mask is not None:
            pixels[mask] = QColor(s.color).getRgb()[:3]
        h,w = pixels.shape[:2]
        img = QImage(pixels.data,w,h,pixels.strides[0],QImage.Format_RGB888)
        size = self.items[key].pixmap().size()
        self.items[key].setPixmap(QPixmap.fromImage(img).scaled(size,Qt.IgnoreAspectRatio,Qt.SmoothTransformation))

    def info(self):
        s = self.current
        count = sum(self.ready(key) for key in self.states)
        base = f'{count} / {len(self.states)} previews ready'
        if s and self.ready(s.capture):
            mask = self.results[s.capture][2][s.overlay]
            if mask is not None:
                base += f'   ·   {mask.sum():,} marked pixels in {self.label(s.capture)}'
        elif s and self.failed.get(s.capture,(None,))[0]==s.thresholds:
            base += '   ·   '+self.failed[s.capture][1]
        self.detail.setText(base)

    def ordered_layers(self):
        return [self.states[self.list.item(i).data(Qt.UserRole)] for i in reversed(range(self.list.count()))]

    def open_edges(self):
        from .edge_controls import EdgeControls
        if self.edge_dialog is None:
            self.edge_dialog = EdgeControls(self)
        self.edge_dialog.show()
        self.edge_dialog.refresh()
        self.edge_dialog.raise_()

    def trace_edges(self):
        from .edge_touchnet import DEFAULT_MODEL,publish
        if self.trace_job:
            return
        model = DEFAULT_MODEL
        if not model.is_file():
            name,_ = QFileDialog.getOpenFileName(self,'Select GS Mini TouchNet','','ONNX (*.onnx)')
            if not name:
                return
            model = Path(name)
        self.trace_path = self.archive.root/('edge-touchnet-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        self.trace_output = self.trace_path/'wrinkle-traces.png'
        # Snapshot editable state at the instant Run was pressed.
        self.trace_job = self.export_pool.submit(publish,Archive(self.archive.root),[replace(s) for s in self.ordered_layers()],model,self.trace_path)
        self.trace_action.setEnabled(False)
        self.tile_action.setEnabled(False)
        self.statusBar().showMessage('Running TouchNet on native 320 × 240 tiles…')

    def export_tiles(self):
        from .native_tiles import export_layout_tiles
        if self.trace_job:
            return
        self.trace_path = self.archive.root/('native-tiles-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        self.trace_output = self.trace_path
        self.trace_job = self.export_pool.submit(export_layout_tiles,Archive(self.archive.root),
                                                [replace(s) for s in self.ordered_layers()],self.trace_path)
        self.trace_action.setEnabled(False)
        self.tile_action.setEnabled(False)
        self.statusBar().showMessage('Exporting native RGB and aligned Canny tiles…')

    def save(self):
        file,_ = QFileDialog.getSaveFileName(self,'Save editable layout',str(self.session or self.archive.root/'alignment.json'),'Layout (*.json)')
        if not file:
            return False
        try:
            layers = self.ordered_layers()
            save_layout(Path(file),self.archive,layers)
        except (ValueError,OSError) as e:
            QMessageBox.warning(self,'Layout save failed',str(e))
            return False
        self.session = Path(file)
        self.dirty = False
        self.statusBar().showMessage(f'Saved {file}',6000)
        return True

    def can_leave(self):
        if not self.dirty:
            return True
        answer = QMessageBox.question(self,'Edited alignment','Save changes to this layout?',
                                      QMessageBox.Save|QMessageBox.Discard|QMessageBox.Cancel,QMessageBox.Save)
        return answer==QMessageBox.Discard or (answer==QMessageBox.Save and self.save())

    def open_scan(self):
        file,_ = QFileDialog.getOpenFileName(self,'Select reconstruction.json',str(self.archive.root.parent),'Reconstruction (reconstruction.json)')
        if file and self.can_leave():
            try:
                self.set_project(Archive(Path(file).parent))
            except (OSError,ValueError,KeyError,TypeError) as e:
                QMessageBox.warning(self,'Cannot open reconstruction',str(e))

    def open_layout(self):
        file,_ = QFileDialog.getOpenFileName(self,'Open editable layout',str(self.archive.root),'Layout (*.json)')
        if file and self.can_leave():
            try:
                archive,states = load_layout(Path(file))
                self.set_project(archive,states,Path(file))
            except (OSError,ValueError,KeyError,TypeError) as e:
                QMessageBox.warning(self,'Cannot open layout',str(e))

    def export_image(self):
        rect = QRectF()
        for key,item in self.items.items():
            if item.isVisible() and item.opacity()>0:
                if not self.ready(key):
                    raise ValueError('Waiting for the visible layers to finish updating. '+self.detail.text())
                rect = rect.united(item.sceneBoundingRect())
        if rect.isEmpty():
            raise ValueError('Show a layer with opacity above zero to export.')
        # Preserve the full footprint. Bound raster memory for widely separated layers.
        w,h = rect.width(),rect.height()
        scale = min(1.,8192/max(w,h),(32_000_000/(w*h))**.5)
        image = QImage(max(1,math.ceil(w*scale)),max(1,math.ceil(h*scale)),QImage.Format_ARGB32_Premultiplied)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        self.canvas.scene().render(painter,QRectF(0,0,w*scale,h*scale),rect)
        painter.end()
        return image

    def export(self):
        try:
            image = self.export_image()
        except ValueError as e:
            self.statusBar().showMessage(str(e),7000)
            return
        name,_ = QFileDialog.getSaveFileName(self,'Export aligned layers',str(self.archive.root/'aligned-cells.png'),'PNG (*.png)')
        if name:
            if image.save(name,'PNG'):
                self.statusBar().showMessage(f'Exported {name}',6000)
            else:
                QMessageBox.warning(self,'Export failed',name)

    def closeEvent(self,event):
        if self.can_leave():
            self.timer.stop()
            if self.edge_dialog is not None:
                self.edge_dialog.timer.stop()
                self.edge_dialog.pool.shutdown(wait=False,cancel_futures=True)
            self.pool.shutdown(wait=False,cancel_futures=True)
            self.export_pool.shutdown(wait=False)
            event.accept()
        else:
            event.ignore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path,nargs='?',help='reconstruction folder or saved layout')
    parser.add_argument('--edge-controls',action='store_true',help='Open the fine TouchNet input controls at launch')
    args = parser.parse_args()
    app = QApplication.instance() or QApplication(sys.argv)
    path = args.path
    if path is None:
        captures = Path(__file__).resolve().parents[1]/'captures'
        scans = list(captures.glob('projects/*/reconstructions/*/reconstruction.json'))+list(captures.glob('reconstructions/*/reconstruction.json'))
        if scans:
            path = max(scans,key=lambda p:p.stat().st_mtime).parent
        else:
            chosen,_ = QFileDialog.getOpenFileName(None,'Open reconstruction or alignment','','JSON (*.json)')
            if not chosen:
                return 0
            path = Path(chosen)
    try:
        if path.is_file() and path.name!='reconstruction.json':
            archive,layers = load_layout(path)
            win = Editor(archive,layers,path)
        else:
            win = Editor(Archive(path.parent if path.is_file() else path))
    except (OSError,ValueError,TypeError,KeyError) as e:
        QMessageBox.warning(None,'Cannot open alignment',str(e))
        return 1
    win.show()
    if args.edge_controls:
        win.open_edges()
    return app.exec()


if __name__=='__main__':
    raise SystemExit(main())
