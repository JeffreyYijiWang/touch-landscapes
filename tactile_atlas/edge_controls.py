"""Fine hysteresis controls and a pixel-exact preview of the aligned TouchNet input."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import QComboBox,QDialog,QDoubleSpinBox,QGridLayout,QHBoxLayout,QLabel,QPushButton,QVBoxLayout,QSpinBox

from .native_feed import NativeFeed
from .native_tiles import TILE_SIZE


class EdgeControls(QDialog):
    def __init__(self,editor):
        super().__init__(editor)
        self.editor = editor
        self.setWindowTitle('TouchNet edge input')
        self.setMinimumWidth(450)
        form = QVBoxLayout(self)
        self.title = QLabel()
        form.addWidget(self.title)
        grid = QGridLayout()
        self.spins = []
        for j,text in enumerate(('Canny channel','Low threshold','High threshold')):
            grid.addWidget(QLabel(text),0,j)
        for i,label in enumerate(('Red · GelSight RGB','Green · Depth','Blue · Surface normals')):
            grid.addWidget(QLabel(label),i+1,0)
            pair = []
            for j in range(2):
                spin = QDoubleSpinBox()
                spin.setRange(.05,400)
                spin.setDecimals(2)
                spin.setSingleStep(.05)
                spin.setSuffix('%')
                spin.setKeyboardTracking(False)
                spin.setAccessibleName(label+(' low',' high')[j])
                spin.valueChanged.connect(lambda _,i=i,j=j:self.edit(i,j))
                grid.addWidget(spin,i+1,j+1)
                pair.append(spin)
            self.spins.append(pair)
        form.addLayout(grid)
        note = QLabel('High starts an edge. Low keeps weaker pixels connected to it. Percentages use the adaptive threshold of each image component.')
        note.setWordWrap(True)
        form.addWidget(note)
        actions = QHBoxLayout()
        auto = QPushButton('Link to Edge strength')
        auto.clicked.connect(self.link)
        actions.addWidget(auto)
        copy = QPushButton('Copy edge levels to all')
        copy.clicked.connect(self.copy_all)
        actions.addWidget(copy)
        form.addLayout(actions)
        self.channel = QComboBox()
        self.channel.addItems(['Native TouchNet tile · RGB composite','GelSight RGB channel','Depth channel','Surface-normal channel'])
        self.channel.currentIndexChanged.connect(self.display)
        form.addWidget(self.channel)
        picker = QHBoxLayout()
        self.column,self.row = QSpinBox(),QSpinBox()
        for name,spin in [('Tile column',self.column),('Tile row',self.row)]:
            picker.addWidget(QLabel(name))
            spin.setMinimum(1)
            spin.setAccessibleName(name)
            picker.addWidget(spin)
            spin.valueChanged.connect(self.refresh)
        form.addLayout(picker)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(320,240)
        form.addWidget(self.image)
        self.status = QLabel()
        self.status.setWordWrap(True)
        form.addWidget(self.status)
        self.guard = False
        self.settings = self.signature = self.pixels = None
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='native-tile-preview')
        self.feed = self.future = self.request = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(250)

    def load_numbers(self):
        s = self.editor.current
        if not s:
            return
        self.guard = True
        for widgets,pair in zip(self.spins,s.thresholds.canny_levels()):
            for widget,value in zip(widgets,pair):
                widget.setValue(value)
        self.guard = False
        self.settings = (s.capture,s.thresholds)
        mode = 'manual levels' if s.thresholds.feed_levels else 'linked to Edge strength'
        self.title.setText(self.editor.label(s.capture)+'   ·   '+mode)

    def edit(self,i,j):
        s = self.editor.current
        if not self.guard and s:
            pairs = [[w.value() for w in p] for p in self.spins]
            if pairs[i][0]>pairs[i][1]:
                pairs[i][1-j]=pairs[i][j]
            self.editor.preset(replace(s.thresholds,feed_levels=pairs))
            self.load_numbers()
            self.refresh()

    def link(self):
        s = self.editor.current
        if s:
            self.editor.preset(replace(s.thresholds,feed_levels=None))
            self.load_numbers()
            self.refresh()

    def copy_all(self):
        s = self.editor.current
        if s:
            for layer in self.editor.states.values():
                layer.thresholds = replace(layer.thresholds,feed_levels=s.thresholds.canny_levels())
            self.editor.dirty = True
            self.editor.sync()
            self.refresh()

    def refresh(self,*_):
        if not self.isVisible():
            return
        e = self.editor
        s = e.current
        if not s or not s.visible or not s.opacity:
            self.signature = self.pixels = None
            self.image.clear()
            self.status.setText('Select a visible cell with opacity above zero.')
            return
        if self.settings!=(s.capture,s.thresholds):
            self.load_numbers()
        if self.feed is None or self.feed.archive is not e.archive:
            self.feed = NativeFeed(e.archive)
        (width,height),_ = self.feed.info(s.capture)
        tw,th = TILE_SIZE
        for spin,n in ((self.column,(width+tw-1)//tw),(self.row,(height+th-1)//th)):
            spin.blockSignals(True)
            spin.setMaximum(n)
            spin.blockSignals(False)
        x,y = (self.column.value()-1)*tw,(self.row.value()-1)*th
        box = x,y,min(tw,width-x),min(th,height-y)
        layers = [replace(a) for a in e.ordered_layers()]
        key = (id(e.archive),s.capture,box,tuple((a.capture,a.dx,a.dy,a.angle,a.opacity,a.thresholds.canny_levels()) for a in layers if a.visible and a.opacity))
        if self.future is not None:
            if self.future.done():
                if self.request==key:
                    self.signature = key
                    try:
                        self.pixels = self.future.result()
                        self.display()
                    except Exception as exc:
                        self.status.setText(str(exc))
                self.future = None
            else:
                if self.request!=key:
                    self.pixels = None
                    self.image.clear()
                    self.status.setText('Updating native tile selection…')
                return
        if self.signature==key:
            return
        self.pixels = None
        self.image.clear()
        self.status.setText(f'Preparing native pixels at ({x}, {y})…')
        self.request = key
        self.future = self.pool.submit(self.feed.tile,layers,replace(s),box)

    def display(self,*_):
        if self.pixels is None:
            return
        index = self.channel.currentIndex()
        arr = self.pixels if index==0 else np.repeat(self.pixels[:,:,index-1:index],3,axis=2)
        im = QImage(arr.data,320,240,arr.strides[0],QImage.Format_RGB888)
        self.image.setPixmap(QPixmap.fromImage(im))
        x,y,w,h = self.signature[2]
        self.status.setText(f'Native 1:1 tile at ({x}, {y}). {w} × {h} source pixels in this 320 × 240 PNG.')
