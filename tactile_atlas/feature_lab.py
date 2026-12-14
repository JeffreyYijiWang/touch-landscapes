"""Native controls for RGB-only feature matching and candidate assembly."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import cv2
import numpy as np

from PySide6.QtCore import Qt,QTimer
from PySide6.QtGui import QImage,QPixmap,QTransform,QPen,QColor
from PySide6.QtWidgets import (QApplication,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,
    QDoubleSpinBox,QSpinBox,QComboBox,QCheckBox,QPushButton,QLabel,QFileDialog,
    QGraphicsView,QGraphicsScene,QSplitter,QMessageBox,QScrollArea)
from .texture_features import FeatureSettings,enhance,run

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'captures/projects/front hand/reconstructions/20261112-035150/overlap-study'


def pixmap(bgr):
    rgb=cv2.cvtColor(np.ascontiguousarray(bgr),cv2.COLOR_BGR2RGB)
    return QPixmap.fromImage(QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format_RGB888).copy())


class View(QGraphicsView):
    def wheelEvent(self,event):
        factor=1.2 if event.angleDelta().y()>0 else 1/1.2
        self.scale(factor,factor)


class Lab(QWidget):
    def __init__(self,source):
        super().__init__()
        self.setWindowTitle('RGB Feature Lab — contrast, matches and cell overlap')
        self.resize(1380,900)
        self.source=source
        self.report=None
        self.result_folder=None
        self.future=None
        self.cancel=threading.Event()
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.message=''
        layout=QVBoxLayout(self)
        self.path=QLabel(str(source))
        layout.addWidget(self.path)
        toolbar=QHBoxLayout()
        choose=QPushButton('Choose collection overlap folder');choose.clicked.connect(self.choose)
        toolbar.addWidget(choose)
        self.run_button=QPushButton('Run RGB matching');self.run_button.clicked.connect(self.start)
        toolbar.addWidget(self.run_button)
        merge=QPushButton('Combine wrinkle study runs');merge.clicked.connect(self.merge_wrinkles)
        toolbar.addWidget(merge)
        cancel=QPushButton('Cancel run');cancel.clicked.connect(self.cancel.set);toolbar.addWidget(cancel)
        layout.addLayout(toolbar)
        split=QSplitter()
        layout.addWidget(split,1)
        controls=QWidget();form=QFormLayout(controls)
        self.inputs={}
        def number(key,label,low,high,value,step,decimals=2):
            box=QDoubleSpinBox()
            box.setRange(low,high);box.setDecimals(decimals);box.setSingleStep(step);box.setValue(value)
            form.addRow(label,box);self.inputs[key]=box
            box.valueChanged.connect(self.preview)
        number('clahe','Local contrast (0 = off)',0,20,5,.5)
        number('gamma','Gamma',.2,4,1,.1)
        number('sift_contrast','Feature sensitivity (lower = more)',.0001,.2,.004,.001,4)
        number('ratio','Descriptor ratio (higher = looser)',.5,.95,.82,.01)
        number('reprojection_px','Alignment tolerance (pixels)',.5,12,4,.5)
        number('min_inliers','Minimum matching points',4,100,6,1,0)
        number('min_inlier_fraction','Minimum inlier fraction',.1,1,.35,.05)
        number('max_features','Maximum features per image',100,5000,1200,100,0)
        number('radius','Neighbor radius (0 = all cells)',0,20,0,1,0)
        number('canny_low','Canny low',0,254,25,1,0)
        number('canny_high','Canny high',1,255,80,1,0)
        self.method=QComboBox();self.method.addItems(['SIFT on enhanced RGB','SIFT on Canny edges','Wrinkle ensemble (6 methods + RootSIFT)'])
        form.addRow('Feature method',self.method);self.method.currentIndexChanged.connect(self.preview)
        self.background=QComboBox();self.background.addItems(['Original image','Subtract collection median'])
        form.addRow('Background',self.background);self.background.currentIndexChanged.connect(self.preview)
        self.exclude=QCheckBox('Exclude stationary camera-pattern matches')
        form.addRow(self.exclude)
        discovery=QPushButton('Wrinkle discovery preset')
        discovery.clicked.connect(self.wrinkle_preset);form.addRow(discovery)
        self.presets=QComboBox();self.presets.addItems(['Contrast experiment','Conservative','Sensitive','Loaded settings'])
        self.presets.currentIndexChanged.connect(self.preset);form.addRow('Preset',self.presets)
        self.pair=QComboBox();self.pair.currentIndexChanged.connect(self.draw_pair);form.addRow('Inspect matched pair',self.pair)
        self.mode=QComboBox();self.mode.addItems(['Machine XY','Candidate assembly'])
        self.mode.currentIndexChanged.connect(self.draw_graph);form.addRow('Graph placement',self.mode)
        self.alpha=QDoubleSpinBox();self.alpha.setRange(.05,1);self.alpha.setSingleStep(.05);self.alpha.setValue(.65)
        self.alpha.valueChanged.connect(self.draw_graph);form.addRow('Layer opacity',self.alpha)
        self.stats=QLabel('Preview shows original RGB, enhanced RGB and Canny. Depth is excluded from matching.')
        self.stats.setWordWrap(True);form.addRow(self.stats)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(controls);split.addWidget(scroll)
        right=QWidget();right_layout=QVBoxLayout(right)
        self.preview_label=QLabel();self.preview_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.preview_label)
        self.graph=View();self.scene=QGraphicsScene();self.graph.setScene(self.scene)
        self.graph.setDragMode(QGraphicsView.ScrollHandDrag)
        right_layout.addWidget(self.graph,1)
        self.pair_label=QLabel();self.pair_label.setAlignment(Qt.AlignCenter);right_layout.addWidget(self.pair_label)
        split.addWidget(right);split.setSizes([390,950])
        self.status=QLabel('Ready');layout.addWidget(self.status)
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(200)
        self.load_source()
        results=sorted((source.parent/'rgb-feature-lab').glob('*/report.json'))
        if results:self.load_result(max(results,key=lambda p:p.stat().st_mtime).parent)

    def settings(self):
        values={key:box.value() for key,box in self.inputs.items()}
        for key in ('min_inliers','max_features','radius','canny_low','canny_high'):values[key]=int(values[key])
        return FeatureSettings(**values,method=('sift','canny_sift','wrinkle_ensemble')[self.method.currentIndex()],
            background='median' if self.background.currentIndex() else 'none',exclude_stationary=self.exclude.isChecked())

    def load_source(self):
        self.source_report=json.loads((self.source/'report.json').read_text())
        self.images=[cv2.imread(str(self.source/f'{i}-rgb.png')) for i in range(len(self.source_report['tiles']))]
        if any(im is None for im in self.images):raise ValueError('Missing RGB images')
        self.median=np.median([cv2.cvtColor(im,cv2.COLOR_BGR2LAB)[:,:,0] for im in self.images],axis=0)
        self.path.setText(str(self.source));self.preview()

    def preview(self,*_):
        if not hasattr(self,'images'):return
        settings=self.settings()
        original=self.images[0]
        enhanced=enhance(original,settings,self.median if settings.background=='median' else None)
        edges=cv2.Canny(cv2.cvtColor(enhanced,cv2.COLOR_BGR2GRAY),settings.canny_low,settings.canny_high)
        panel=np.hstack([original,enhanced,cv2.cvtColor(edges,cv2.COLOR_GRAY2BGR)])
        if settings.method=='wrinkle_ensemble':
            from .wrinkle_overlap import wrinkle_fields
            _,fields,_=wrinkle_fields(original,self.median,settings)
            panel=np.hstack([enhanced,cv2.cvtColor(fields['blackhat'],cv2.COLOR_GRAY2BGR),
                             cv2.cvtColor(fields['ridge'],cv2.COLOR_GRAY2BGR)])
        self.preview_label.setPixmap(pixmap(panel).scaled(900,220,Qt.KeepAspectRatio,Qt.SmoothTransformation))

    def preset(self,index):
        if index==3:return
        values=({'clahe':5,'sift_contrast':.004,'ratio':.82,'reprojection_px':4,'min_inliers':6},
                {'clahe':2,'sift_contrast':.02,'ratio':.72,'reprojection_px':2,'min_inliers':12},
                {'clahe':8,'sift_contrast':.001,'ratio':.88,'reprojection_px':5,'min_inliers':5})[index]
        for key,value in values.items():self.inputs[key].setValue(value)

    def wrinkle_preset(self):
        self.presets.setCurrentIndex(3)
        self.method.setCurrentIndex(2);self.exclude.setChecked(True)
        values=dict(clahe=7,gamma=1,sift_contrast=.001,ratio=.93,reprojection_px=5,
                    min_inliers=5,min_inlier_fraction=.15,max_features=800,radius=0,
                    canny_low=15,canny_high=60)
        for key,value in values.items():self.inputs[key].setValue(value)
        self.status.setText('Discovery settings: inspect every added link; weak matches can be incorrect.')

    def choose(self):
        if self.future:
            self.status.setText('Finish or cancel the active run before changing collection')
            return
        folder=QFileDialog.getExistingDirectory(self,'Choose overlap-study folder',str(self.source))
        if folder:
            previous=self.source
            try:
                self.source=Path(folder);self.load_source()
                self.report=None;self.result_folder=None;self.scene.clear();self.pair.clear()
            except Exception as error:
                self.source=previous;QMessageBox.warning(self,'Cannot load collection',str(error))

    def start(self):
        if self.future:return
        try:settings=self.settings();settings.validate()
        except ValueError as error:
            QMessageBox.warning(self,'Invalid settings',str(error));return
        self.cancel.clear()
        out=self.source.parent/'rgb-feature-lab'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.pending=out
        self.message='Preparing enhanced RGB images'
        self.run_button.setEnabled(False)
        self.future=self.pool.submit(run,self.source,out,settings,self.progress,self.cancel)

    def progress(self,message):
        self.message=message

    def merge_wrinkles(self):
        if self.future:return
        from .wrinkle_overlap import merge_studies
        sources=[]
        for path in (self.source.parent/'rgb-feature-lab').glob('*/report.json'):
            try:report=json.loads(path.read_text())
            except (OSError,ValueError):continue
            if (report.get('method')=='wrinkle-ensemble' and not report.get('merged_from')
                and Path(report['source']).resolve()==self.source.resolve()):
                sources.append(path.parent)
        if not sources:
            self.status.setText('Run a wrinkle ensemble first.');return
        self.pending=self.source.parent/'rgb-feature-lab'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.message=f'Combining {len(sources)} wrinkle studies'
        self.run_button.setEnabled(False)
        self.future=self.pool.submit(merge_studies,sorted(sources),self.pending,self.progress)

    def tick(self):
        if self.future:
            self.status.setText(self.message)
            if self.future.done():
                try:self.future.result();self.load_result(self.pending);self.status.setText(self.message)
                except Exception as error:self.status.setText(str(error))
                self.future=None;self.run_button.setEnabled(True)

    def load_result(self,folder):
        self.result_folder=folder
        self.report=json.loads((folder/'report.json').read_text())
        saved=self.report.get('settings',{})
        self.presets.setCurrentIndex(3)
        for key,box in self.inputs.items():
            if key in saved:box.setValue(saved[key])
        self.method.setCurrentIndex(('sift','canny_sift','wrinkle_ensemble').index(saved.get('method','sift')))
        self.background.setCurrentIndex(int(saved.get('background')=='median'))
        self.exclude.setChecked(saved.get('exclude_stationary',False))
        self.pair.blockSignals(True);self.pair.clear()
        pairs=[(i,e) for i,e in enumerate(self.report['pairs']) if e.get('matrix')]
        pairs.sort(key=lambda row:(row[1]['sensor_fixed_warning'],-row[1]['best']['inliers']))
        for i,e in pairs:self.pair.addItem(f"{self.report['tiles'][e['a']]['cell']} ↔ {self.report['tiles'][e['b']]['cell']} · {e['best']['inliers']} points",i)
        self.pair.blockSignals(False)
        c=self.report['coverage']
        self.stats.setText(f"{len(c['candidate_cells'])}/{c['total_cells']} cells linked ({c['candidate_percent']:.1f}%). RGB candidates require inspection. Output: {folder}")
        if 'connectivity' in self.report:
            g=self.report['connectivity']
            self.stats.setText(self.stats.text()+f"\n{g['component_count']} components; sizes: {[len(v) for v in g['components']]}. Target ≤3: {'met' if g['target_met'] else 'not met'}.")
        self.draw_graph();self.draw_pair()

    def draw_graph(self,*_):
        if not self.report:return
        self.scene.clear()
        key='pose' if self.mode.currentIndex() else 'nominal'
        for i,tile in enumerate(self.report['tiles']):
            image=cv2.imread(str(self.result_folder/f'{i}-enhanced.jpg'))
            item=self.scene.addPixmap(pixmap(image))
            m=tile[key]
            item.setTransform(QTransform(m[0][0],m[1][0],m[0][1],m[1][1],m[0][2],m[1][2]))
            item.setOpacity(self.alpha.value())
            label=self.scene.addText(str(tile['cell']))
            label.setDefaultTextColor(QColor('white'));label.setPos(m[0][2],m[1][2])
        selected=self.pair.currentData()
        for index,edge in enumerate(self.report['pairs']):
            if 'matrix' not in edge:continue
            centers=[]
            for side in ('a','b'):
                matrix=np.array(self.report['tiles'][edge[side]][key])
                centers.append(matrix[:2,:2]@np.array([280,200])+matrix[:2,2])
            color=QColor(255,190,70,190 if index==selected else 60)
            pen=QPen(color);pen.setWidthF(5 if index==selected else 1.5)
            self.scene.addLine(*centers[0],*centers[1],pen)
        self.graph.fitInView(self.scene.itemsBoundingRect(),Qt.KeepAspectRatio)

    def draw_pair(self,*_):
        if not self.report or self.pair.currentData() is None:return
        e=self.report['pairs'][self.pair.currentData()]
        a=cv2.imread(str(self.result_folder/f"{e['a']}-enhanced.jpg"))
        b=cv2.imread(str(self.result_folder/f"{e['b']}-enhanced.jpg"))
        matrix=np.array(e['matrix'])
        warped=cv2.warpAffine(b,matrix[:2],(560,400))
        panel=cv2.addWeighted(a,.5,warped,.5,0)
        for p in e['best']['points_a']:
            cv2.circle(panel,tuple(np.rint(p).astype(int)),3,(0,255,255),1)
        self.pair_label.setPixmap(pixmap(panel).scaled(650,260,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        self.status.setText(f"Overlap {e['overlap']['a_percent']:.1f}% · rotation {e['rotation_deg']:.2f}°"+
                           (' · Possible stationary gel pattern' if e['sensor_fixed_warning'] else ' · Inspect correspondence'))
        if self.report.get('method')=='wrinkle-ensemble':
            self.status.setText(self.status.text()+f" · {e['best']['channel']} · {len(e['best']['support'])} agreeing fields"+
                               (' · Cycle conflict' if e.get('cycle_warning') else ''))
        self.draw_graph()

    def closeEvent(self,event):
        self.cancel.set();self.pool.shutdown(wait=False,cancel_futures=True);event.accept()


def main():
    cv2.setNumThreads(1)
    app=QApplication(sys.argv)
    window=Lab(Path(sys.argv[1]) if len(sys.argv)>1 else DEFAULT)
    window.show()
    app.exec()


if __name__=='__main__':main()
