"""Offline inputs and editable layer state for wrinkle alignment."""
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .motion import Settings
from .native_gel import cell_view
from .wrinkle_edges import Thresholds, crease_edges


PHOTOS = ('GelSight RGB','Surface normals','Depth')
OVERLAYS = ('Wrinkle candidates','RGB edges','Normal edges','Depth edges','Photo only')
COLORS = ('#ff993d','#4ddcec','#ff80bc','#a6dc64','#bca0ff')


@dataclass
class Layer:
    capture: str
    dx: float = 0.
    dy: float = 0.
    angle: float = 0.
    opacity: int = 100
    photo: str = PHOTOS[0]
    overlay: str = OVERLAYS[0]
    color: str = COLORS[0]
    visible: bool = True
    thresholds: Thresholds = field(default_factory=Thresholds)

    def __post_init__(self):
        if not (self.photo in PHOTOS and self.overlay in OVERLAYS and self.color in COLORS
                and 0 <= self.opacity <= 100 and -180 <= self.angle <= 180
                and all(math.isfinite(v) and abs(v)<=10000 for v in (self.dx,self.dy))):
            raise ValueError('Invalid saved layer properties')


class Archive:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        report = json.loads((self.root/'reconstruction.json').read_text(encoding='utf8'))
        self.tiles = {p['capture']:p for p in report['placement']}
        if not self.tiles:
            raise ValueError('This reconstruction has no captured cells')
        grid = Settings().full_grid()
        self.mm = (grid.cell_height,grid.cell_width)
        self.ppm = report['pixels_per_mm']
        self.depth_range = report['depth_color_range']
        self.size = (640,480)
        # A bounded, per-project cache of decoded cell crops.
        self.fields = lru_cache(maxsize=6)(self._fields)

    def nominal_center(self, capture):
        return np.asarray(self.tiles[capture]['top_left_px'])/self.ppm + np.asarray(self.mm)/2

    def starting_pair(self):
        cells = {tuple(v['cell']):k for k,v in self.tiles.items()}
        median = np.median(list(cells),axis=0)
        center = min(cells,key=lambda c:(np.linalg.norm(c-median),c))
        others = sorted(set(cells)-{center},key=lambda c:(math.dist(c,center),abs(c[0]-center[0]),c))
        return [cells[c] for c in [center]+others[:1]]

    def _fields(self, capture, *, cnn_inputs=False):
        src = self.root/'captures'
        metadata = json.loads((src/'metadata'/f'{capture}.json').read_text(encoding='utf8'))
        bgr = cv2.imread(str(src/'gelsight'/f'{capture}.png'))
        if bgr is None:
            raise ValueError(f'Cannot read GelSight photo for {capture}')
        crop = cell_view(bgr,metadata)
        size = min(crop.shape[1],self.size[0]),min(crop.shape[0],self.size[1])
        def resize(array):
            if array.shape[:2]!=bgr.shape[:2]:
                raise ValueError(f'Unaligned capture fields in {capture}')
            return cv2.resize(cell_view(array,metadata),size,interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resize(bgr),cv2.COLOR_BGR2RGB)
        with np.load(src/'geometry'/f'{capture}.npz') as f:
            z = resize(f['depth']).astype(np.float32)
            n = resize(f['normals']).astype(np.float32)
            original_blank = f['untouched_rgb'] if 'untouched_rgb' in f else None
            blank = resize(original_blank) if original_blank is not None else None
        if not np.isfinite(z).all() or not np.isfinite(n).all():
            raise ValueError(f'Nonfinite geometry in {capture}')
        n /= np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8)
        if cnn_inputs:
            model_rgb = cv2.cvtColor(cv2.resize(crop,(320,240),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            model_blank = (cv2.resize(cell_view(original_blank,metadata),(320,240),interpolation=cv2.INTER_AREA)
                           if original_blank is not None else None)
            return rgb,z,n,blank,model_rgb,model_blank
        return rgb,z,n,blank

    def detect(self, capture, thresholds):
        rgb,z,n,blank = self.fields(capture)
        candidates,_,edges = crease_edges(rgb,z,n,blank,*self.mm,thresholds)
        lo,hi = self.depth_range
        colors = cv2.applyColorMap(np.uint8(np.clip((z-lo)/max(hi-lo,1e-6),0,1)*255),cv2.COLORMAP_TURBO)
        photos = (rgb,np.uint8((n.clip(-1,1)+1)*127.5),cv2.cvtColor(colors,cv2.COLOR_BGR2RGB))
        return dict(zip(PHOTOS,photos)),dict(zip(OVERLAYS,(candidates,edges['rgb'],edges['normal'],edges['depth'],None)))


def save_layout(path, archive, layers):
    # Write the complete document beside its destination before replacing it.
    try:
        relative = os.path.relpath(archive.root,path.parent)
    except ValueError:  # Separate Windows volumes
        relative = str(archive.root)
    data = dict(format='tactile-alignment-v1',reconstruction=relative,
                coordinates='Offsets from the registered cell center in mm. Right and down are positive. Rotation is clockwise.',
                layers=[asdict(s) for s in layers])
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf8') as f:
        tmp = Path(f.name)
        try:
            json.dump(data,f,indent=2,allow_nan=False)
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def load_layout(path):
    data = json.loads(path.read_text(encoding='utf8'))
    if data.get('format')!='tactile-alignment-v1':
        raise ValueError('Choose a saved wrinkle alignment JSON')
    archive = Archive(path.parent/data['reconstruction'])
    layers = [Layer(**{**row,'thresholds':Thresholds(**row['thresholds'])}) for row in data['layers']]
    ids = [s.capture for s in layers]
    if len(ids)!=len(set(ids)) or any(k not in archive.tiles for k in ids):
        raise ValueError('Saved layer list does not match this reconstruction')
    return archive,layers
