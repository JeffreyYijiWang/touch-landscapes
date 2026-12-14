"""TouchNet input tiles in the original camera pixel grid."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .native_tiles import extract
from .wrinkle_edges import canny_fields


def frame_info(archive,key):
    base = archive.root/'captures'
    with Image.open(base/'gelsight'/f'{key}.png') as im:
        size = im.size
    meta = json.loads((base/'metadata'/f'{key}.json').read_text(encoding='utf8'))
    roi = tuple(meta.get('cell_roi_xywh',(0,0,*size)))
    x,y,w,h = roi
    if min(w,h)<=0 or x<0 or y<0 or x+w>size[0] or y+h>size[1]:
        raise ValueError(f'Invalid cell crop in {key}')
    return size,roi


def native_edges(archive,key,levels,roi):
    base = archive.root/'captures'
    rgb = cv2.cvtColor(cv2.imread(str(base/'gelsight'/f'{key}.png')),cv2.COLOR_BGR2RGB)
    h,w = rgb.shape[:2]
    px,py = np.asarray(archive.mm)/roi[2:]
    def residual(channel):
        # Three box passes approximate a Gaussian at the specified physical scale.
        # All filtering is on the original pixel grid, across future tile boundaries.
        def smooth(img,mm):
            k = tuple(2*max(1,round(mm/pitch))+1 for pitch in (px,py))
            for _ in range(3):
                img = cv2.blur(img,k,borderType=cv2.BORDER_REFLECT_101)
            return img
        fine = smooth(channel,.045)
        return fine-smooth(fine,.5)
    def edges(channels,level):
        out = np.zeros((h,w),bool)
        for channel in channels:
            out |= canny_fields([residual(channel)],levels=level)
        return out
    with np.load(base/'geometry'/f'{key}.npz') as f:
        if 'untouched_rgb' not in f:
            raise ValueError(f'{key} needs a paired untouched RGB frame')
        blank = f['untouched_rgb']
        if blank.shape!=rgb.shape:
            raise ValueError(f'Mismatched blank in {key}')
        red = edges((rgb[:,:,i].astype(np.float32)-blank[:,:,i] for i in range(3)),levels[0])
        z = f['depth'].astype(np.float32,copy=False)
        n = f['normals'].astype(np.float32,copy=False)
        if z.shape!=(h,w) or n.shape!=rgb.shape:
            raise ValueError(f'Mismatched native geometry in {key}')
        green = edges([z],levels[1])
        nz = np.maximum(n[:,:,2],.05)
        blue = edges((-n[:,:,i]/nz for i in range(2)),levels[2])
    return np.stack((red,green,blue),axis=2).astype(np.uint8)*255


class NativeFeed:
    def __init__(self,archive,cache_dir=None):
        self.archive = archive
        self.cache_dir = cache_dir
        self.info = lru_cache(maxsize=None)(lambda k:frame_info(archive,k))
        self.edges = lru_cache(maxsize=32 if cache_dir is None else 4)(self._edges)

    def _edges(self,key,levels):
        if self.cache_dir is None:
            return native_edges(self.archive,key,levels,self.info(key)[1])
        import hashlib
        token = hashlib.sha256(repr(levels).encode()).hexdigest()[:16]
        path = Path(self.cache_dir)/f'{key}-{token}.npy'
        if not path.exists():
            np.save(path,native_edges(self.archive,key,levels,self.info(key)[1]))
        return np.load(path,mmap_mode='r')

    def tile(self,layers,target,box):
        from .edge_touchnet import blend,frame,region
        x,y,w,h = box
        _,roi = self.info(target.capture)
        rx,ry,rw,rh = roi
        own = self.edges(target.capture,target.thresholds.canny_levels())
        out = own[y:y+h,x:x+w].copy()
        # Alignment applies to the calibrated footprint. Retain the target's own
        # unmodified native edge pixels in the surrounding camera margin.
        x0,y0 = max(x,rx),max(y,ry)
        x1,y1 = min(x+w,rx+rw),min(y+h,ry+rh)
        if x1>x0 and y1>y0:
            wh = x1-x0,y1-y0
            inverse = np.linalg.inv(frame(self.archive,target,(rw,rh)))
            inverse[:2,2] -= [x0-rx,y0-ry]
            dest = np.zeros((wh[1],wh[0],3),np.uint8)
            alpha = np.zeros(wh[::-1],np.float32)
            for s in layers:
                if not s.visible or not s.opacity:
                    continue
                _,(sx,sy,sw,sh) = self.info(s.capture)
                m = inverse@frame(self.archive,s,(sw,sh))
                if region(m,(sw,sh),wh) is None:
                    continue
                src = self.edges(s.capture,s.thresholds.canny_levels())
                # Read just the source pixels this output patch can sample.
                inv = np.linalg.inv(m)
                corners = np.array([[0,0],[wh[0],0],[0,wh[1]],wh])@inv[:2,:2].T+inv[:2,2]
                a = np.maximum(0,np.floor(corners.min(axis=0)).astype(int)-2)
                b = np.minimum([sw,sh],np.ceil(corners.max(axis=0)).astype(int)+3)
                if np.any(b<=a):
                    continue
                cropped = src[sy+a[1]:sy+b[1],sx+a[0]:sx+b[0]]
                m[:2,2] += m[:2,:2]@a
                blend(dest,alpha,cropped,m,s.opacity)
            out[y0-y:y1-y,x0-x:x1-x] = dest
        return extract(out,(0,0,w,h))


def infer_frame(net,feed,layers,target,out):
    """Accumulate each tile's valid slopes, then solve once over the full frame."""
    from .native_tiles import write_grid
    from .touchnet import cnn_gradients,integrate_gradients
    size,roi = feed.info(target.capture)
    key = target.capture
    src = feed.archive.root/'captures'
    with Image.open(src/'gelsight'/f'{key}.png') as im:
        rgb = np.array(im.convert('RGB'))
    with np.load(src/'geometry'/f'{key}.npz') as f:
        blank = f['untouched_rgb']
    gradients = np.empty((2,2,*size[::-1]),np.float32)
    inputs = np.empty_like(rgb)
    zero = np.zeros((240,320,3),np.uint8)
    def infer(box):
        x,y,w,h = box
        inp = feed.tile(layers,target,box)
        inputs[y:y+h,x:x+w] = inp[:h,:w]
        for index,(a,b) in enumerate(((extract(rgb,box),extract(blank,box)),(inp,zero))):
            g = cnn_gradients(net,a,b,origin=(x,y),roi=roi)
            gradients[index,:,y:y+h,x:x+w] = g[:,:h,:w]
        return inp
    manifest = write_grid(size,out/'inputs'/key,infer)
    rx,ry,rw,rh = roi
    bounds = np.s_[ry:ry+rh,rx:rx+rw]
    fields = []
    for i,name in enumerate(('rgb','edge')):
        height = integrate_gradients(gradients[i,0]*(320/rw),gradients[i,1]*(240/rh))
        # The 16-bit PNG retains the original frame dimensions. Record its scale.
        maximum = float(height.max())
        encoded = np.uint16(np.rint(height*(65535/maximum)).clip(0,65535)) if maximum else np.zeros_like(height,np.uint16)
        Image.fromarray(encoded).save(out/'responses'/f'{key}-{name}.png',compress_level=2)
        manifest[f'{name}_height_per_dn'] = maximum/65535
        fields.append(height[bounds].copy())
    manifest.update(cell_roi_xywh=roi,coordinates='Global camera pixel centers mapped to calibrated 320 x 240 ROI coordinates')
    (out/'inputs'/key/'tiles.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return inputs[bounds],*fields,manifest
