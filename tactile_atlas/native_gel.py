"""Full-sensor cell capture using the bundled per-pixel GelSight Mini normal model."""
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from .map_export import export_maps
from .mesh_export import write_height_ply


def cell_roi(shape):
    h, w = shape[:2]
    return [round(w*.1), round(h*.1), round(w*.8), round(h*.8)]


def cell_view(array, metadata):
    if 'cell_roi_xywh' not in metadata:
        return array
    x, y, w, h = metadata['cell_roi_xywh']
    return array[y:y+h, x:x+w]


def write_blank_reference(folder, rgb, metadata):
    """Publish the lossless RGB reference and its acquisition record together."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix='.writing-') as tmp:
        stage = Path(tmp)/'reference'
        stage.mkdir()
        if not cv2.imwrite(str(stage/'untouched.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError('Could not write the untouched GelSight PNG')
        (stage/'reference.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
        stage.rename(folder)


class BlankAverage:
    """Average distinct full sensor frames during the existing optical calibration."""
    target = 8

    def __init__(self):
        self.count = 0
        self.total = self.rgb = self.sample = None
        self.noise = 0.

    def add(self, rgb):
        if self.count == self.target:
            return
        sample = rgb[::8, ::8]
        if self.total is None:
            self.total = rgb.astype(np.uint16)
            self.sample = sample.copy()
        else:
            if rgb.shape != self.total.shape:
                raise ValueError('Camera size changed during blank calibration')
            self.total += rgb
            difference = cv2.absdiff(sample, self.sample).max(axis=2)
            self.noise = max(self.noise, float(np.percentile(difference, 99)))
        self.count += 1
        if self.count == self.target:
            self.rgb = ((self.total + self.count//2)//self.count).astype(np.uint8)
            self.total = self.sample = None


def contact_mask(rgb, blank, noise):
    if rgb.shape != blank.shape:
        raise ValueError('Untouched reference and contact image must have the same dimensions')
    delta = cv2.absdiff(rgb, blank).max(axis=2)
    return cv2.GaussianBlur(delta, (3, 3), 0) > max(3., noise)


def model_slopes(rgb, layers):
    h, w = rgb.shape[:2]
    slopes = np.empty((h, w, 2), np.float32)
    x = np.arange(w, dtype=np.float32)/w
    rows = max(1, 32768//w)
    for start in range(0, h, rows):
        stop = min(start+rows, h)
        features = np.empty((stop-start, w, 5), np.float32)
        features[:, :, :3] = rgb[start:stop, :, ::-1]/np.float32(255)
        features[:, :, 3] = np.arange(start, stop, dtype=np.float32)[:, None]/h
        features[:, :, 4] = x
        values = features.reshape(-1, 5)
        for index, (weight, bias) in enumerate(layers):
            values = values @ weight.T
            values += bias
            if index < len(layers)-1:
                np.maximum(values, 0, out=values)
        xy = values.reshape(stop-start, w, 2)
        length = np.linalg.norm(xy, axis=2)
        xy /= np.maximum(1., length/.995)[:, :, None]
        nz = np.sqrt(1.-np.sum(xy*xy, axis=2))
        slopes[start:stop] = -xy/nz[:, :, None]
    return slopes


def native_fields(rgb, blank, weights, regularization):
    if rgb.shape != blank.shape or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Native capture needs a matching RGB blank')
    flat = np.fromfile(weights, dtype='<f4')
    layers = []
    offset = 0
    for inputs, outputs in ((5,64), (64,64), (64,64), (64,2)):
        end = offset + inputs*outputs
        layers.append((flat[offset:end].reshape(outputs, inputs), flat[end:end+outputs]))
        offset = end + outputs
    if offset != flat.size:
        raise ValueError('Unexpected Mini model weight layout')
    slope = model_slopes(rgb, layers) - model_slopes(blank, layers)
    normals = np.dstack((-slope, np.ones(rgb.shape[:2], np.float32)))
    normals /= np.linalg.norm(normals, axis=2)[:, :, None]
    h, w = rgb.shape[:2]
    _, _, crop_w, crop_h = cell_roi(rgb.shape)
    sx, sy = 320/crop_w, 240/crop_h
    # Solve least squares for forward differences on a free boundary. Report height
    # on the same nominal solver-pixel scale as the legacy 320 x 240 cell crop.
    dx = .5*sx*(slope[:, :-1, 0] + slope[:, 1:, 0])
    dy = .5*sy*(slope[:-1, :, 1] + slope[1:, :, 1])
    rhs = np.zeros((h+h%2, w+w%2), np.float32)
    rhs[:h, :w-1] -= dx
    rhs[:h, 1:w] += dx
    rhs[:h-1, :w] -= dy
    rhs[1:h, :w] += dy
    ph, pw = rhs.shape
    eigen = (2-2*np.cos(np.pi*np.arange(pw)/pw) +
             (2-2*np.cos(np.pi*np.arange(ph)/ph))[:, None] + regularization*sx*sy).astype(np.float32)
    eigen[0, 0] = 1
    spectrum = cv2.dct(rhs)/eigen
    spectrum[0, 0] = 0
    return cv2.idct(spectrum)[:h, :w], normals


def save_native(folder, cell, position, frame, weights, *, acquisition_mode=None):
    rgb, blank = frame.native_rgb, frame.native_blank
    settings = json.loads(frame.signature)
    depth, normals = native_fields(rgb, blank, weights, settings['lambda'])
    h, w = depth.shape
    settings.update(capture_model='nnmini-blank-gradient', delivered_wh=[w,h])
    metadata = dict(cell=cell, position=position, frame=frame.sequence, stamp=frame.stamp,
                    calibration=json.dumps(settings), delivered_wh=[w,h], saved_wh=[w,h],
                    cell_roi_xywh=cell_roi(depth.shape), model='nnmini native RGB and blank slopes',
                    depth_units='relative solver units on 320x240 cell scale',
                    blank_frames=BlankAverage.target, blank_noise_dn=frame.blank_noise)
    if acquisition_mode:
        metadata.update(acquisition_mode=acquisition_mode,
                        position_measured=acquisition_mode == 'artframe',
                        position_description=('Nominal grid coordinates; manually positioned sensor'
                                              if acquisition_mode == 'manual' else acquisition_mode))
    if getattr(frame, 'blank_reference_id', None):
        metadata['blank_reference_id'] = frame.blank_reference_id
    lo, hi = np.percentile(cell_view(depth, metadata), [1,99])
    heat = np.clip((depth-lo)*(255/max(hi-lo, 1e-6)), 0, 255).astype(np.uint8)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix='.writing-') as tmp:
        stage = Path(tmp)/'cell'
        stage.mkdir()
        for name, img in [('rgb', rgb[:, :, ::-1]), ('untouched', blank[:, :, ::-1]),
                          ('depth', cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)),
                          ('normals', ((normals[:, :, ::-1]+1)*127.5).astype(np.uint8))]:
            if not cv2.imwrite(str(stage/f'{name}.png'), img):
                raise OSError(f'Could not save {name}')
        np.savez_compressed(stage/'geometry.npz', depth=depth, normals=normals, untouched_rgb=blank)
        native_depth = cell_view(depth, metadata)
        nh,nw = native_depth.shape
        span = (320*(nw-1)/nw,240*(nh-1)/nh)
        mesh = write_height_ply(stage/'mesh-native.ply',native_depth,span=span,
                                rgb=cell_view(rgb,metadata),units=metadata['depth_units'])
        mesh.update(source='geometry.npz',source_roi=metadata['cell_roi_xywh'],
                    method='Every native ROI depth sample, without preview resizing')
        (stage/'mesh.json').write_text(json.dumps(mesh,indent=2),encoding='utf8')
        metadata['native_mesh'] = 'mesh.json'
        export_maps(native_depth, stage/'maps-3000x2000', span=span,
                    units=metadata['depth_units'], source='geometry.npz depth, saved cell ROI')
        metadata['texture_maps'] = 'maps-3000x2000/maps.json'
        (stage/'capture.json').write_text(json.dumps(metadata, indent=2))
        stage.rename(folder)
    return folder
