"""Precision-preserving texture exports. Dimensions are width x height, not XYZ scale."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

MAP_SIZE = (3000, 2000)


def resample_height(field, size=MAP_SIZE):
    """Sample original a,c,b / b,c,d grid triangles, including their outer edges."""
    field = np.asarray(field, dtype=np.float32)
    if field.ndim != 2 or min(field.shape) < 2 or not np.isfinite(field).all():
        raise ValueError('Height must be a finite 2D field with at least 2x2 samples')
    w, h = size
    if min(w, h) < 2:
        raise ValueError('Map dimensions must be at least 2x2')
    sy, sx = field.shape
    x = np.linspace(0, sx-1, w, dtype=np.float32)
    y = np.linspace(0, sy-1, h, dtype=np.float32)
    ix = np.minimum(x.astype(int), sx-2)
    iy = np.minimum(y.astype(int), sy-2)
    fx, fy = x-ix, y-iy
    result = np.empty((h, w), np.float32)
    for row in range(h):
        a, b = field[iy[row], ix], field[iy[row], ix+1]
        c, d = field[iy[row]+1, ix], field[iy[row]+1, ix+1]
        result[row] = np.where(fx+fy[row] <= 1,
                              a+(b-a)*fx+(c-a)*fy[row],
                              d+(c-d)*(1-fx)+(b-d)*(1-fy[row]))
    return result


def height_normals(field, span):
    """OpenGL tangent RGB: +U right, +V up; source image rows run down."""
    if len(span) != 2 or not np.isfinite(span).all() or min(span) <= 0:
        raise ValueError('Surface span must contain two finite positive extents')
    h, w = field.shape
    dy, dx = np.gradient(field, span[1]/(h-1), span[0]/(w-1))
    normals = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    return normals / np.linalg.norm(normals, axis=-1, keepdims=True)


def export_maps(field, folder, *, span, units, source, size=MAP_SIZE):
    """Keep all source UVs; resampling changes pixel density, never the surface span."""
    height = resample_height(field, size)
    normals = height_normals(height, span)
    lo, hi = float(height.min()), float(height.max())
    scale = (hi-lo)/65535 if hi > lo else 0.
    encoded = np.rint((height-lo)/scale).clip(0,65535).astype(np.uint16) if scale else np.zeros(height.shape, np.uint16)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    info.add_text('DepthMin', str(lo))
    info.add_text('DepthMax', str(hi))
    info.add_text('DepthUnits', units)
    Image.fromarray(encoded).save(folder/'heightmap.png', pnginfo=info)
    Image.fromarray(np.rint((normals*.5+.5)*255).clip(0,255).astype(np.uint8)).save(folder/'normal.png')
    metadata = dict(size=list(size), source_size=list(field.shape[1::-1]), source=source,
                    units=units, span=list(span), height_min=lo, height_max=hi,
                    height_decode='height = uint16 * scale + offset', scale=scale, offset=lo,
                    height_bit_depth=16, normal_convention='OpenGL tangent +U right, +V up; linear data, not sRGB',
                    normal_source='Derivative of the exported floating-point height before PNG quantization',
                    resampling='Original grid triangle planes; complete UV extent, no crop, no inferred detail',
                    aspect='Apply to the recorded surface span; image aspect does not change geometry',
                    files=dict(height='heightmap.png', normal='normal.png'))
    (folder/'maps.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    return metadata
