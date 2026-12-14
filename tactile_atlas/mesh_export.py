"""Native-sample mesh export, independent of live-preview and texture resolutions.

python -m tactile_atlas.mesh_export CAPTURE_FOLDER NEW_OUTPUT --full-sensor
Add --reconstruct-rgb to rerun the Mini model on the original RGB + untouched.png.
Use --batch for a collection. No robot or camera is opened.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from .map_export import export_maps

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT/'vendor/gelsight/gelsight_p5/models/nnmini_mlp_weights.bin'
VERTEX = np.dtype([('xyz','<f4',(3,)), ('uv','<f4',(2,)), ('rgb','u1',(3,))])
FACE = np.dtype([('count','u1'),('indices','<i4',(3,))])


def write_height_ply(path, field, *, span, rgb=None, units='solver units', chunk_rows=32):
    """Write every input sample once; triangles keep original grid diagonals.

    Only a few rows of vertex/face records are allocated at a time. No smoothing,
    subdivision, quantized depth image, or floating-point height resampling.
    """
    field = np.asarray(field)
    if field.ndim != 2 or min(field.shape) < 2 or not np.isfinite(field).all():
        raise ValueError('Mesh requires a finite 2D height field with at least 2x2 samples')
    if field.min() < -np.finfo(np.float32).max or field.max() > np.finfo(np.float32).max:
        raise ValueError('Height values exceed float32 PLY range')
    if len(span) != 2 or not np.isfinite(span).all() or min(span) <= 0:
        raise ValueError('Mesh span must be finite and positive')
    if chunk_rows < 1:
        raise ValueError('chunk_rows must be positive')
    h,w = field.shape
    if h*w > np.iinfo(np.int32).max:
        raise ValueError('Mesh exceeds signed 32-bit PLY indexing')
    if rgb is not None and (rgb.shape != (h,w,3) or rgb.dtype != np.uint8):
        raise ValueError('RGB must be aligned uint8 at the same native dimensions')
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    vertices, faces = w*h, 2*(w-1)*(h-1)
    expected = vertices*VERTEX.itemsize + faces*FACE.itemsize
    if shutil.disk_usage(path.parent).free < expected+16*1024**2:
        raise OSError(f'Insufficient disk space for {expected:,} bytes of native mesh data')
    header = (f'ply\nformat binary_little_endian 1.0\ncomment Native samples; units in mesh.json\n'
              f'element vertex {vertices}\nproperty float x\nproperty float y\nproperty float z\n'
              'property float s\nproperty float t\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n'
              f'element face {faces}\nproperty list uchar int vertex_indices\nend_header\n').encode('ascii')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.ply.part',delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(header)
            x = np.linspace(0,span[0],w,dtype=np.float32)
            u = np.linspace(0,1,w,dtype=np.float32)
            for start in range(0,h,chunk_rows):
                stop = min(h,start+chunk_rows)
                rows = np.arange(start,stop,dtype=np.float32)
                data = np.empty((stop-start,w),VERTEX)
                data['xyz'][...,0] = x
                data['xyz'][...,1] = -rows[:,None]*span[1]/(h-1)
                data['xyz'][...,2] = field[start:stop]
                data['uv'][...,0] = u
                data['uv'][...,1] = 1-rows[:,None]/(h-1)
                data['rgb'] = rgb[start:stop] if rgb is not None else 180
                stream.write(data.tobytes())
            for start in range(0,h-1,chunk_rows):
                rows = np.arange(start,min(h-1,start+chunk_rows),dtype=np.int32)
                a = (rows[:,None]*w+np.arange(w-1,dtype=np.int32)).ravel()
                data = np.empty(2*len(a),FACE)
                data['count'] = 3
                data['indices'][::2] = np.column_stack((a,a+w,a+1))
                data['indices'][1::2] = np.column_stack((a+1,a+w,a+w+1))
                stream.write(data.tobytes())
        os.replace(temporary,path)
    finally:
        if temporary is not None and temporary.exists(): temporary.unlink()
    return dict(file=path.name,grid_size=[w,h],vertices=vertices,triangles=faces,
                span=list(span),units=units,vertex_bytes=VERTEX.itemsize,face_bytes=FACE.itemsize,
                file_bytes=path.stat().st_size,source_height_dtype=str(field.dtype),stored_height_dtype='float32',
                resampled=False,smoothing=False,coordinates='X right, Y up, Z source height; UV origin bottom left',
                color='Original sensor RGB per vertex, includes illumination; use gray material to inspect geometry',
                surface='Open height surface, not a watertight solid')


def export_capture(source, destination, *, full_sensor=False, reconstruct_rgb=False, maps=True):
    from .native_gel import cell_roi, native_fields
    source, destination = Path(source),Path(destination)
    if destination.exists(): raise FileExistsError('Choose a new export folder')
    metadata_path = source/'capture.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf8')) if metadata_path.exists() else {}
    bgr = cv2.imread(str(source/'rgb.png'))
    if bgr is None: raise ValueError(f'Missing original RGB: {source}/rgb.png')
    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    method = 'Original geometry.npz floating-point depth, no reintegration'
    if reconstruct_rgb:
        blank = cv2.imread(str(source/'untouched.png'))
        if blank is None or blank.shape != bgr.shape:
            raise ValueError('Native reconstruction requires a matching untouched.png reference')
        settings = json.loads(metadata.get('calibration','{}'))
        regularization = settings.get('lambda',.0005)
        if not np.isfinite(regularization) or regularization < 0:
            raise ValueError('Reconstruction regularization must be finite and nonnegative')
        depth,normals = native_fields(rgb,cv2.cvtColor(blank,cv2.COLOR_BGR2RGB),WEIGHTS,regularization)
        method = 'Native RGB and untouched reference -> nnmini slopes -> full-resolution integration'
        # native_fields uses this fixed ROI to define its solver-unit scale.
        metadata['cell_roi_xywh'] = cell_roi(depth.shape)
        metadata['depth_units'] = 'relative solver units on 320x240 cell scale'
    else:
        with np.load(source/'geometry.npz') as data: depth = data['depth']
    if depth.shape != rgb.shape[:2]:
        raise ValueError('Saved depth is lower resolution than RGB; rerun with --reconstruct-rgb and a matching blank')
    h,w = depth.shape
    roi = metadata.get('cell_roi_xywh',[0,0,w,h])
    x,y,rw,rh = roi
    if min(rw,rh)<2 or min(x,y)<0 or x+rw>w or y+rh>h: raise ValueError('Invalid capture ROI')
    step = [320/rw,240/rh] if 'cell_roi_xywh' in metadata else [1.,1.]
    area = [0,0,w,h] if full_sensor else roi
    ax,ay,aw,ah = area
    field = depth[ay:ay+ah,ax:ax+aw]
    color = rgb[ay:ay+ah,ax:ax+aw]
    span = [(aw-1)*step[0],(ah-1)*step[1]]
    units = metadata.get('depth_units','relative solver units; not calibrated millimetres')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.mesh-export-') as tmp:
        stage = Path(tmp)/'export'; stage.mkdir()
        result = write_height_ply(stage/'mesh-native.ply',field,span=span,rgb=color,units=units)
        result.update(source=str(source.resolve()),source_pixels=[w,h],source_roi=area,method=method,
                      blank_reference=metadata.get('blank_reference_id'),calibration=metadata.get('calibration'),
                      note='Pixel density does not establish optical accuracy or recover occluded surface')
        if reconstruct_rgb:
            np.savez_compressed(stage/'geometry-native.npz',depth=depth,normals=normals)
        if maps:
            export_maps(field,stage/'maps-3000x2000',span=span,units=units,source=method)
            result['maps'] = 'maps-3000x2000/maps.json'
        (stage/'mesh.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        stage.rename(destination)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--full-sensor',action='store_true',help='Include all native samples, including outside the contact ROI')
    parser.add_argument('--reconstruct-rgb',action='store_true')
    parser.add_argument('--batch',action='store_true')
    parser.add_argument('--no-maps',action='store_true')
    args = parser.parse_args()
    sources = sorted(p.parent for p in args.source.glob('*/capture.json')) if args.batch else [args.source]
    if not sources: parser.error('No captures found')
    for source in sources:
        out = args.output/source.name if args.batch else args.output
        result = export_capture(source,out,full_sensor=args.full_sensor,reconstruct_rgb=args.reconstruct_rgb,maps=not args.no_maps)
        print(json.dumps(dict(folder=str(out),grid=result['grid_size'],vertices=result['vertices'],triangles=result['triangles'])),flush=True)


if __name__ == '__main__': main()
