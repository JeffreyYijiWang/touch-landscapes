"""Persistent local mesh updates: python -m tactile_atlas.incremental SOURCE OUTPUT.

The scene is a standard glTF with independently cached mesh sections. Old cell
placements stay fixed; a global re-registration is a separate full reconstruction.
Depth is an illustrative relative relief, not measured wrinkle depth in mm.
"""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image
import trimesh

from .native_gel import cell_view
from .glb_bundle import export_glb
from .reconstruct import (GRID, PPM, WIDTH, HEIGHT, TW, TH, fuse_depth,
                          stitch_features, registration_evidence, unit)
from .relief_mesh import height_mesh, texture_mesh
from .wrinkle_edges import Thresholds, crease_edges

VERSION = 1
CHUNK = 168
HALO = 36
SCALE = 14/320


def atomic_json(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf8',
                                     suffix='.tmp', delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        temporary = Path(stream.name)
    temporary.replace(path)


@contextmanager
def locked(output):
    path = output/'.update.lock'
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Mesh update already running (lock: {path}). If a prior process crashed, close it before removing the lock.')
    try:
        os.write(descriptor,str(os.getpid()).encode())
        os.close(descriptor)
        yield
    finally:
        path.unlink(missing_ok=True)


def digest_files(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        if not path.exists():
            digest.update(b'absent')
            continue
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                digest.update(block)
    return digest.hexdigest()


def key_for(cell):
    return f'x{cell[0]:02d}_y{cell[1]:02d}'


def discover(source):
    result = {}
    for path in sorted(source.glob('*/capture.json')):
        metadata = json.loads(path.read_text(encoding='utf8'))
        cell = metadata['cell']
        if len(cell)!=2 or any(not isinstance(c,int) for c in cell) or not (0<=cell[0]<GRID.columns and 0<=cell[1]<GRID.rows):
            raise ValueError(f'Invalid grid cell in {path}')
        result[key_for(cell)] = (path.parent,metadata)
    return result


def prepare_cell(folder, metadata, output, fingerprint, scale, thresholds):
    rgb = cv2.imread(str(folder/'rgb.png'))
    if rgb is None:
        raise ValueError(f'Cannot read RGB in {folder}')
    with np.load(folder/'geometry.npz',allow_pickle=False) as geometry:
        depth, normals = geometry['depth'], geometry['normals']
        if depth.shape!=rgb.shape[:2] or normals.shape!=rgb.shape or not np.isfinite(depth).all() or not np.isfinite(normals).all():
            raise ValueError(f'Invalid geometry in {folder}')
        # Native files remain intact. Local mesh/evidence processing has a bounded
        # working resolution, independent of acquisition/export resolution.
        resize = lambda value: cv2.resize(cell_view(value,metadata),(320,240),interpolation=cv2.INTER_AREA)
        rgb,depth,normals = resize(rgb),resize(depth),unit(resize(normals))
        blank = resize(geometry['untouched_rgb']) if 'untouched_rgb' in geometry else None
    fields = stitch_features(rgb,depth,normals,cv2.SIFT_create(nfeatures=900,contrastThreshold=.01))
    mask,_,channels = crease_edges(rgb[:,:,::-1],depth,normals,blank,14.,10.,thresholds)
    overlay = rgb.copy()
    overlay[channels['rgb'] | channels['normal'] | channels['depth']] = [60,190,255]
    overlay[mask] = [80,65,255]
    cache = output/'cells'/fingerprint
    cache.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(cache/'wrinkles.png'),overlay):
        raise OSError('Cannot write wrinkle overlay')
    small = lambda v:cv2.resize(v,(TW,TH),interpolation=cv2.INTER_AREA)
    normal = small(normals)
    normal[:,:,1] *= -1
    arrays = dict(rgb=small(rgb),normal=unit(normal),depth=small(depth),
                  relief=small(fuse_depth(depth,normals)*scale))
    for name, channel in fields.items():
        arrays[name+'_points'] = channel['points']
        arrays[name+'_desc'] = channel['desc'] if channel['desc'] is not None else np.empty((0,128),np.float32)
    np.savez_compressed(cache/'fields.npz',**arrays)
    cell = metadata['cell']
    x = GRID.origin_x+cell[0]*GRID.cell_width
    y = GRID.origin_y+cell[1]*GRID.cell_height
    origin = [(GRID.max_y-y)*PPM-TW/2,(GRID.max_x-x)*PPM-TH/2]
    return dict(cell=cell, fingerprint=fingerprint,source=str(folder.resolve()),
                cache=str(cache.relative_to(output)).replace('\\','/'),origin=origin,placed=origin,
                acquisition_mode=metadata.get('acquisition_mode','legacy'),
                width=TW,height=TH)


def load_tile(output, record):
    with np.load(output/record['cache']/'fields.npz',allow_pickle=False) as values:
        tile = {k:values[k] for k in ('rgb','normal','depth','relief')}
        channels = {}
        for name in ('rgb','depth','normal'):
            descriptors = values[name+'_desc']
            channels[name] = dict(points=values[name+'_points'],desc=descriptors if len(descriptors) else None)
    tile.update(cell=tuple(record['cell']),id=key_for(record['cell']),channels=channels,
                origin=np.array(record['origin']),placed=np.array(record['placed']))
    return tile


def adjacent(a,b):
    return a!=b and max(abs(x-y) for x,y in zip(a,b))<=1


def intersects(bounds, record, margin=0):
    x,y = record['placed']
    left,top,right,bottom = bounds
    return x+TW+margin>=left and x-margin<=right and y+TH+margin>=top and y-margin<=bottom


def patch_fields(bounds, records, output, loaded):
    left,top,right,bottom = bounds
    # Shared world sample coordinates plus a finite halo give identical seam
    # samples/normals to neighboring sections; no full panorama is regenerated.
    x0,y0,x1,y1 = left-HALO-1,top-HALO-1,right+HALO+1,bottom+HALO+1
    yy,xx = np.mgrid[y0:y1+1,x0:x1+1].astype(np.float32)
    total = np.zeros((*xx.shape,7),np.float32)
    weights = np.zeros(xx.shape,np.float32)
    for key,record in records.items():
        if not intersects((x0,y0,x1,y1),record):
            continue
        if key not in loaded:
            loaded[key] = load_tile(output,record)
        tile = loaded[key]
        x,y = record['placed']
        u,v = xx-x, yy-y
        weight = np.minimum.reduce([u+1,TW-u,v+1,TH-v]).clip(0,14)
        # Outside-footprint samples must not contribute, even at a fractional edge.
        weight *= (u>=0)&(u<=TW-1)&(v>=0)&(v<=TH-1)
        data = np.dstack((tile['rgb'],tile['normal'],tile['relief']))
        sampled = cv2.remap(data,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        total += sampled*weight[:,:,None]
        weights += weight
    observed = weights>0
    values = total/np.maximum(weights,1e-8)[:,:,None]
    blur = lambda v:cv2.GaussianBlur(v,(2*HALO+1,2*HALO+1),HALO/3,borderType=cv2.BORDER_CONSTANT)
    near = blur(observed.astype(np.float32))
    distance = cv2.distanceTransform((~observed).astype(np.uint8),cv2.DIST_L2,5)
    fill = blur(values[:,:,6])/np.maximum(near,1e-8)*np.exp(-.5*(distance/(HALO/3))**2)
    height = np.where(observed,values[:,:,6],fill).astype(np.float32)
    gy,gx = np.gradient(height,1/PPM)
    synthetic = unit(np.stack([-gx,gy,np.ones_like(gx)],axis=-1))
    normals = np.where(observed[:,:,None],unit(values[:,:,3:6]),synthetic)
    crop = np.s_[HALO+1:HALO+2+bottom-top,HALO+1:HALO+2+right-left]
    geometry_normals = unit(np.stack((gy,gx,np.ones_like(gx)),axis=-1))
    return height[crop],values[:,:,:3][crop].clip(0,255).astype(np.uint8),normals[crop],observed[crop],geometry_normals[crop]


def write_chunk(output, key, bounds, records, loaded, settings_hash):
    dependencies = [(k,r['fingerprint'],r['placed']) for k,r in sorted(records.items()) if intersects(bounds,r,HALO+1)]
    token = hashlib.sha256(json.dumps([bounds,dependencies,settings_hash],sort_keys=True).encode()).hexdigest()
    directory = output/'chunks'/f'{key}-{token[:20]}'
    if not (directory/'model.gltf').is_file():
        directory.mkdir(parents=True,exist_ok=True)
        height,bgr,normals,observed,geometry_normals = patch_fields(bounds,records,output,loaded)
        left,top,right,bottom = bounds
        mesh = height_mesh(height,GRID.max_x-top/PPM,GRID.max_y-left/PPM,
                           (bottom-top)/PPM,(right-left)/PPM)
        rows,columns = np.indices(height.shape)
        uv = np.column_stack((columns.ravel()/(height.shape[1]-1),1-rows.ravel()/(height.shape[0]-1)))
        rgb = Image.fromarray(bgr[:,:,::-1])
        nmap = Image.fromarray(np.rint((normals.clip(-1,1)+1)*127.5).astype(np.uint8))
        mesh = texture_mesh(mesh,uv,rgb,nmap)
        # Include continuous geometric normals, not per-chunk boundary differences.
        # height_mesh axes reverse image row and column; Z remains upward.
        mesh.vertex_normals = geometry_normals.reshape(-1,3)
        files = trimesh.exchange.gltf.export_gltf(mesh,merge_buffers=True,include_normals=True)
        for name,data in files.items():
            if name!='model.gltf':
                (directory/name).write_bytes(data)
        (directory/'model.gltf').write_bytes(files['model.gltf'])
        rgb.save(directory/'rgb.png')
    return dict(bounds=list(bounds),file=str((directory/'model.gltf').relative_to(output)).replace('\\','/'),token=token)


def combine_gltf(output, chunks):
    """Update only a small scene manifest; existing geometry buffers remain intact."""
    names = ('buffers','bufferViews','accessors','images','samplers','textures','materials','meshes','nodes')
    scene = dict(asset=dict(version='2.0',generator='Tactile Atlas incremental'),scene=0,scenes=[dict(nodes=[])])
    scene.update({name:[] for name in names})
    for key,chunk in sorted(chunks.items()):
        path = output/chunk['file']
        part = json.loads(path.read_text())
        offset = {name:len(scene[name]) for name in names}
        for buffer in part.get('buffers',[]):
            buffer['uri'] = str((Path(chunk['file']).parent/buffer['uri'])).replace('\\','/')
        for view in part.get('bufferViews',[]):
            view['buffer'] += offset['buffers']
        for accessor in part.get('accessors',[]):
            accessor['bufferView'] += offset['bufferViews']
        for img in part.get('images',[]):
            img['bufferView'] += offset['bufferViews']
        for texture in part.get('textures',[]):
            texture['source'] += offset['images']
            if 'sampler' in texture:
                texture['sampler'] += offset['samplers']
        def texture_indices(value):
            if isinstance(value,dict):
                for name,v in value.items():
                    if name.endswith('Texture') and isinstance(v,dict) and 'index' in v:
                        v['index'] += offset['textures']
                    else:
                        texture_indices(v)
        for material in part.get('materials',[]):
            texture_indices(material)
        for mesh in part.get('meshes',[]):
            for primitive in mesh['primitives']:
                primitive['indices'] += offset['accessors']
                primitive['material'] += offset['materials']
                primitive['attributes'] = {k:v+offset['accessors'] for k,v in primitive['attributes'].items()}
        for node in part.get('nodes',[]):
            node['name'] = f'{key}-{node.get("name", "mesh")}'
            if 'mesh' in node:
                node['mesh'] += offset['meshes']
            if 'children' in node:
                node['children'] = [v+offset['nodes'] for v in node['children']]
        scene['scenes'][0]['nodes'].extend(i+offset['nodes'] for i in part['scenes'][part.get('scene',0)]['nodes'])
        for name in names:
            scene[name].extend(part.get(name,[]))
    return scene


def update(source, output, *, scale=SCALE, thresholds=Thresholds()):
    source,output = Path(source).resolve(),Path(output).resolve()
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('Relief scale must be positive and finite')
    if not source.is_dir():
        raise ValueError('Capture source folder does not exist')
    output.mkdir(parents=True,exist_ok=True)
    with locked(output):
        return _update(source,output,scale,thresholds)


def _update(source,output,scale,thresholds):
    config = dict(version=VERSION,scale=scale,thresholds=thresholds.__dict__,
                  code=digest_files([Path(__file__),Path(__file__).with_name('reconstruct.py'),
                                     Path(__file__).with_name('wrinkle_edges.py'),Path(__file__).with_name('relief_mesh.py')]))
    signature = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    manifest = output/'incremental.json'
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    if previous and previous['source']!=str(source):
        raise ValueError('This mesh cache belongs to a different capture folder')
    old = previous.get('cells',{})
    found = discover(source)
    if not found:
        raise ValueError('No saved grid cells found')
    changed,records,loaded = [],{},{}
    for key,(folder,metadata) in found.items():
        fingerprint = hashlib.sha256((signature+digest_files([folder/name for name in
                                      ('capture.json','rgb.png','geometry.npz')])).encode()).hexdigest()
        prior = old.get(key)
        if prior and prior['fingerprint']==fingerprint and (output/prior['cache']/'fields.npz').is_file():
            records[key] = copy.deepcopy(prior)
        else:
            records[key] = prepare_cell(folder,metadata,output,fingerprint,scale,thresholds)
            if prior:
                records[key]['placed'] = prior['placed']
            changed.append(key)
    removed = sorted(set(old)-set(records))
    edges = {k:v for k,v in previous.get('neighbors',{}).items()
             if not any(c in changed or c in removed for c in k.split('|'))}
    pair_count = 0
    for key in changed:
        current = records[key]
        loaded[key] = load_tile(output,current)
        candidates = []
        for other,record in sorted(records.items()):
            if not adjacent(current['cell'],record['cell']):
                continue
            pair = '|'.join(sorted((key,other)))
            if pair in edges:
                continue
            if other not in loaded:
                loaded[other] = load_tile(output,record)
            a,b = sorted((key,other))
            evidence = registration_evidence(loaded[a],loaded[b])
            edges[pair] = evidence
            pair_count += 1
            if evidence['inliers'] and key not in old and other in old and other not in changed:
                vector = np.asarray(evidence['vector_px'])*(1 if key==b else -1)
                candidates.append((np.asarray(record['placed'])+vector,evidence['inliers']))
        if candidates:
            current['placed'] = np.rint(np.average([p for p,n in candidates],axis=0,weights=[n for p,n in candidates])).astype(int).tolist()
            loaded[key]['placed'] = np.array(current['placed'])
    # Changed source/settings invalidate local patches only; existing placements
    # are deliberately fixed to avoid silently moving the whole acquired surface.
    chunks = {}
    rebuilt = []
    for y in range(0,HEIGHT,CHUNK):
        for x in range(0,WIDTH,CHUNK):
            bounds = (x,y,min(WIDTH,x+CHUNK),min(HEIGHT,y+CHUNK))
            if not any(intersects(bounds,r,HALO+1) for r in records.values()):
                continue
            key = f'{x}_{y}'
            entry = write_chunk(output,key,bounds,records,loaded,signature)
            chunks[key] = entry
            if previous.get('chunks',{}).get(key,{}).get('token')!=entry['token']:
                rebuilt.append(key)
    stats = dict(processed_cells=changed,reused_cells=sorted(set(records)-set(changed)),removed_cells=removed,
                 neighbor_pairs_processed=pair_count,mesh_chunks_rebuilt=rebuilt,total_cells=len(records),total_chunks=len(chunks))
    result = dict(source=str(source),settings=config,cells=records,neighbors=edges,chunks=chunks,last_update=stats,
                  scene='surface.gltf',depth_units='Illustrative relative relief; no metric wrinkle-depth claim',
                  registration='Existing placements fixed; new cells use verified immediate-neighbor evidence or nominal grid position')
    if changed or removed or rebuilt or not (output/'surface.gltf').exists():
        atomic_json(output/'surface.gltf',combine_gltf(output,chunks))
    # Bundle existing buffers only; no extra reconstruction or texture resampling.
    # Commit the signature after export so a failed export is retried next run.
    upload_signature = digest_files([output/'surface.gltf', Path(__file__).with_name('glb_bundle.py')])
    stats['upload_mesh'] = 'surface-upload.glb'
    stats['upload_updated'] = (previous.get('upload_signature') != upload_signature
                               or not (output/'surface-upload.glb').is_file())
    if stats['upload_updated']:
        export_glb(output/'surface.gltf', output/'surface-upload.glb')
    result.update(upload_mesh='surface-upload.glb', upload_signature=upload_signature)
    if result != previous:
        atomic_json(manifest,result)
    atomic_json(output/'last-update.json',stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    result = update(args.source,args.output)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
