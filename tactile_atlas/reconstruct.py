"""Offline grid reconstruction. Run python -m tactile_atlas.reconstruct --help."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .relief_mesh import height_mesh, pooled, relief_view, texture_mesh

from .model_grid import GRID
from .scan_texture import scan_products
from .stitch_diagram import write_stitch_diagram
from .wrinkle_matrix import write_matrix
from .wrinkles import process as process_wrinkles
from .native_gel import cell_view

# Machine X increases toward the top of the image, Y toward the left.
PPM = 12
WIDTH = round(GRID.max_y * PPM)
HEIGHT = round(GRID.max_x * PPM)
TW = round(GRID.cell_height * PPM)
TH = round(GRID.cell_width * PPM)


def write_image(path, data):
    if not cv2.imwrite(str(path), data):
        raise OSError(f'Could not write {path}')


def read_tiles(source, out, relief_scale):
    archive = out/'captures'
    for name in ('gelsight','normal','depth','geometry','metadata'):
        (archive/name).mkdir(parents=True)
    chosen = {}
    entries = []
    for manifest in sorted(source.glob('*/capture.json')):
        record = json.loads(manifest.read_text(encoding='utf8'))
        i,j = record['cell']
        if not (0 <= i < GRID.columns and 0 <= j < GRID.rows):
            raise ValueError(f'Invalid cell in {manifest}')
        stem = f'x{i:02d}_y{j:02d}_{manifest.parent.name}'
        for name, original in [('gelsight','rgb.png'),('normal','normals.png'),('depth','depth.png'),
                               ('geometry','geometry.npz'),('metadata','capture.json')]:
            shutil.copy2(manifest.parent/original, archive/name/(stem+Path(original).suffix))
        if (manifest.parent/'untouched.png').is_file():
            (archive/'untouched').mkdir(exist_ok=True)
            shutil.copy2(manifest.parent/'untouched.png',archive/'untouched'/(stem+'.png'))
        entries.append(dict(id=stem,cell=[i,j],position=record['position']))
        chosen[i,j] = stem,record,manifest.parent
    if not entries:
        raise ValueError(f'No grid captures in {source}')
    (archive/'index.json').write_text(json.dumps(entries,indent=2))
    tiles = []
    sift = cv2.SIFT_create(nfeatures=900,contrastThreshold=.01)
    for cell,(stem,record,capture_folder) in sorted(chosen.items()):
        image = cv2.imread(str(archive/'gelsight'/(stem+'.png')))
        with np.load(archive/'geometry'/(stem+'.npz')) as data:
            depth = np.asarray(data['depth'],np.float32)
            normals = np.asarray(data['normals'],np.float32)
        if image is None or image.shape[:2] != depth.shape or normals.shape != (*depth.shape,3):
            raise ValueError(f'Inconsistent capture dimensions in {stem}')
        if not np.isfinite(depth).all() or not np.isfinite(normals).all():
            raise ValueError(f'Nonfinite geometry in {stem}')
        image,depth,normals = (cell_view(field,record) for field in (image,depth,normals))
        channels = stitch_features(image,depth,normals,sift)
        # The native solver uses the legacy 320x240 cell as its height unit.
        # Keep the full fields in the archive and fuse with normals at that scale.
        if 'cell_roi_xywh' in record:
            depth = cv2.resize(depth,(320,240),interpolation=cv2.INTER_AREA)
            normals = unit(cv2.resize(normals,(320,240),interpolation=cv2.INTER_AREA))
            image = cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA)
        relief = fuse_depth(depth,normals)*relief_scale
        resize = lambda img: cv2.resize(img,(TW,TH),interpolation=cv2.INTER_AREA)
        rgb = resize(image)
        normal = resize(normals)
        # The tangent map uses U right, V up. The saved gradient uses image rows down.
        normal[:,:,1] *= -1
        normal = unit(normal)
        x,y,_ = record['position']
        origin = np.array([(GRID.max_y-y)*PPM-TW/2,(GRID.max_x-x)*PPM-TH/2])
        tiles.append(dict(cell=cell,id=stem,capture_folder=capture_folder,origin=origin,rgb=rgb,normal=normal,
                          depth=resize(depth),relief=resize(relief),channels=channels))
    return tiles, len(entries)


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)


def stitch_features(bgr, depth, normals, sift):
    h,w = depth.shape
    if w > 960:
        size = (960,round(h*960/w))
        bgr,depth,normals = (cv2.resize(field,size,interpolation=cv2.INTER_AREA)
                             for field in (bgr,depth,normals))
    def contrast(field):
        lo, hi = np.percentile(field,[1,99])
        if hi-lo < 1e-6:
            return np.zeros(field.shape,np.uint8)
        return np.clip((field-lo)*(255/(hi-lo)),0,255).astype(np.uint8)

    channels = {}
    # Directional shading preserves the signs of the tangent normal components.
    fields = dict(rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),
                  depth=contrast(depth),normal=contrast(.73*normals[:,:,0]+.53*normals[:,:,1]))
    for name, gray in fields.items():
        h,w = gray.shape
        features,desc = sift.detectAndCompute(cv2.createCLAHE(2,(6,6)).apply(gray),None)
        points = np.array([k.pt for k in features],float).reshape(-1,2)*[TW/w,TH/h]
        channels[name] = dict(points=points,desc=desc)
    return channels


def fuse_depth(depth, normals):
    """Screened least squares with free boundaries and forward differences."""
    h,w = depth.shape
    slope = -normals[:,:,:2]/np.maximum(normals[:,:,2:3],.03)
    gx = (slope[:,:-1,0]+slope[:,1:,0])*.5
    gy = (slope[:-1,:,1]+slope[1:,:,1])*.5
    anchor = .12
    rhs = anchor*depth.copy()
    rhs[:,:-1] -= gx
    rhs[:,1:] += gx
    rhs[:-1] -= gy
    rhs[1:] += gy
    eigen = (anchor + 2-2*np.cos(np.pi*np.arange(w)/w)
             + (2-2*np.cos(np.pi*np.arange(h)/h))[:,None])
    return cv2.idct(cv2.dct(rhs)/eigen.astype(np.float32))


def match_neighbors(a,b, *, use_position=True):
    if a['desc'] is None or b['desc'] is None or min(len(a['desc']),len(b['desc']))<2:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def ratios(left,right):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(left,right,k=2)
                if m.distance < .75*n.distance}
    forward = ratios(a['desc'],b['desc'])
    backward = ratios(b['desc'],a['desc'])
    pairs = [(i,j) for i,j in forward.items() if backward.get(j)==i]
    if len(pairs)<5:
        return None
    pa = a['points'][[i for i,j in pairs]]
    pb = b['points'][[j for i,j in pairs]]
    vectors = pa-pb
    # Only edge-to-edge matches within 22% of the machine pitch are admissible.
    plausible = np.ones(len(vectors), dtype=bool)
    if use_position:
        expected = b['origin']-a['origin']
        plausible = (np.abs(vectors-expected)<np.array([TW,TH])*.22).all(axis=1)
    votes = vectors[plausible]
    if len(votes)<5:
        return None
    residual = np.linalg.norm(votes[:,None]-votes[None,:],axis=2)
    consensus = residual[(residual<2.5).sum(axis=1).argmax()]<2.5
    if consensus.sum()<5 or consensus.mean()<.55:
        return None
    inliers = pa[plausible][consensus]
    if len(np.unique(np.round(inliers),axis=0))<5 or np.ptp(inliers,axis=0).max()<min(TW,TH)*.18:
        return None
    return np.median(votes[consensus],axis=0),int(consensus.sum())


def neighbor_pairs(cells):
    for x,y in sorted(cells):
        for neighbor in ((x,y+1),(x+1,y-1),(x+1,y),(x+1,y+1)):
            if neighbor in cells:
                yield (x,y),neighbor


def registration_evidence(a,b):
    votes = {}
    for name in a['channels']:
        match = match_neighbors(dict(origin=a['origin'],**a['channels'][name]),
                                dict(origin=b['origin'],**b['channels'][name]))
        if match is not None:
            votes[name] = match
    entry = dict(a=a['cell'],b=b['cell'],method='machine coordinates',inliers=0,
                 channel_inliers={name:votes[name][1] if name in votes else 0 for name in a['channels']})
    shifts = np.array([v[0] for v in votes.values()])
    if votes and np.max(np.linalg.norm(shifts[:,None]-shifts[None,:],axis=2)) <= 2.5:
        entry.update(method='feature translation',inliers=max(v[1] for v in votes.values()),
                     used_channels=list(votes),vector_px=np.median(shifts,axis=0).tolist())
    elif votes:
        entry['reason'] = 'Channel translations disagree'
    return entry


def register(tiles):
    ids = {t['cell']:i for i,t in enumerate(tiles)}
    n = len(tiles)
    rows = list(.5*np.eye(n))
    rhs = [np.zeros(2) for _ in tiles]
    audit = []
    for first, second in neighbor_pairs(ids):
        i,j = ids[first],ids[second]
        a,b = tiles[i],tiles[j]
        entry = registration_evidence(a,b)
        if entry['inliers']:
            row = np.zeros(n)
            row[[i,j]] = [-1,1]
            rows.append(row)
            rhs.append(entry['vector_px']-(b['origin']-a['origin']))
        audit.append(entry)
    offsets = np.linalg.lstsq(rows,rhs,rcond=None)[0]
    for t,off in zip(tiles,offsets):
        t['placed'] = np.rint(t['origin']+off).astype(int)
    return audit


def fill_gaps(values, mask, sigma_mm=3.0):
    sigma = sigma_mm*PPM
    weight = cv2.GaussianBlur(mask.astype(np.float32),(0,0),sigma)
    distance = cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)
    extended = cv2.GaussianBlur(values*mask,(0,0),sigma)/np.maximum(weight,1e-6)
    return np.where(mask,values,extended*np.exp(-.5*(distance/sigma)**2)).astype(np.float32)


def mosaic(tiles):
    # BGR, native tangent normal, depth, fused relief; all use identical registration.
    acc = np.zeros((HEIGHT,WIDTH,8),np.float32)
    weights = np.zeros(acc.shape[:2],np.float32)
    yy,xx = np.indices((TH,TW))
    feather = np.minimum.reduce([xx+1,TW-xx,yy+1,TH-yy]).clip(1,14).astype(np.float32)
    for t in tiles:
        left,top = t['placed']
        x0,x1 = max(0,left),min(WIDTH,left+TW)
        y0,y1 = max(0,top),min(HEIGHT,top+TH)
        if x0>=x1 or y0>=y1:
            raise ValueError(f"Capture outside workspace: {t['id']}")
        sl = np.s_[y0-top:y1-top,x0-left:x1-left]
        data = np.dstack((t['rgb'],t['normal'],t['depth'],t['relief']))
        acc[y0:y1,x0:x1] += data[sl]*feather[sl][:,:,None]
        weights[y0:y1,x0:x1] += feather[sl]
    mask = weights>0
    acc /= np.maximum(weights,1e-8)[:,:,None]
    relief = fill_gaps(acc[:,:,7],mask)
    gy,gx = np.gradient(relief,1/PPM)
    synthetic = unit(np.stack([-gx,gy,np.ones_like(gx)],axis=-1))
    normals = np.where(mask[:,:,None],unit(acc[:,:,3:6]),synthetic)
    return acc[:,:,:3].clip(0,255).astype(np.uint8), normals, acc[:,:,6], relief, mask


def overview(out, observed, total):
    panels = [('GelSight RGB','gelsight-panorama.png'),('Tactile normals','normal-panorama.png'),
              ('Relative depth','depth-panorama.png'),('Measured coverage','coverage.png')]
    board = Image.new('RGB',(1200,700),'#232323')
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=20)
    draw.text((16,10),f'{observed} / {total} cells   |   225 x 110 mm   |   origin at lower right',
              fill='white',font=font)
    for k,(label,file) in enumerate(panels):
        x,y = 15+(k%2)*597,54+(k//2)*316
        draw.text((x,y),label,fill='white',font=font)
        with Image.open(out/file) as image:
            image.thumbnail((568,278),Image.Resampling.LANCZOS)
            board.paste(image,(x,y+30))
    board.save(out/'panorama-overview.png')


def write_products(source, out, model, up, scale, texture, touchnet=None):
    from .mesh_export import export_capture
    tiles,total = read_tiles(source,out,scale)
    audit = register(tiles)
    rgb,normals,depth,relief,mask = mosaic(tiles)
    normal_rgb = np.rint((normals.clip(-1,1)+1)*127.5).astype(np.uint8)
    color_image = Image.fromarray(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB))
    normal_image = Image.fromarray(normal_rgb)
    color_image.save(out/'gelsight-panorama.png')
    normal_image.save(out/'normal-panorama.png')
    lo,hi = np.percentile(depth[mask],[1,99])
    scaled = ((depth-lo)*255/max(hi-lo,1e-6)).clip(0,255).astype(np.uint8)
    preview = cv2.applyColorMap(scaled,cv2.COLORMAP_TURBO)
    preview[~mask] = 0
    write_image(out/'depth-panorama.png',preview)
    write_image(out/'coverage.png',mask.astype(np.uint8)*255)
    overview(out,len(tiles),GRID.rows*GRID.columns)
    np.savez_compressed(out/'panorama-fields.npz',depth_solver=np.where(mask,depth,np.nan),
                        relief_mm=relief,normal_uv=normals,observed=mask)
    (out/'cells').mkdir()
    native_meshes = []
    for t in tiles:
        native = export_capture(t['capture_folder'],out/'native-cells'/t['id'],maps=False)
        native_meshes.append(dict(capture=t['id'],file=f"native-cells/{t['id']}/mesh-native.ply",
                                 grid=native['grid_size'],vertices=native['vertices'],triangles=native['triangles']))
        x,y = t['placed']
        mesh = height_mesh(pooled(t['relief'],57,41),GRID.max_x-y/PPM,GRID.max_y-x/PPM,
                           GRID.cell_width,GRID.cell_height,True)
        mesh.export(out/'cells'/(t['id']+'.stl'))
    surface = pooled(relief,901,441)
    height_mesh(surface,solid=True).export(out/'depth-normal-only.stl')
    mesh = height_mesh(surface)
    uv = np.column_stack((1-mesh.vertices[:,1]/225,mesh.vertices[:,0]/110))
    texture_mesh(mesh,uv,color_image,normal_image).export(out/'stitched-tactile.glb')
    relief_view(surface,color_image,normal_image,out/'stitched-tactile-view.png')
    details = {}
    if model:
        details = scan_products(model,up,texture,out,surface,relief,mask,normal_image)
    report = dict(captures=total,unique_cells=len(tiles),grid=[GRID.columns,GRID.rows],pixels_per_mm=PPM,
                  solver_unit_mm=scale,depth_color_range=[float(lo),float(hi)],neighbors=audit,
                  placement=[dict(cell=t['cell'],capture=t['id'],top_left_px=t['placed'].tolist()) for t in tiles],
                  model=details,native_meshes=native_meshes,
                  mesh_quality='native-cells preserve original depth samples; stitched GLB/STL and cells/*.stl are reduced illustrative previews')
    (out/'reconstruction.json').write_text(json.dumps(report,indent=2))
    matrix_folder,_ = write_matrix(out,report)
    write_stitch_diagram(out,report,matrix_folder=matrix_folder.name)
    process_wrinkles(out,report)
    if touchnet:
        process_wrinkles(out,report,touchnet)
        from .gsmini_comparison import write_comparison
        write_comparison(matrix_folder)
    print(f"{total} captures, {len(tiles)} cells, {sum(e['inliers']>0 for e in audit)}/{len(audit)} matched neighbor pairs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='artframe or simulator folder containing capture directories')
    p.add_argument('output',type=Path,help='new output folder')
    p.add_argument('--model',type=Path)
    p.add_argument('--texture',type=Path,help='override scan diffuse texture path')
    p.add_argument('--touchnet',type=Path,help='GS Mini TouchNet ONNX for a separate CNN wrinkle analysis')
    p.add_argument('--up',choices=['auto','x','y','z','-x','-y','-z'],default='auto')
    p.add_argument('--mm-per-solver-unit',type=float,default=14/320,
                   help='illustrative depth scale; set from a physical calibration')
    args = p.parse_args()
    if args.output.exists() or not np.isfinite(args.mm_per_solver_unit) or args.mm_per_solver_unit<=0:
        p.error('Use a new output folder and a positive finite scale')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        products = Path(tmp)/'products'
        products.mkdir()
        write_products(args.source,products,args.model,args.up,args.mm_per_solver_unit,args.texture,args.touchnet)
        products.rename(args.output)


if __name__=='__main__':
    main()

