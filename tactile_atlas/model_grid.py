"""Offline model or grayscale height image to ArtFrame height plan and contour atlas."""
import argparse
import csv
import json
from pathlib import Path

import assimp_py as assimp
import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.collections import PolyCollection
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .motion import Settings

GRID = Settings().full_grid()
LEVELS = np.arange(0, 61, 5)
IMAGE_TYPES = {'.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp'}


def snap_to_y(xy, footprint):
    """Fit an oriented box in original XY units, then center its long axis on X55."""
    origin = footprint.mean(axis=0)
    points = (footprint-origin).astype(np.float32)
    rect = cv2.minAreaRect(points)
    corners = cv2.boxPoints(rect).astype(float)
    edges = np.diff(corners[:3],axis=0)
    lengths = np.linalg.norm(edges,axis=1)
    if min(lengths) <= 0:
        raise ValueError('Model needs a two-dimensional footprint')
    # Square footprints have two equivalent long axes. Prefer the one nearest Y.
    if np.isclose(lengths[0],lengths[1],rtol=1e-5):
        direction = edges[np.argmax(np.abs(edges[:,1])/lengths)]
    else:
        direction = edges[np.argmax(lengths)]
    yaw = (np.arctan2(direction[0],direction[1])+np.pi/2)%np.pi-np.pi/2
    c,s = np.cos(yaw),np.sin(yaw)
    rotation = np.array([[c,s],[-s,c]])
    centered = (xy - (origin+rect[0])) @ rotation
    half_width = np.abs(centered[:,0]).max()
    height = np.ptp(centered[:,1])
    if half_width <= 0 or height <= 0:
        raise ValueError('Invalid aligned footprint')
    result = np.column_stack((55+55*centered[:,0]/half_width,
                              (centered[:,1]-centered[:,1].min())*225/height))
    return result,dict(method='minimum-area footprint rectangle',yaw_correction_deg=float(np.degrees(yaw)),
                       centerline_x_mm=55.0)


def load_surface(path, up='auto', *, alignment=None, texture_data=None):
    foreground = None
    if path.suffix.lower() in IMAGE_TYPES:
        data = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_UNCHANGED)
        if data is None:
            raise ValueError('Unreadable height image')
        if data.ndim == 3:
            data = cv2.cvtColor(data,cv2.COLOR_BGR2GRAY)
        if max(data.shape)>220:
            scale = 220/max(data.shape)
            data = cv2.resize(data,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        h,w = data.shape
        y,x = np.mgrid[0:h,0:w]
        vertices = np.column_stack([x.ravel(),(h-1-y).ravel(),data.ravel()])
        a = (y*w+x)[:-1,:-1].ravel()
        faces = np.vstack([np.column_stack([a,a+1,a+w]),np.column_stack([a+1,a+w+1,a+w])])
        axes = [0,1,2]
        # Use the raised shape inside a height image, including when its canvas
        # is already axis-aligned. Keep all pixels in the exported geometry.
        foreground = vertices[:,2] > data.min()
    else:
        scene = assimp.import_file(str(path),assimp.Process_Triangulate|assimp.Process_PreTransformVertices|
                                   assimp.Process_JoinIdenticalVertices|assimp.Process_SortByPType)
        chunks, indices, count = [], [], 0
        for mesh in scene.meshes:
            idx = np.asarray(mesh.indices,dtype=np.int64)
            if idx.size != mesh.num_faces*3:
                continue
            verts = np.asarray(mesh.vertices,dtype=float).reshape(-1,3)
            chunks.append(verts)
            indices.append(idx.reshape(-1,3)+count)
            if texture_data is not None:
                uv = (np.asarray(mesh.texcoords[0]).reshape(len(verts),-1)[:,:2].copy()
                      if mesh.texcoords else np.full((len(verts),2),np.nan))
                texture_data.setdefault('uv',[]).append(uv)
                material = scene.materials[mesh.material_index]
                filename = material.get('TEXTURE_BASE') or next(iter(material.get('TEXTURES',{}).get(1,[])),None)
                texture_data.setdefault('materials',[]).append((mesh.num_faces,filename))
            count += len(verts)
        if not indices:
            raise ValueError('Model contains no triangles')
        vertices,faces = np.vstack(chunks),np.vstack(indices)
        spans = np.ptp(vertices, axis=0)
        vertical = int(spans.argmin()) if up=='auto' else 'xyz'.index(up[-1])
        axes = sorted((i for i in range(3) if i!=vertical),key=lambda i:spans[i])+[vertical]
    mapped = vertices[:,axes].astype(float)
    if up.startswith('-'):
        mapped[:,2] *= -1
    if not np.isfinite(mapped).all():
        raise ValueError('Nonfinite model coordinates')
    footprint = mapped[:,:2]
    if foreground is not None and foreground.any():
        raised = footprint[foreground]
        if len(raised)>=3 and np.linalg.matrix_rank(raised-raised[0])==2:
            footprint = raised
    use_foreground = foreground is not None and len(footprint)!=len(mapped)
    mapped[:,:2], details = snap_to_y(mapped[:,:2],footprint)
    # Independent X/Y scale factors can change which hull edge defines the
    # tightest box. Recheck the orientation in final machine millimeters.
    corrections = []
    for _ in range(4):
        xy = mapped[:,:2]
        adjusted, residual = snap_to_y(xy,xy[foreground] if use_foreground else xy)
        angle = residual['yaw_correction_deg']
        if abs(angle)<.001:
            break
        mapped[:,:2] = adjusted
        corrections.append(angle)
    details['machine_space_refinements_deg'] = corrections
    if alignment is not None:
        alignment.update(details)
    mapped[:,2] -= mapped[:,2].min()
    z_span = mapped[:,2].max()
    if z_span:
        mapped[:,2] *= 60/z_span
    return np.clip(mapped,0,[110,225,60]),faces,axes


def clip(poly, axis, bound, sign):
    result = []
    if len(poly):
        prev = poly[-1]
        for point in poly:
            a,b = sign*(prev[axis]-bound),sign*(point[axis]-bound)
            if (a<0) != (b<0):
                result.append(prev+(point-prev)*(a/(a-b)))
            if b>=0:
                result.append(point)
            prev = point
    return result


def sample_surface(vertices, faces):
    # Display field sampled at 0.5 mm. Machine targets use exact triangle/footprint
    # intersections, so a narrow peak between pixels is still included.
    field = np.full((451,221),np.nan)
    heights = {}
    for tri in vertices[faces]:
        low,high = tri.min(axis=0),tri.max(axis=0)
        a,b,c = tri
        u,v = b-a,c-a
        det = u[0]*v[1]-u[1]*v[0]
        if abs(det)>1e-12:
            x0,y0 = np.ceil(low[:2]*2).astype(int)
            x1,y1 = np.floor(high[:2]*2).astype(int)
            yy,xx = np.ogrid[y0:y1+1,x0:x1+1]
            dx,dy = xx/2-a[0],yy/2-a[1]
            s,t = (dx*v[1]-dy*v[0])/det,(dy*u[0]-dx*u[1])/det
            z = np.where((s>=-1e-8)&(t>=-1e-8)&(s+t<=1+1e-8),a[2]+s*u[2]+t*v[2],np.nan)
            patch = field[y0:y1+1,x0:x1+1]
            np.fmax(patch,z,out=patch)
        for i in range(int(low[0]//10), min(10,int(high[0]//10))+1):
            for j in range(int(low[1]//14), min(15,int(high[1]//14))+1):
                poly = tri
                for axis,bound,sign in ((0,i*10,1),(0,(i+1)*10,-1),(1,j*14,1),(1,(j+1)*14,-1)):
                    poly = clip(poly,axis,bound,sign)
                if len(poly):
                    heights[i,j] = max(heights.get((i,j),0),max(p[2] for p in poly))
    return field,heights


def export(path, directory, up='auto'):
    path,directory = Path(path),Path(directory)
    alignment = {}
    vertices,faces,axes = load_surface(path,up,alignment=alignment)
    field,heights = sample_surface(vertices,faces)
    directory.mkdir(parents=True,exist_ok=True)
    cells = [dict(i=i,j=j,x=x,y=y,z=round(float(heights.get((i,j),60)),4),covered=(i,j) in heights)
             for j,i,x,y in GRID.grid()]
    with (directory/'cells.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=cells[0].keys())
        writer.writeheader()
        writer.writerows(cells)
    with (directory/'normalized.obj').open('w') as f:
        np.savetxt(f,vertices,fmt='v %.6f %.6f %.6f')
        np.savetxt(f,faces+1,fmt='f %d %d %d')
    np.save(directory/'height_mm.npy',field)
    cmap = colormaps['viridis']
    levels_dir = directory/'levels'
    levels_dir.mkdir(exist_ok=True)
    for bottom,top in zip(LEVELS,LEVELS[1:]):
        mask = (field>=bottom)&((field<top) if top<60 else (field<=60.00001))
        rgba = np.zeros((*field.shape,4),np.uint8)
        rgba[mask] = (np.array(cmap((bottom+2.5)/60))*255).astype(np.uint8)
        cv2.imwrite(str(levels_dir/f'{bottom:02d}-{top:02d}mm.png'),cv2.cvtColor(rgba[::-1],cv2.COLOR_RGBA2BGRA))
    x,y = np.arange(221)/2,np.arange(451)/2
    for banded in (False,True):
        norm = BoundaryNorm(LEVELS,cmap.N,clip=True) if banded else Normalize(0,60)
        fig = Figure(figsize=(14,9),layout='constrained')
        FigureCanvasAgg(fig)
        fig.suptitle(f'{path.stem}   /   '+('5 mm elevation bands' if banded else 'Relative surface height'))
        for n,(name,elev,az) in enumerate([('Top',90,-90),('Front',0,-90),('Rear',0,90),
                                          ('Left side',0,180),('Right side',0,0),('Isometric',30,-55)]):
            polys = vertices[faces]
            if name != 'Isometric':
                ax = fig.add_subplot(2,3,n+1)
                if n == 0:
                    ax.pcolormesh(x,y,field,cmap=cmap,norm=norm,shading='nearest')
                    ax.axvline(55,color='white',ls='--',lw=.8)
                    ax.set(xlabel='X (mm)',ylabel='Y (mm)',xlim=(0,110),ylim=(0,225))
                else:
                    horizontal, distance = (0,1) if name in ('Front','Rear') else (1,0)
                    order = np.argsort(polys[:,:,distance].mean(1))
                    if name in ('Front','Left side'):
                        order = order[::-1]
                    projected = polys[order][:,:,[horizontal,2]]
                    ax.add_collection(PolyCollection(projected,facecolors=cmap(norm(polys[order,:,2].mean(1))),linewidth=0,antialiased=False))
                    ax.set(xlabel=('X' if horizontal==0 else 'Y')+' (mm)',ylabel='Z (mm)',xlim=(0,110 if horizontal==0 else 225),ylim=(0,60))
                    if name in ('Rear','Left side'):
                        ax.invert_xaxis()
                ax.set(aspect='equal',title=name)
                continue
            ax = fig.add_subplot(2,3,n+1,projection='3d')
            collection = Poly3DCollection(polys,facecolors=cmap(norm(polys[:,:,2].mean(1))),linewidth=0,antialiased=False)
            ax.add_collection3d(collection)
            ax.set(xlim=(0,110),ylim=(0,225),zlim=(0,60),xlabel='X (mm)',ylabel='Y (mm)',title=name)
            ax.set_box_aspect((110,225,60))
            ax.set_proj_type('ortho')
            ax.view_init(elev,az)
        fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=fig.axes,label='Relative Z (mm)',shrink=.65)
        fig.savefig(directory/('views-banded.png' if banded else 'views-gradient.png'),dpi=125)
        fig.clear()
    fig = Figure(figsize=(5,8),layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    contour = ax.contourf(x,y,np.ma.masked_invalid(field),levels=LEVELS,cmap=cmap)
    ax.set(aspect='equal',xlabel='Machine X (mm)',ylabel='Machine Y (mm)',title='Surface elevation • 5 mm contours')
    fig.colorbar(contour,ax=ax,label='Relative Z (mm)')
    fig.savefig(directory/'contours.svg')
    fig.clear()
    plan = dict(source=path.name,source_axes_xyz=axes,up=up,alignment=alignment,box_mm=[110,225,60],
                sampling='Maximum surface height within each 10 × 14 mm footprint. Empty cells stay at Z60.',cells=cells)
    (directory/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--up',choices=['auto','x','y','z','-x','-y','-z'],default='auto')
    args = parser.parse_args()
    export(args.model,args.folder,args.up)


if __name__=='__main__':
    main()
