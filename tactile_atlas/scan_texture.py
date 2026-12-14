"""Top-surface projection of the registered Scaniverse mesh and its UV atlas."""
import cv2
import numpy as np
from PIL import Image
import trimesh

from .model_grid import load_surface, sample_surface, GRID
from .relief_mesh import height_mesh, relief_view, texture_mesh


def chromatic_texture(path):
    rgba = np.array(Image.open(path).convert('RGBA'))
    rgb = rgba[:,:,:3]
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    # Reject low chroma, very dark colors, and low saturation highlights.
    keep = (np.ptp(rgb,axis=2)>=16) & (hsv[:,:,1]>=32) & (hsv[:,:,2]>=25)
    rgba[:,:,3] *= keep
    rgba[~keep,:3] = 0
    return rgba


def project_top(vertices,faces,uv,texture,shape):
    h,w = shape
    ppm = w/GRID.max_y
    pixels = np.column_stack(((GRID.max_y-vertices[:,1])*ppm-.5,
                              (GRID.max_x-vertices[:,0])*ppm-.5))
    zbuf = np.full(shape,-np.inf,np.float32)
    uvmap = np.zeros((h,w,2),np.float32)
    face_id = np.full(shape,-1,np.int32)
    for index,face in enumerate(faces):
        a,b,c = pixels[face]
        ab,ac = b-a,c-a
        det = ab[0]*ac[1]-ab[1]*ac[0]
        if abs(det)<1e-8:
            continue
        low = np.maximum(np.ceil(pixels[face].min(axis=0)).astype(int),0)
        high = np.minimum(np.floor(pixels[face].max(axis=0)).astype(int),[w-1,h-1])
        if np.any(high<low):
            continue
        x0,y0 = low
        x1,y1 = high+1
        yy,xx = np.ogrid[y0:y1,x0:x1]
        dx,dy = xx-a[0],yy-a[1]
        u,v = (dx*ac[1]-dy*ac[0])/det,(dy*ab[0]-dx*ab[1])/det
        za,zb,zc = vertices[face,2]
        z = za+u*(zb-za)+v*(zc-za)
        buf = zbuf[y0:y1,x0:x1]
        visible = (u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)&(z>buf)
        if visible.any():
            buf[visible] = z[visible]
            face_id[y0:y1,x0:x1][visible] = index
            ta,tb,tc = uv[face]
            uvmap[y0:y1,x0:x1][visible] = ta+u[visible,None]*(tb-ta)+v[visible,None]*(tc-ta)
    uvmap[:,:,0] *= texture.shape[1]-1
    uvmap[:,:,1] = (1-uvmap[:,:,1])*(texture.shape[0]-1)
    projected = cv2.remap(texture,uvmap,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    projected[face_id<0] = 0
    return projected,face_id


def scan_products(path,up,override,out,surface,relief,mask,normal_image):
    info,alignment = {},{}
    vertices,faces,axes = load_surface(path,up,alignment=alignment,texture_data=info)
    uv = np.vstack(info['uv'])
    files = {file for count,file in info['materials'] if file}
    if not override and len(files)!=1:
        raise ValueError('Provide a single-atlas OBJ and texture or use --texture')
    texture_path = override or path.parent/next(iter(files))
    if not np.isfinite(uv).all():
        raise ValueError('Scan texture transfer requires UVs on every mesh')
    if ((sum(axes[i]>axes[j] for i in range(3) for j in range(i+1,3))
            + int(up.startswith('-')))%2):
        faces = faces[:,[0,2,1]]
    filtered = chromatic_texture(texture_path)
    Image.fromarray(filtered).save(out/'scan-chromatic-atlas.png')
    projected,face_map = project_top(vertices,faces,uv,filtered,mask.shape)
    Image.fromarray(projected).save(out/'hand-projected.png')
    color = projected.copy()
    color[color[:,:,3]==0,:3] = 106
    hand = Image.fromarray(color[:,:,:3])
    normal = np.array(normal_image)
    lighting = (.45+.55*np.clip(np.dot(normal.astype(np.float32)/127.5-1,
                                       [-.36,.42,.83]),0,1))[:,:,None]
    shaded = projected.copy()
    shaded[:,:,:3] = np.clip(shaded[:,:,:3]*lighting,0,255)
    Image.fromarray(shaded).save(out/'hand-relief-shaded.png')

    _,peaks = sample_surface(vertices,faces)
    heights = np.zeros((GRID.columns,GRID.rows),np.float32)
    for (i,j),z in peaks.items():
        heights[GRID.columns-1-i,GRID.rows-1-j] = z
    # Interpolate between the same cell-center peak heights used by the motion plan.
    h,w = surface.shape
    xx,yy = np.meshgrid(np.linspace(225,0,w),np.linspace(110,0,h))
    mx = (GRID.rows-1-(xx-GRID.origin_y)/GRID.cell_height).astype(np.float32)
    my = (GRID.columns-1-(yy-GRID.origin_x)/GRID.cell_width).astype(np.float32)
    base = cv2.remap(heights,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    np.save(out/'scan-cell-base-mm.npy',base)
    height_mesh(base+surface,solid=True).export(out/'scan-height-plus-relief.stl')
    for name,field in [('hand-on-tactile',surface),('hand-on-scan-height',base+surface)]:
        mesh = height_mesh(field)
        uvs = np.column_stack((1-mesh.vertices[:,1]/225,mesh.vertices[:,0]/110))
        texture_mesh(mesh,uvs,hand,normal_image).export(out/(name+'.glb'))
        relief_view(field,hand,normal_image,out/(name+'-view.png'))

    # The original triangles keep their shape. Upper visible triangles get a
    # planar UV layer; other faces retain their Scaniverse atlas coordinates.
    top = np.zeros(len(faces),bool)
    top[np.unique(face_map[face_map>=0])] = True
    scene = trimesh.Scene()
    planar = np.column_stack((1-vertices[:,1]/225,vertices[:,0]/110))
    source_color = Image.open(texture_path).convert('RGB')
    original = np.asarray(source_color)
    original_top,_ = project_top(vertices,faces,uv,original,mask.shape)
    Image.fromarray(original_top).save(out/'scan-top-color.png')
    neutral = normal.copy()
    neutral[~mask] = [128,128,255]
    for group,selected,coords,basecolor,detail in (
            ('scan_top_tactile',top,planar,Image.fromarray(original_top),Image.fromarray(neutral)),
            ('scan_sides_bottom',~top,uv,source_color,None)):
        if not selected.any():
            continue
        used,local = np.unique(faces[selected],return_inverse=True)
        mesh = trimesh.Trimesh(vertices[used],local.reshape(-1,3),process=False)
        scene.add_geometry(texture_mesh(mesh,coords[used],basecolor,detail),node_name=group)
    scene.export(str(out/'original-scan-tactile-normal.glb'))
    return dict(source=str(path),texture=str(texture_path),source_axes=axes,alignment=alignment,
                top_faces=int(top.sum()),triangles=len(faces),chromatic_pixels=int(np.count_nonzero(projected[:,:,3])))

