"""Machine-coordinate relief meshes and embedded PBR textures."""
import cv2
import numpy as np
import trimesh
from PIL import Image


def height_mesh(field, x_max=110., y_max=225., width=110., length=225., solid=False):
    """Height samples include the outer edges, in right-handed machine coordinates."""
    h,w = field.shape
    r,c = np.indices(field.shape)
    x = x_max-width*r/(h-1)
    y = y_max-length*c/(w-1)
    vertices = np.column_stack((x.ravel(),y.ravel(),field.ravel()))
    a = (r*w+c)[:-1,:-1].ravel()
    faces = np.vstack((np.column_stack((a,a+w,a+1)),np.column_stack((a+w,a+w+1,a+1))))
    if solid:
        # Trace the top outline in face-winding order; stitch to a flat bottom fan.
        grid = r*w+c
        rim = np.r_[grid[:,0],grid[-1,1:],grid[-2::-1,-1],grid[0,-2:0:-1]]
        floor = vertices[rim].copy()
        floor[:,2] = min(field.min(),0)-1
        bottom = len(vertices)+np.arange(len(rim))
        center = len(vertices)+len(rim)
        vertices = np.vstack((vertices,floor,floor.mean(axis=0)))
        following = np.roll(rim,-1)
        bn = np.roll(bottom,-1)
        faces = np.vstack((faces,np.column_stack((following,rim,bottom)),
                           np.column_stack((following,bottom,bn)),
                           np.column_stack((bn,bottom,np.full(len(rim),center)))))
    return trimesh.Trimesh(vertices,faces,process=False)


def pooled(field,width,height):
    return cv2.resize(field,(width,height),interpolation=cv2.INTER_AREA)


def texture_mesh(mesh, uv, color, normal=None):
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=color,normalTexture=normal,metallicFactor=0,roughnessFactor=1,doubleSided=True)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv,material=material)
    mesh.apply_scale(.001)  # glTF specifies metres; acquisition and STL use mm.
    return mesh


def relief_view(field, color, normal, path):
    """Orthographic preview of the colored height surface, at its actual Z scale."""
    z = pooled(field,281,139)
    mesh = height_mesh(z)
    x,y,h = mesh.vertices.T
    horizontal = .9*y-.435*x
    receding = .435*y+.9*x
    vertical = .48*receding-.877*h
    scale = min(1180/max(np.ptp(horizontal),1),660/max(np.ptp(vertical),1))
    projected = np.column_stack((horizontal-horizontal.min(),vertical-vertical.min()))*scale+18
    screen = np.round(projected).astype(np.int32)
    canvas = np.full((screen[:,1].max()+19,screen[:,0].max()+19,3),34,np.uint8)
    triangles = mesh.faces
    colors = pooled(np.asarray(color),281,139).reshape(-1,3).astype(float)
    normals = pooled(np.asarray(normal),281,139).reshape(-1,3)/127.5-1
    detail = .75+.25*np.clip(normals@[-.36,.42,.83],0,1)
    face_color = (colors*detail[:,None])[triangles].mean(axis=1)
    light = .5+.5*np.clip(mesh.face_normals@[-.32,.36,.87],0,1)
    shaded = (face_color*light[:,None]).astype(np.uint8)
    distance = (.877*receding+.48*h)[triangles].mean(axis=1)
    for idx in np.argsort(distance):
        cv2.fillConvexPoly(canvas,screen[triangles[idx]],shaded[idx].tolist())
    Image.fromarray(canvas).save(path)


