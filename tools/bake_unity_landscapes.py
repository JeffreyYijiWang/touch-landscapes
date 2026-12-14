"""Package the existing captures for Unity. Preserves source topology at native sampling.
Coordinates become X/right, Y/up, Z/forward; all dimensions normalized by X extent.
Higher sampling is a cubic approximation, not new measured detail.
"""
from pathlib import Path
import json, struct
import numpy as np
from scipy.ndimage import map_coordinates
import trimesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'unity-hand-landscape/Assets/Resources/Landscapes'

def write_mesh(name, p, uv, faces):
    mesh = trimesh.Trimesh(vertices=p, faces=faces, process=False)
    # Unity clockwise front face is opposite to the mathematical normal convention.
    normals = np.asarray(mesh.vertex_normals, dtype='<f4')
    data = np.concatenate([p, normals, uv], axis=1).astype('<f4')
    with (OUT / (name + '.bytes')).open('wb') as f:
        f.write(struct.pack('<III', 0x534B494E, len(p), len(faces)*3))
        f.write(data.tobytes())
        f.write(np.asarray(faces[:, ::-1], dtype='<i4').tobytes())

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'hand-landscape/assets/imported'
    catalog = []
    for item in json.loads((source/'manifest.json').read_text())['meshes']:
        w,h = item['width'],item['height']
        z = np.fromfile(source/item['z'], dtype='<f8').reshape(h,w)
        name = item['id']
        crop = item['crop']; iw,ih=item['capture_size']
        for step in [1,2]:
            yy,xx = np.mgrid[0:h-1:complex((h-1)*step+1), 0:w-1:complex((w-1)*step+1)]
            zz = z if step==1 else map_coordinates(z,[yy,xx],order=3,mode='nearest')
            p = np.stack([(xx-(w-1)/2)/(w-1), (zz-z.min())/(w-1), (yy-(h-1)/2)/(w-1)],axis=-1).reshape(-1,3)
            uv=np.stack([(crop['x']+xx/(w-1)*crop['width'])/iw,1-(crop['y']+yy/(h-1)*crop['height'])/ih],axis=-1).reshape(-1,2)
            rows,cols=xx.shape
            a=(np.arange(rows-1)[:,None]*cols+np.arange(cols-1)).reshape(-1)
            faces=np.concatenate([np.stack([a,a+cols,a+1],1),np.stack([a+1,a+cols,a+cols+1],1)])
            write_mesh(name+('' if step==1 else '-dense'),p,uv,faces)
        from shutil import copyfile
        copyfile(source/item['color'],OUT/(name+'.png'))
        catalog.append({'id':name,'label':item['label'],'dense':True})
    scene=trimesh.load(ROOT/'hand-landscape/assets/hand-skin.glb',force='scene')
    # Web hand uses Z-up. Apply scene transforms, then rotate -90 degrees about X.
    meshes=[]
    for node in scene.graph.nodes_geometry:
        transform,geom=scene.graph[node]; m=scene.geometry[geom].copy(); m.apply_transform(transform); meshes.append(m)
    from PIL import Image
    atlas=Image.new('RGB',(2048*len(meshes),2048)); points=[]; uvs=[]; faces=[]; offset=0
    for index,m in enumerate(meshes):
        tex=getattr(m.visual.material,'baseColorTexture',None)
        if tex is None: tex=m.visual.material.image
        atlas.paste(tex.convert('RGB').resize((2048,2048),Image.Resampling.LANCZOS),(index*2048,0))
        uv=np.array(m.visual.uv); uv[:,0]=(uv[:,0]+index)/len(meshes)
        points.append(np.asarray(m.vertices)[:,[0,2,1]]*np.array([1,1,-1]))
        uvs.append(uv); faces.append(np.asarray(m.faces)+offset); offset+=len(m.vertices)
    p=np.concatenate(points); ext=p.max(0)-p.min(0)
    p-=np.array([(p[:,0].min()+p[:,0].max())/2,p[:,1].min(),(p[:,2].min()+p[:,2].max())/2])
    p/=max(ext[0],ext[2])
    write_mesh('hand',p,np.concatenate(uvs),np.concatenate(faces))
    atlas.save(OUT/'hand.png')
    catalog.append({'id':'hand','label':'Full hand landscape','dense':False})
    (OUT/'catalog.json').write_text(json.dumps({'items':catalog},indent=2))
    print('Packaged',len(catalog),'landscapes in',OUT)

if __name__=='__main__': main()
