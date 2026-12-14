"""Package four supplied OBJ grids without reconstructing or filtering their shape."""
from pathlib import Path
import zipfile, json, hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
STAMPS=['121233','121206','121153','121052']

def package():
    out=ROOT/'hand-landscape/assets/imported';out.mkdir(parents=True,exist_ok=True)
    records=[]
    for stamp in STAMPS:
        name=f'gelsight_20261203_{stamp}.zip'
        with zipfile.ZipFile((Path.home()/'Downloads')/name) as z:
            obj=z.read('mesh.obj');metadata=json.loads(z.read('metadata.json'));image=z.read('capture.png')
        lines=obj.decode('utf-8').splitlines()
        vertices=np.array([[float(x)for x in line.split()[1:4]]for line in lines if line.startswith('v ')])
        faces=np.array([[int(x)-1 for x in line.split()[1:]]for line in lines if line.startswith('f ')])
        w,h=metadata['files']['mesh']['width'],metadata['files']['mesh']['height']
        yy,xx=np.mgrid[:h,:w]
        if vertices.shape!=(w*h,3) or not np.isfinite(vertices).all():raise ValueError('Invalid OBJ vertices')
        if not np.array_equal(vertices[:,:2],np.c_[xx.ravel(),-yy.ravel()]):raise ValueError('OBJ is not the expected grid')
        a=(np.arange(h-1)[:,None]*w+np.arange(w-1)).ravel()
        expected=np.stack([np.c_[a,a+w,a+1],np.c_[a+1,a+w,a+w+1]],axis=1).reshape(-1,3)
        if not np.array_equal(faces,expected):raise ValueError('OBJ triangle connectivity differs; do not resample')
        folder=out/stamp;folder.mkdir(exist_ok=True)
        (folder/'original.obj').write_bytes(obj)
        (folder/'capture.png').write_bytes(image)
        vertices[:,2].astype('<f8').tofile(folder/'z-f64.bin')
        records.append(dict(id=f'scan-{stamp}',stamp=stamp,label=f'GelSight · {stamp[:2]}:{stamp[2:4]}:{stamp[4:]}',
            archive=name,width=w,height=h,vertices=len(vertices),triangles=len(faces),
            bounds=[vertices.min(0).tolist(),vertices.max(0).tolist()],crop=metadata['crop']['sourcePixelRect'],
            capture_size=[metadata['files']['capture']['width'],metadata['files']['capture']['height']],
            obj_sha256=hashlib.sha256(obj).hexdigest(),color_sha256=hashlib.sha256(image).hexdigest(),
            z=f'{stamp}/z-f64.bin',color=f'{stamp}/capture.png',original=f'{stamp}/original.obj',
            units='Original OBJ coordinates; Z uses the exporter solver units, not calibrated millimetres'))
    manifest=dict(meshes=records,method='Exact original OBJ topology; piecewise-linear triangle subdivision; uniform world scale',
                  subdivision_factors=[1,100,1000],patch_cells=16,live_triangle_budget=1500000)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps([{'id':r['id'],'triangles':r['triangles'],'bounds':r['bounds']}for r in records]))

if __name__=='__main__':package()
