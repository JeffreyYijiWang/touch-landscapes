"""Shared, reproducible GelSight terrain + artistic corneocyte reference assets."""
from pathlib import Path
import json, struct, shutil
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'skin-corridor-shared'

def hash2(x,z):
    with np.errstate(over='ignore'):
        n=np.asarray(x,dtype=np.uint32)*np.uint32(374761393)+np.asarray(z,dtype=np.uint32)*np.uint32(668265263)+np.uint32(17)
        n=(n^(n>>13))*np.uint32(1274126177); n=n^(n>>16)
    return (n&65535).astype(float)/65535

def flakes(x,z,width=4.,density=1.,lift=.8):
    px=x/width*np.sqrt(density);pz=z/width*np.sqrt(density);ix=np.floor(px).astype(np.int64);iz=np.floor(pz).astype(np.int64)
    d1=np.full_like(px,1e9);d2=d1.copy();cx=np.zeros_like(px);cz=cx.copy();rnd=cx.copy()
    for j in [-1,0,1]:
        for i in [-1,0,1]:
            hx=hash2(ix+i,iz+j);hz=hash2(ix+i+93,iz+j+57)
            dx=px-(ix+i+.15+.7*hx);dz=pz-(iz+j+.15+.7*hz);d=dx*dx+dz*dz
            near=d<d1;d2=np.where(near,d1,np.minimum(d2,d));d1=np.minimum(d1,d)
            cx=np.where(near,dx,cx);cz=np.where(near,dz,cz);rnd=np.where(near,hx,rnd)
    gap=d2-d1;rim=np.exp(-((gap-.09)/.05)**2);plate=np.clip(gap/.04,0,1);plate=plate*plate*(3-2*plate)
    corner=np.clip((cx*np.cos(rnd*6.283)+cz*np.sin(rnd*6.283))/np.maximum(.01,np.sqrt(cx*cx+cz*cz)),0,1)**6
    return lift*(plate*(.15+.08*rnd)+rim*(.12+.75*corner))

def noise(x,z,period):
    ix=np.floor(x).astype(int);iz=np.floor(z).astype(int);u=x-ix;v=z-iz;u=u*u*(3-2*u);v=v*v*(3-2*v)
    a=hash2(ix%period,iz%period);b=hash2((ix+1)%period,iz%period);c=hash2(ix%period,(iz+1)%period);d=hash2((ix+1)%period,(iz+1)%period)
    return (a*(1-u)+b*u)*(1-v)+(c*(1-u)+d*u)*v

def main():
    OUT.mkdir(exist_ok=True)
    raw=np.fromfile(ROOT/'hand-landscape/assets/imported/121233/z-f64.bin',dtype='<f8').reshape(240,320)
    source=gaussian_filter(raw,1.2);lo,hi=np.percentile(source,[1,99]);source=np.clip((source-lo)/(hi-lo),0,1)*5
    rows,cols=1025,769;zz,xx=np.mgrid[-30:30:complex(rows),-20:20:complex(cols)]
    base=np.clip(map_coordinates(source,[(zz+30)/60*239,(xx+20)/40*319],order=3,mode='nearest'),0,5).astype('<f4')
    height=flakes(xx,zz)
    # A separate, tileable 4 m microdetail patch. Sampling this on the coarse
    # terrain grid would alias; 1024 samples resolves the intended frequencies.
    mz,mx=np.meshgrid(np.arange(1024)*4/1024,np.arange(1024)*4/1024,indexing='ij')
    micro=.006*(noise(mx*20,mz*20,80)+.5*noise(mx*40,mz*40,160)+.25*noise(mx*80,mz*80,320))
    with (OUT/'terrain.bytes').open('wb') as f:f.write(struct.pack('<IIff',cols,rows,40,60));f.write(base.tobytes())
    (OUT/'flake_height_float32.raw').write_bytes(height.astype('<f4').tobytes())
    Image.fromarray(np.rint(np.clip(height/1.0,0,1)*65535).astype(np.uint16)).save(OUT/'flake_height_linear16.png')
    gx=(np.roll(micro,-1,1)-np.roll(micro,1,1))/(8/1024);gy=(np.roll(micro,-1,0)-np.roll(micro,1,0))/(8/1024);n=np.stack([-gx,-gy,np.ones_like(gx)],-1);n/=np.linalg.norm(n,axis=-1)[...,None]
    for name,sign in [('opengl',1),('directx',-1)]:
        v=n.copy();v[...,1]*=sign;Image.fromarray(np.rint((v*.5+.5)*255).astype(np.uint8)).save(OUT/f'micro_normal_{name}.png')
    # A smooth, connected valley track through the original capture (no added crease).
    cost=base.copy();cost[:,:180]+=100;cost[:,-180:]+=100;parents=np.zeros((rows,cols),np.int32)
    for j in range(1,rows):
        prev=cost[j-1];candidates=np.stack([np.roll(prev,k)+.035*k*k for k in range(-3,4)])
        choices=np.argmin(candidates,axis=0);parents[j]=np.arange(cols)-(choices-3);parents[j]=np.clip(parents[j],0,cols-1)
        cost[j]+=candidates[choices,np.arange(cols)]
    track=np.zeros(rows,np.int32);track[-1]=np.argmin(cost[-1])
    for j in range(rows-1,0,-1):track[j-1]=parents[j,track[j]]
    path=[{'x':float(xx[j,track[j]]),'y':float(base[j,track[j]]+1.7),'z':float(zz[j,0])} for j in range(60,rows-60,16)]
    hero={'x':min(14.,path[len(path)//2]['x']+2.3),'z':path[len(path)//2]['z']}
    manifest={'width':40,'length':60,'cols':cols,'rows':rows,'path':path,'hero':hero,'source':'GelSight 121233, smoothed and display-normalized to 5 m relief; not metric depth','flake_width_um':40,'display_meters_per_um':.1,'artistic_edge_lift_um':.4,'vertical_exaggeration':20,'height_png_meters_per_white':1.0,'height_png_gamma':'linear','normal_green':'OpenGL +Y / DirectX -Y','seed':17}
    manifest['micro_normal_dimensions']=[1024,1024];manifest['micro_normal_tile_meters']=4
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for folder in [ROOT/'unity-hand-landscape/Assets/Resources/Corridor', ROOT/'unreal-skin-corridor/Content/SkinData']:
        folder.mkdir(parents=True,exist_ok=True)
        for file in OUT.iterdir():
            if file.name in ['terrain.bytes','manifest.json','flake_height_linear16.png','micro_normal_opengl.png','micro_normal_directx.png']:shutil.copyfile(file,folder/file.name)
    print('Shared terrain',cols,'x',rows,'path',len(path),'hero',hero)

if __name__=='__main__':main()
