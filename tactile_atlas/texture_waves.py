"""Wrap a panorama patch on a stylized bean and encode the full panorama with Fourier waves."""
import argparse
import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image,ImageDraw,ImageFont

from .texture_features import FeatureSettings,enhance


def encode_waves(rgb,fraction):
    h,w=rgb.shape[:2]
    coefficients=np.fft.rfft2(rgb.astype(np.float32),axes=(0,1))
    strength=np.sum(np.abs(coefficients)**2,axis=2)
    count=max(1,round(strength.size*fraction))
    selected=np.argpartition(strength.ravel(),-count)[-count:]
    mask=np.zeros(strength.shape,bool)
    mask.ravel()[selected]=True
    # Preserve conjugate row partners along the real-FFT boundary columns.
    for col in (0,w//2) if w%2==0 else (0,):
        rows=np.flatnonzero(mask[:,col])
        mask[(-rows)%h,col]=True
    index=np.flatnonzero(mask).astype(np.uint32)
    values=coefficients.reshape(-1,3)[index].astype(np.complex64)
    buffer=io.BytesIO()
    np.savez_compressed(buffer,shape=np.array([h,w]),index=index,coefficients=values)
    restored=decode_waves(buffer.getvalue())
    return buffer.getvalue(),restored,len(index)/strength.size


def decode_waves(payload):
    with np.load(io.BytesIO(payload)) as archive:
        h,w=map(int,archive['shape'])
        field=np.zeros((h,w//2+1,3),np.complex64)
        field.reshape(-1,3)[archive['index']]=archive['coefficients']
    return np.uint8(np.rint(np.clip(np.fft.irfft2(field,s=(h,w),axes=(0,1)),0,255)))


def bean_mesh(texture):
    theta=np.linspace(0,np.pi,64)
    phi=np.linspace(0,2*np.pi,112)
    t,p=np.meshgrid(theta,phi,indexing='ij')
    x=55*np.cos(t)
    bend=27*np.sin(t)**2
    radius=21*np.sin(t)*(1+.18*np.cos(t))
    y=bend+radius*np.cos(p)
    z=16*np.sin(t)*np.sin(p)
    vertices=np.column_stack([x.ravel(),y.ravel(),z.ravel()])*.001
    rows,cols=t.shape
    index=np.arange(rows*cols).reshape(rows,cols)
    a=index[:-1,:-1].ravel()
    faces=np.vstack([np.column_stack([a,a+cols,a+1]),np.column_stack([a+1,a+cols,a+cols+1])])
    mesh=trimesh.Trimesh(vertices,faces,process=False)
    mesh.update_faces(mesh.nondegenerate_faces())
    uv=np.column_stack([(p/(2*np.pi)).ravel(),(1-t/np.pi).ravel()])
    material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(texture),
                metallicFactor=0,roughnessFactor=.85,doubleSided=True)
    mesh.visual=trimesh.visual.TextureVisuals(uv=uv,material=material)
    return mesh,uv


def render_bean(mesh,uv,texture):
    vertices=mesh.vertices*1000
    x,y,z=vertices.T
    px=.88*x+.47*y
    receding=-.47*x+.88*y
    py=-.86*z+.5*receding
    distance=.5*z+.86*receding
    projected=np.column_stack([px,py])
    projected=(projected-projected.min(0))*6+25
    image=np.full((int(projected[:,1].max()+30),int(projected[:,0].max()+30),3),245,np.uint8)
    h,w=texture.shape[:2]
    sample=texture[np.clip(((1-uv[:,1])*(h-1)).astype(int),0,h-1),
                   np.clip((uv[:,0]*(w-1)).astype(int),0,w-1)]
    faces=mesh.faces
    colors=sample[faces].mean(1)
    shade=.65+.35*np.abs(mesh.face_normals@np.array([.1,.3,.95]))
    for face in np.argsort(distance[faces].mean(1)):
        cv2.fillConvexPoly(image,np.rint(projected[faces[face]]).astype(np.int32),
                          np.uint8(colors[face]*shade[face]).tolist())
    return image


def export(source,out,fractions=(.01,.05)):
    out.mkdir(parents=True,exist_ok=True)
    rgb=np.asarray(Image.open(source/'gelsight-panorama.png').convert('RGB'))
    coverage=cv2.imread(str(source/'coverage.png'),0)>0
    if not coverage.any():raise ValueError('Panorama has no captured pixels')
    _,labels,stats,_=cv2.connectedComponentsWithStats(coverage.astype(np.uint8),8)
    largest=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    x,y,w,h=map(int,stats[largest,:4])
    patch=rgb[y:y+h,x:x+w].copy()
    enhanced=enhance(patch[:,:,::-1],FeatureSettings(clahe=4))[:,:,::-1]
    enhanced[~coverage[y:y+h,x:x+w]]=42
    Image.fromarray(enhanced).save(out/'bean-texture.png')
    mesh,uv=bean_mesh(enhanced)
    mesh.export(out/'textured-jelly-bean.glb')
    preview=render_bean(mesh,uv,enhanced)
    Image.fromarray(preview).save(out/'jelly-bean-preview.png')
    metrics=[]
    wave_views=[rgb]
    for fraction in fractions:
        payload,reconstructed,retained=encode_waves(rgb,fraction)
        stem=f'fourier-{round(fraction*100):02d}percent'
        (out/f'{stem}.npz').write_bytes(payload)
        Image.fromarray(reconstructed).save(out/f'{stem}.png')
        error=np.square(reconstructed.astype(float)-rgb.astype(float))
        mse=error.mean()
        observed=error[coverage].mean()
        metrics.append(dict(requested_fraction=fraction,retained_fraction=retained,
            bytes=len(payload),psnr_db=float(10*np.log10(255**2/max(mse,1e-12))),
            observed_psnr_db=float(10*np.log10(255**2/max(observed,1e-12)))))
        wave_views.append(reconstructed)
    metadata=dict(source=str(source.resolve()),texture_crop_xywh=[x,y,w,h],
                  geometry='authored curved ellipsoid; no tactile depth displacement',
                  texture='CLAHE-enhanced largest connected observed panorama component; missing texels gray',
                  source_png_bytes=(source/'gelsight-panorama.png').stat().st_size,
                  original_size_wh=[rgb.shape[1],rgb.shape[0]],fourier=metrics)
    (out/'texture-study.json').write_text(json.dumps(metadata,indent=2))
    # Show the same observed patch at every coefficient level to expose lost fine detail.
    sheet=Image.new('RGB',(1200,860),'white')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',21)
    bold=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',28)
    draw.text((20,16),'Panorama texture on a jelly-bean surface',font=bold,fill='black')
    im=Image.fromarray(preview);im.thumbnail((1120,390))
    sheet.paste(im,((1200-im.width)//2,65))
    draw.text((20,470),'Original patch and Fourier reconstructions at the same scale',font=font,fill='black')
    for i,image in enumerate(wave_views):
        im=Image.fromarray(image[y:y+h,x:x+w]);im.thumbnail((370,280))
        x0=20+395*i
        sheet.paste(im,(x0,550))
        label='Original RGB' if i==0 else f'{fractions[i-1]*100:g}% coefficients'
        draw.text((x0,515),label,font=font,fill='black')
    sheet.save(out/'texture-and-waves.png')
    print(json.dumps(metadata,indent=2))
    return metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--fraction',type=float,nargs='+',default=[.01,.05])
    args=parser.parse_args()
    if any(not 0<f<=1 for f in args.fraction):parser.error('Fractions must be in (0,1]')
    export(args.source,args.output,tuple(args.fraction))
