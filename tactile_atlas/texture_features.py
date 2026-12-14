"""Configurable RGB-only feature matching and exploratory panorama assembly."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
import threading

import cv2
import numpy as np

from .overlap_study import SIZE,CORNERS,match,normalize,overlap,transform,feature_tracks,coverage_summary


@dataclass(frozen=True)
class FeatureSettings:
    clahe: float = 5.
    gamma: float = 1.
    sift_contrast: float = .004
    ratio: float = .82
    reprojection_px: float = 4.
    min_inliers: int = 6
    min_inlier_fraction: float = .35
    max_features: int = 1200
    radius: int = 0
    background: str = 'none'
    exclude_stationary: bool = False
    method: str = 'sift'
    canny_low: int = 25
    canny_high: int = 80

    def validate(self):
        if not (0<=self.clahe<=20 and .2<=self.gamma<=4 and .0001<=self.sift_contrast<=.2):
            raise ValueError('Contrast or gamma outside supported range')
        if not (.5<=self.ratio<=.95 and .5<=self.reprojection_px<=12 and 4<=self.min_inliers<=100):
            raise ValueError('Feature matching thresholds outside supported range')
        if not (.1<=self.min_inlier_fraction<=1 and 100<=self.max_features<=5000 and 0<=self.radius<=20):
            raise ValueError('Feature count, fraction or radius outside supported range')
        if self.method not in ('sift','canny_sift','wrinkle_ensemble') or self.background not in ('none','median'):
            raise ValueError('Unknown method or background')
        if not 0<=self.canny_low<self.canny_high<=255:
            raise ValueError('Canny low must be below high')


def enhance(image,settings,background=None):
    """Enhance Lab lightness while retaining the original color channels."""
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    light=lab[:,:,0]
    if background is not None:
        light=normalize(light.astype(np.float32)-background)
    light=np.uint8(np.clip((light/255.)**settings.gamma*255,0,255))
    if settings.clahe>0:
        light=cv2.createCLAHE(settings.clahe,(8,8)).apply(light)
    lab[:,:,0]=light
    return cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)


def assemble(report,images,out):
    """Place a maximum-evidence forest; keep disconnected roots at machine XY."""
    poses={}
    edges=sorted([e for e in report['pairs'] if e.get('matrix')],
                 key=lambda e:(not e['sensor_fixed_warning'],e['best']['inliers']),reverse=True)
    for root in range(len(images)):
        if root in poses:continue
        poses[root]=np.array(report['tiles'][root]['nominal'])
        changed=True
        while changed:
            changed=False
            for e in edges:
                a,b=e['a'],e['b']
                if (a in poses)==(b in poses):continue
                m=np.array(e['matrix'])
                if a in poses:poses[b]=poses[a]@m
                else:poses[a]=poses[b]@np.linalg.inv(m)
                changed=True
    for i,t in enumerate(report['tiles']):
        t['pose']=poses[i].tolist()
    for e in edges:
        expected=poses[e['a']]@np.array(e['matrix'])
        e['global_residual_px']=float(np.mean(np.linalg.norm(transform(CORNERS,expected)-transform(CORNERS,poses[e['b']]),axis=1)))
    all_corners=np.concatenate([transform(CORNERS,m) for m in poses.values()])
    low=all_corners.min(0)
    extent=all_corners.max(0)-low
    scale=min(1.,3000/max(extent))
    offset=np.array([[scale,0,-low[0]*scale+2],[0,scale,-low[1]*scale+2],[0,0,1]])
    width,height=np.ceil(extent*scale+4).astype(int)
    color=np.zeros((height,width,3),np.float32)
    weights=np.zeros((height,width),np.float32)
    yy,xx=np.indices((SIZE[1],SIZE[0]))
    feather=np.minimum.reduce([xx+1,SIZE[0]-xx,yy+1,SIZE[1]-yy]).astype(np.float32)
    feather/=feather.max()
    for i,image in enumerate(images):
        matrix=(offset@poses[i])[:2]
        color+=cv2.warpAffine(image.astype(np.float32)*feather[:,:,None],matrix,(width,height))
        weights+=cv2.warpAffine(feather,matrix,(width,height))
    pano=np.uint8(np.clip(color/np.maximum(weights[:,:,None],1e-6),0,255))
    mask=weights>0
    preview=pano.copy();preview[~mask]=40
    for name,image in [('panorama-rgb',pano),('panorama-coverage',np.uint8(mask)*255),
                       ('panorama-preview',preview)]:
        if not cv2.imwrite(str(out/f'{name}.png'),image):
            raise OSError(f'Could not save {name}; check available disk space')
    report['panorama']=dict(kind='exploratory RGB feature assembly',width=int(width),height=int(height),
                            pixels_per_nominal_mm=40*scale,missing_pixels=int((~mask).sum()))


def run(source,out,settings=FeatureSettings(),progress=print,cancel=None):
    if settings.method=='wrinkle_ensemble':
        from .wrinkle_overlap import run as wrinkle_run
        return wrinkle_run(source,out,settings,progress,cancel)
    settings.validate()
    cancel=cancel or threading.Event()
    out.mkdir(parents=True,exist_ok=False)
    original=json.loads((source/'report.json').read_text())
    images=[cv2.imread(str(source/f'{i}-rgb.png')) for i in range(len(original['tiles']))]
    if not images or any(im is None or im.shape[:2]!=(SIZE[1],SIZE[0]) for im in images):
        raise ValueError('Source must be a complete overlap study')
    background=None
    if settings.background=='median':
        background=np.median([cv2.cvtColor(im,cv2.COLOR_BGR2LAB)[:,:,0] for im in images],axis=0)
    descriptors=[]
    enhanced=[]
    detector=cv2.SIFT_create(nfeatures=settings.max_features,contrastThreshold=settings.sift_contrast,edgeThreshold=15)
    for i,image in enumerate(images):
        if cancel.is_set():raise InterruptedError('Feature run canceled')
        output=enhance(image,settings,background)
        enhanced.append(output)
        gray=cv2.cvtColor(output,cv2.COLOR_BGR2GRAY)
        edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),settings.canny_low,settings.canny_high)
        field=edges if settings.method=='canny_sift' else gray
        keys,desc=detector.detectAndCompute(field,None)
        descriptors.append((np.float32([k.pt for k in keys]).reshape(-1,2),desc))
        original_path=source/f'{i}-rgb.png'
        try:
            os.link(original_path,out/f'{i}-rgb.png')
        except OSError:
            if not cv2.imwrite(str(out/f'{i}-rgb.png'),image):raise OSError('Could not write RGB image')
        for name,img in [('enhanced',output),('canny',edges)]:
            if not cv2.imwrite(str(out/f'{i}-{name}.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,90]):
                raise OSError('Could not write preview')
    targets=[]
    for a in range(len(images)):
        for b in range(a+1,len(images)):
            distance=np.max(np.abs(np.array(original['tiles'][a]['cell'])-original['tiles'][b]['cell']))
            if settings.radius==0 or distance<=settings.radius:targets.append((a,b))
    def evaluate(pair):
        if cancel.is_set():return None
        a,b=pair
        expected=np.linalg.inv(original['tiles'][a]['nominal'])@np.array(original['tiles'][b]['nominal'])
        entry=dict(a=a,b=b,nominal_overlap=overlap(expected),status='no match',candidates=[])
        result=match(descriptors[a],descriptors[b],ratio_threshold=settings.ratio,
                     reprojection_px=settings.reprojection_px,min_inliers=settings.min_inliers,
                     min_inlier_fraction=settings.min_inlier_fraction)
        if result is None:return entry
        delta=np.linalg.norm(np.array(result['points_a'])-np.array(result['points_b']),axis=1)
        stationary=bool(np.median(delta)<8)
        entry['sensor_fixed_warning']=stationary
        if settings.exclude_stationary and stationary:
            entry['reason']='Stationary camera-pattern match excluded'
            return entry
        result.update(channel='enhanced_rgb',support=['enhanced_rgb'])
        matrix=np.array(result['matrix'])
        entry.update(best=result,matrix=result['matrix'],overlap=overlap(matrix),status='candidate',
                     candidates=[result],rotation_deg=float(np.rad2deg(np.arctan2(matrix[1,0],matrix[0,0]))),
                     prior_error_mm=float(np.mean(np.linalg.norm(transform(CORNERS,matrix)-transform(CORNERS,expected),axis=1))/40))
        return entry
    pairs=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index,entry in enumerate(pool.map(evaluate,targets)):
            if cancel.is_set():raise InterruptedError('Feature run canceled')
            pairs.append(entry)
            if index%50==0:progress(f'Compared {index+1} of {len(targets)} image pairs')
    report=dict(source=str(source.resolve()),size=list(SIZE),pixels_per_mm=40,
                tiles=original['tiles'],pairs=pairs,settings=asdict(settings),method='rgb-only',
                available_modalities={'rgb':'Original RGB','enhanced':'Enhanced RGB','canny':'Canny edges'},
                modality_extensions={'enhanced':'jpg','canny':'jpg'},
                coverage=coverage_summary(len(images),pairs),coverage_target=.9)
    report['tracks']=feature_tracks(report['tiles'],pairs)
    assemble(report,images,out)
    (out/'report.json').write_text(json.dumps(report,separators=(',',':')),encoding='utf8')
    from .overlap_viewer import write_viewer
    write_viewer(out,report)
    progress(f"Finished · {report['coverage']['candidate_percent']:.1f}% RGB candidate coverage")
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--settings',type=Path)
    args=p.parse_args()
    settings=FeatureSettings(**json.loads(args.settings.read_text())) if args.settings else FeatureSettings()
    cv2.setNumThreads(1)
    run(args.source,args.output,settings,progress=lambda s:print(s,flush=True))
