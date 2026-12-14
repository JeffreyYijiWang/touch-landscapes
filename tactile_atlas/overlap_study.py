"""Research-informed, auditable rotation/translation matching of neighboring tactile cells."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .native_gel import cell_view, contact_mask
from .reconstruct import neighbor_pairs
from .wrinkle_edges import crease_edges, Thresholds
from .wrinkles import thin

SIZE = (560, 400)  # 40 pixels per nominal mm, with square physical pixels.
CORNERS = np.float32([[0,0],[560,0],[560,400],[0,400]])


def normalize(field):
    lo,hi = np.percentile(field,[1,99])
    return np.uint8(np.clip((field-lo)/max(hi-lo,1e-6),0,1)*255)


def transform(points, matrix):
    return np.asarray(points) @ matrix[:2,:2].T + matrix[:2,2]


def overlap(matrix):
    polygon = transform(CORNERS,matrix).astype(np.float32)
    area_a = float(cv2.contourArea(CORNERS))
    area_b = float(cv2.contourArea(polygon))
    area,intersection = cv2.intersectConvexConvex(CORNERS,polygon)
    return dict(a_percent=100*area/area_a,b_percent=100*area/area_b,
                iou_percent=100*area/(area_a+area_b-area),
                polygon=[] if intersection is None else intersection[:,0,:].tolist())


def rigid_fit(source, target):
    u,_,vt = np.linalg.svd((source-source.mean(0)).T@(target-target.mean(0)))
    rotation = vt.T@u.T
    if np.linalg.det(rotation)<0:
        vt[-1]*=-1
        rotation = vt.T@u.T
    matrix = np.eye(3)
    matrix[:2,:2] = rotation
    matrix[:2,2] = target.mean(0)-rotation@source.mean(0)
    return matrix


def match(a,b, *, ratio_threshold=.78, reprojection_px=3., min_inliers=6,
          min_inlier_fraction=.35, min_span_px=30., min_displacement_px=0.):
    pa,da = a
    pb,db = b
    if da is None or db is None or min(len(da),len(db))<max(2,min_inliers):
        return None
    matcher = cv2.BFMatcher()
    def ratio(left,right):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(left,right,k=2)
                if m.distance<ratio_threshold*n.distance}
    forward,backward = ratio(da,db),ratio(db,da)
    pairs = [(i,j) for i,j in forward.items() if backward.get(j)==i
             and np.linalg.norm(pa[i]-pb[j])>=min_displacement_px]
    if len(pairs)<min_inliers:
        return None
    target = pa[[i for i,j in pairs]]
    source = pb[[j for i,j in pairs]]
    affine,mask = cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,
                                            ransacReprojThreshold=reprojection_px,maxIters=4000,confidence=.995)
    if affine is None or not .85<np.linalg.norm(affine[:,0])<1.15:
        return None
    keep = mask.ravel().astype(bool)
    if keep.sum()<min_inliers:
        return None
    matrix = rigid_fit(source[keep],target[keep])
    error = np.linalg.norm(transform(source,matrix)-target,axis=1)
    keep = error<=reprojection_px
    if keep.sum()<min_inliers or keep.mean()<min_inlier_fraction or np.ptp(target[keep],axis=0).max()<min_span_px:
        return None
    matrix = rigid_fit(source[keep],target[keep])
    return dict(matrix=matrix.tolist(),inliers=int(keep.sum()),matches=len(pairs),
                median_error_px=float(np.median(np.linalg.norm(transform(source[keep],matrix)-target[keep],axis=1))),
                points_a=target[keep].tolist(),points_b=source[keep].tolist())


def research_fields(bgr,depth,normals,blank,noise):
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    delta = bgr.astype(np.float32)
    if blank is not None:
        delta -= blank
    optical = normalize(np.mean(delta,axis=2)-cv2.GaussianBlur(np.mean(delta,axis=2),(0,0),9))
    gabor = np.zeros(gray.shape,np.float32)
    for sigma in (1.5,3.):
        for theta in np.linspace(0,np.pi,8,endpoint=False):
            kernel = cv2.getGaborKernel((25,25),sigma,theta,4*sigma,.5,0,ktype=cv2.CV_32F)
            kernel -= kernel.mean()
            kernel /= max(np.abs(kernel).sum(),1e-6)
            gabor = np.maximum(gabor,np.abs(cv2.filter2D(optical,cv2.CV_32F,kernel)))
    # Multiscale Hessian response for dark elongated valleys.
    ridge = np.zeros(depth.shape,np.float32)
    for sigma in (1.,2.,4.):
        z = cv2.GaussianBlur(depth,(0,0),sigma)
        xx=cv2.Sobel(z,cv2.CV_32F,2,0)*sigma*sigma
        yy=cv2.Sobel(z,cv2.CV_32F,0,2)*sigma*sigma
        xy=cv2.Sobel(z,cv2.CV_32F,1,1)*sigma*sigma
        root=np.hypot(xx-yy,2*xy)
        l1,l2=(xx+yy-root)/2,(xx+yy+root)/2
        response=np.maximum(l2,0)*np.exp(-np.square(l1/(np.abs(l2)+1e-6))/.5)
        ridge=np.maximum(ridge,response)
    canny = cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),10,100)
    # da Silva 2023 equations, evaluated as an optical baseline on the delivered RGB.
    amplified = np.uint8(np.power(cv2.GaussianBlur(bgr,(37,37),0)/255.,.25)*255)
    silva = np.uint8(cv2.cvtColor(amplified,cv2.COLOR_BGR2GRAY)<=180)*255
    mask = contact_mask(bgr,blank,noise) if blank is not None else np.ones(gray.shape,bool)
    mask[:8]=mask[-8:]=False
    mask[:,:8]=mask[:,-8:]=False
    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    ref = None if blank is None else cv2.cvtColor(blank,cv2.COLOR_BGR2RGB)
    skeleton,_,_ = crease_edges(rgb,depth,normals,ref,14,10,Thresholds(50,40,.15))
    skeleton &= mask
    fields = dict(rgb=gray,optical=optical,normal=normalize(.73*normals[:,:,0]+.53*normals[:,:,1]),
                  depth=normalize(depth-cv2.GaussianBlur(depth,(0,0),15)),
                  gabor=normalize(gabor),hessian=normalize(ridge))
    return fields,mask,skeleton,dict(canny=canny,silva=silva)


def load_tiles(source,out):
    report=json.loads((source/'reconstruction.json').read_text())
    tiles=[]
    sift=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.008,edgeThreshold=15)
    for placement in report['placement']:
        name=placement['capture']
        archive=source/'captures'
        metadata=json.loads((archive/'metadata'/f'{name}.json').read_text())
        bgr=cv2.imread(str(archive/'gelsight'/f'{name}.png'))
        with np.load(archive/'geometry'/f'{name}.npz') as geo:
            depth,normals=geo['depth'],geo['normals']
            blank=geo['untouched_rgb'][:,:,::-1] if 'untouched_rgb' in geo else None
        if blank is None and (archive/'untouched'/f'{name}.png').exists():
            blank=cv2.imread(str(archive/'untouched'/f'{name}.png'))
        def resize(field):
            return cv2.resize(cell_view(field,metadata),SIZE,interpolation=cv2.INTER_AREA)
        bgr,depth,normals=map(resize,(bgr,depth,normals))
        if blank is not None: blank=resize(blank)
        fields,mask,skeleton,baselines=research_fields(bgr,depth,normals,blank,metadata.get('blank_noise_dn',3))
        features={}
        for channel,field in fields.items():
            # Search weak features over the optical field, then audit contact at matched points.
            border=np.full(field.shape,255,np.uint8)
            border[:8]=border[-8:]=0
            border[:,:8]=border[:,-8:]=0
            keys,desc=sift.detectAndCompute(cv2.createCLAHE(2,(6,6)).apply(field),border)
            features[channel]=(np.float32([k.pt for k in keys]).reshape(-1,2),desc)
        index=len(tiles)
        panels=dict(rgb=bgr,normal=np.uint8((normals[:,:,::-1].clip(-1,1)+1)*127.5),
                    depth=cv2.applyColorMap(normalize(depth),cv2.COLORMAP_TURBO),
                    gabor=fields['gabor'],hessian=fields['hessian'],wrinkles=np.uint8(skeleton)*255,**baselines)
        for channel,img in panels.items():
            if not cv2.imwrite(str(out/f'{index}-{channel}.png'),img):raise OSError('Image write failed')
        x,y,_=metadata['position']
        nominal=np.eye(3)
        nominal[:2,2]=[(225-y)*40-280,(110-x)*40-200]
        tiles.append(dict(cell=placement['cell'],capture=name,features=features,skeleton=skeleton,
                          nominal=nominal,blank=blank is not None,contact=float(mask.mean()),contact_mask=mask))
        if len(tiles)%5==0:
            print('Prepared',len(tiles),'of',len(report['placement']),'cells',flush=True)
    return tiles


def skeleton_agreement(a,b,matrix):
    warped=cv2.warpAffine(np.uint8(b),matrix[:2],SIZE,flags=cv2.INTER_NEAREST).astype(bool)
    valid=cv2.warpAffine(np.ones(b.shape,np.uint8),matrix[:2],SIZE,flags=cv2.INTER_NEAREST).astype(bool)
    left,right=a&valid,warped&valid
    if not left.any() or not right.any():
        return dict(percent=0,matched_pixels=0,tolerance_mm=.10)
    dr=cv2.distanceTransform(np.uint8(~right),cv2.DIST_L2,5)
    dl=cv2.distanceTransform(np.uint8(~left),cv2.DIST_L2,5)
    score=.5*((dr[left]<=4).mean()+(dl[right]<=4).mean())
    return dict(percent=float(100*score),matched_pixels=int((left&(dr<=4)).sum()),tolerance_mm=.10)


def feature_tracks(tiles,pairs):
    """Find a keypoint in a central cell recurring in at least two neighboring cells."""
    tracks=[]
    for center in range(len(tiles)):
        observations=[]
        for edge_index,edge in enumerate(pairs):
            if 'best' not in edge or center not in (edge['a'],edge['b']):
                continue
            side='a' if center==edge['a'] else 'b'
            other='b' if side=='a' else 'a'
            for p,q in zip(edge['best']['points_'+side],edge['best']['points_'+other]):
                observations.append((np.array(p),edge[other],q,edge_index))
        for p,_,_,_ in observations:
            neighbors={}
            for q,neighbor,remote,edge in observations:
                if np.linalg.norm(p-q)<=4:
                    neighbors[neighbor]=dict(tile=neighbor,point=remote,edge=edge)
            if len(neighbors)<2:
                continue
            links=list(neighbors.values())
            supported=all(pairs[v['edge']]['status']=='supported' for v in links)
            stationary=sum(np.linalg.norm(p-np.array(v['point']))<8 for v in links)
            tracks.append(dict(center=center,point=p.tolist(),neighbors=links,
                               status='supported' if supported else 'candidate',
                               sensor_fixed_warning=bool(stationary>=2)))
    tracks.sort(key=lambda t:(t['status']=='supported',not t['sensor_fixed_warning'],len(t['neighbors'])),reverse=True)
    selected=[]
    for track in tracks:
        if any(t['center']==track['center'] and np.linalg.norm(np.array(t['point'])-track['point'])<12 for t in selected):
            continue
        selected.append(track)
        if len(selected)==100:break
    return selected


def investigate(source,out):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(72)
    tiles=load_tiles(source,out)
    lookup={tuple(t['cell']):i for i,t in enumerate(tiles)}
    pairs=[]
    for ca,cb in neighbor_pairs(lookup):
        ai,bi=lookup[ca],lookup[cb]
        a,b=tiles[ai],tiles[bi]
        expected=np.linalg.inv(a['nominal'])@b['nominal']
        candidates=[]
        for channel in a['features']:
            result=match(a['features'][channel],b['features'][channel])
            if result is not None:
                result['channel']=channel
                candidates.append(result)
        entry=dict(a=ai,b=bi,nominal_overlap=overlap(expected),status='no match',candidates=candidates)
        if candidates:
            # Agreement is evaluated at image corners, so rotation differences matter.
            for result in candidates:
                matrix=np.array(result['matrix'])
                result['support']=[r['channel'] for r in candidates if
                    np.max(np.linalg.norm(transform(CORNERS,matrix)-transform(CORNERS,np.array(r['matrix'])),axis=1))<6]
            best=max(candidates,key=lambda r:(len(set(r['support'])&{'optical','normal','depth'}),len(r['support']),r['inliers']))
            matrix=np.array(best['matrix'])
            difference=np.linalg.norm(transform(CORNERS,matrix)-transform(CORNERS,expected),axis=1).mean()
            geometry=bool(set(best['support'])&{'normal','depth','hessian'})
            agreement=skeleton_agreement(a['skeleton'],b['skeleton'],matrix)
            def contact_at(tile,points):
                xy=np.rint(points).astype(int)
                return tile['contact_mask'][np.clip(xy[:,1],0,SIZE[1]-1),np.clip(xy[:,0],0,SIZE[0]-1)]
            changed=int(np.sum(contact_at(a,best['points_a'])&contact_at(b,best['points_b'])))
            reliable=(len(best['support'])>=2 and geometry and difference<140 and
                      a['blank'] and b['blank'] and agreement['matched_pixels']>=12 and changed>=4)
            entry.update(best=best,matrix=matrix.tolist(),overlap=overlap(matrix),
                         rotation_deg=float(np.rad2deg(np.arctan2(matrix[1,0],matrix[0,0]))),
                         prior_error_mm=float(difference/40),skeleton=agreement,
                         changed_correspondences=changed,
                         status='supported' if reliable else 'candidate')
        pairs.append(entry)
    # A maximum-evidence spanning forest gives explicit poses. Cycles are audited below.
    poses={};components=[]
    ordered=sorted([p for p in pairs if p['status']=='supported'],
                   key=lambda p:(len(p['best']['support']),p['best']['inliers']),reverse=True)
    for root in range(len(tiles)):
        if root in poses:continue
        poses[root]=tiles[root]['nominal'].copy()
        component=[root]
        changed=True
        while changed:
            changed=False
            for edge in ordered:
                a,b=edge['a'],edge['b']
                if (a in poses)==(b in poses):continue
                matrix=np.array(edge['matrix'])
                if a in poses:
                    poses[b]=poses[a]@matrix;component.append(b)
                else:
                    poses[a]=poses[b]@np.linalg.inv(matrix);component.append(a)
                changed=True
        components.append(component)
    for edge in ordered:
        delta=transform(CORNERS,poses[edge['b']])-transform(CORNERS,poses[edge['a']]@np.array(edge['matrix']))
        edge['global_residual_mm']=float(np.mean(np.linalg.norm(delta,axis=1))/40)
    info=[]
    for index,t in enumerate(tiles):
        info.append(dict(cell=t['cell'],capture=t['capture'],blank=t['blank'],contact=t['contact'],
                         nominal=t['nominal'].tolist(),pose=poses[index].tolist()))
    tracks=feature_tracks(tiles,pairs)
    data=dict(source=str(source.resolve()),size=list(SIZE),pixels_per_mm=40,tiles=info,pairs=pairs,components=components,tracks=tracks,
              coverage_target=.90,coverage=coverage_summary(len(tiles),pairs))
    (out/'report.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    from .overlap_viewer import write_viewer
    write_viewer(out,data)
    print(source.name,len(tiles),'tiles',len(pairs),'pairs',
          sum(p['status']=='supported' for p in pairs),'supported',
          sum(p['status']=='candidate' for p in pairs),'candidates',flush=True)


def coverage_summary(count,pairs):
    """Coverage counts unique cells having a nonzero-overlap link at each evidence level."""
    supported=set()
    candidates=set()
    for edge in pairs:
        if edge.get('overlap',{}).get('a_percent',0)<=0:
            continue
        candidates.update((edge['a'],edge['b']))
        if edge['status']=='supported':
            supported.update((edge['a'],edge['b']))
    return dict(total_cells=count,target_cells=math.ceil(count*.9),
                supported_cells=sorted(supported),candidate_cells=sorted(candidates),
                supported_percent=100*len(supported)/max(count,1),
                candidate_percent=100*len(candidates)/max(count,1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    investigate(args.source,args.output)
