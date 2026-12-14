"""Additional exploratory matching after subtracting a collection's stationary image pattern."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
from .overlap_study import SIZE,CORNERS,normalize,transform,match,overlap,feature_tracks,coverage_summary,skeleton_agreement
from .overlap_viewer import write_viewer


def refine(out):
    report=json.loads((out/'report.json').read_text())
    count=len(report['tiles'])
    grays=[]
    slopes=[]
    masks=[]
    for i in range(count):
        gray=cv2.imread(str(out/f'{i}-rgb.png'),0).astype(np.float32)
        n=cv2.imread(str(out/f'{i}-normal.png')).astype(np.float32)/127.5-1
        grays.append(gray)
        slopes.append(.73*n[:,:,2]+.53*n[:,:,1])
        masks.append(cv2.imread(str(out/f'{i}-wrinkles.png'),0)>0)
    backgrounds=[np.median(grays,axis=0),np.median(slopes,axis=0)]
    features=[]
    sift=cv2.SIFT_create(nfeatures=1000,contrastThreshold=.006,edgeThreshold=15)
    border=np.zeros((SIZE[1],SIZE[0]),np.uint8);border[12:-12,12:-12]=255
    for i in range(count):
        fields={}
        for name,images,background in zip(('residual_rgb','residual_normal'),(grays,slopes),backgrounds):
            residual=images[i]-background
            residual-=cv2.GaussianBlur(residual,(0,0),12)
            field=normalize(residual)
            keys,desc=sift.detectAndCompute(cv2.createCLAHE(2,(6,6)).apply(field),border)
            fields[name]=(np.float32([k.pt for k in keys]).reshape(-1,2),desc)
            if not cv2.imwrite(str(out/f'{i}-{name}.png'),field):raise OSError('Could not save residual')
        features.append(fields)
    pairs={(min(e['a'],e['b']),max(e['a'],e['b'])):e for e in report['pairs']}
    # Same-session neighboring cells within two row/column steps.
    targets=[]
    for i in range(count):
        for j in range(i+1,count):
            ca=np.array(report['tiles'][i]['cell']);cb=np.array(report['tiles'][j]['cell'])
            if np.abs(ca-cb).max()<=2:
                targets.append((i,j))
    def evaluate(pair):
        a,b=pair
        results=[]
        for channel in features[a]:
            r=match(features[a][channel],features[b][channel])
            if r:
                r['channel']=channel
                results.append(r)
        for r in results:
            r['support']=[v['channel'] for v in results if np.max(np.linalg.norm(
                transform(CORNERS,np.array(r['matrix']))-transform(CORNERS,np.array(v['matrix'])),axis=1))<6]
        return pair,results
    improved=0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (a,b),results in pool.map(evaluate,targets):
            # Normalize direction if an existing record uses reversed cell indices.
            original=pairs.get((a,b))
            if original and original['a']!=a:
                for r in results:
                    r['matrix']=np.linalg.inv(r['matrix']).tolist()
                    r['points_a'],r['points_b']=r['points_b'],r['points_a']
                a,b=b,a
            expected=np.linalg.inv(report['tiles'][a]['nominal'])@np.array(report['tiles'][b]['nominal'])
            key=(min(a,b),max(a,b))
            entry=original or dict(a=a,b=b,nominal_overlap=overlap(expected),status='no match',candidates=[])
            entry['search_radius_cells']=2
            entry['residual_search_completed']=True
            if results:
                entry['candidates'].extend(results)
                best=max(results,key=lambda r:(len(r['support']),r['inliers']))
                if entry['status']!='supported':
                    matrix=np.array(best['matrix'])
                    entry.update(best=best,matrix=matrix.tolist(),overlap=overlap(matrix),
                        rotation_deg=float(np.rad2deg(np.arctan2(matrix[1,0],matrix[0,0]))),
                        prior_error_mm=float(np.mean(np.linalg.norm(transform(CORNERS,matrix)-transform(CORNERS,expected),axis=1))/40),
                        skeleton=skeleton_agreement(masks[a],masks[b],matrix),status='candidate',
                        reference='estimated collection median; exploratory')
                    improved+=1
            pairs[key]=entry
    report['pairs']=list(pairs.values())
    report['tracks']=feature_tracks(report['tiles'],report['pairs'])
    report['coverage']=coverage_summary(count,report['pairs'])
    report['residual_search']=dict(radius_cells=2,compared=len(targets),pairs_with_fit=improved,
                                   reference='per-pixel collection median, not a measured blank')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    write_viewer(out,report)
    print(out,'coverage',report['coverage']['candidate_percent'],'residual fits',improved,
          'tracks',len(report['tracks']), 'nonstationary tracks',sum(not t['sensor_fixed_warning'] for t in report['tracks']),flush=True)


if __name__=='__main__':
    import sys
    cv2.setNumThreads(1)
    refine(Path(sys.argv[1]))
