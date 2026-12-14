"""Compare all original ArtFrame exposures and video frames, including cross-session pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from .native_gel import native_fields, cell_roi, cell_view, contact_mask
from .reconstruct import match_neighbors, stitch_features
from .wrinkles import analyze, overlay
from .photo_pair_viewer import write_viewer

WEIGHTS = Path(__file__).resolve().parents[1]/'vendor/gelsight/gelsight_p5/models/nnmini_mlp_weights.bin'


def compare(root, out, row_folders=None):
    out.mkdir(parents=True, exist_ok=True)
    previews = out/'previews'
    previews.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    sift = cv2.SIFT_create(nfeatures=900, contrastThreshold=.01)
    features, labels, observations, videos = [], [], [], []

    def add(label, image, depth, normals, blank, noise):
        index = len(labels)
        features.append(stitch_features(image, depth, normals, sift))
        thumb = cv2.resize(image, (160,120), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(previews/f'{index}.jpg'), thumb):
            raise OSError('Could not save comparison preview')
        scale = min(1, 960/image.shape[1])
        size = (round(image.shape[1]*scale),round(image.shape[0]*scale))
        def resize(field):
            return cv2.resize(field,size,interpolation=cv2.INTER_AREA)
        bgr,z,n = map(resize,(image,depth,normals))
        rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        contact = contact_mask(rgb,resize(blank),noise) if blank is not None else None
        valleys,_ = analyze(z,contact=contact)
        lo,hi = np.percentile(z,[1,99])
        color = cv2.applyColorMap(np.uint8(np.clip((z-lo)/max(hi-lo,1e-8),0,1)*255),cv2.COLORMAP_TURBO)
        panels = (bgr,np.uint8((n[:,:,::-1].clip(-1,1)+1)*127.5),color,overlay(rgb,valleys)[:,:,::-1])
        sheet = np.vstack((np.hstack(panels[:2]),np.hstack(panels[2:])))
        if not cv2.imwrite(str(previews/f'{index}-fields.jpg'),sheet):
            raise OSError('Could not save RGB, normals, depth and wrinkle panel')
        labels.append(label)
        return index

    for row_number, folder in enumerate(row_folders or [], 1):
        meta = json.loads((folder/'recording.json').read_text())
        blank = cv2.cvtColor(cv2.imread(str(folder/'untouched.png')), cv2.COLOR_BGR2RGB)
        roi = dict(cell_roi_xywh=cell_roi(blank.shape))
        for column, path in enumerate(sorted((folder/'frames').glob('*.png')), 1):
            image = cv2.imread(str(path))
            depth = np.load(folder/'depth'/f'{path.stem}.npy')
            normals = cv2.imread(str(folder/'normals'/path.name))[:,:,::-1].astype(np.float32)/127.5-1
            index = add(f'Row {row_number}, frame {column}',
                        *(cell_view(f,roi) for f in (image,depth,normals)),
                        cell_view(blank,roi),meta.get('blank_noise_dn',3.))
            observations.append([index,str(path.relative_to(root)),column,
                                 str([column-1,row_number-1]),'paired'])

    for path in ([] if row_folders is not None else sorted(root.rglob('capture.json'))):
        folder = path.parent
        record = json.loads(path.read_text())
        if 'cell' not in record or not (folder/'rgb.png').exists():
            continue
        with np.load(folder/'geometry.npz') as geo:
            fields = [cv2.imread(str(folder/'rgb.png')), geo['depth'], geo['normals']]
            blank = cell_view(geo['untouched_rgb'],record) if 'untouched_rgb' in geo else None
        index = add(str(folder.relative_to(root)), *(cell_view(f, record) for f in fields),
                    blank,record.get('blank_noise_dn',3.))
        observations.append([index, labels[index], '', str(record['cell']), 'paired' if blank is not None else 'unavailable'])
    print('Still photos:', len(labels), flush=True)
    for video in ([] if row_folders is not None else sorted((root/'videos').glob('*/recording.mkv'))):
        folder = video.parent
        meta = json.loads((folder/'recording.json').read_text())
        sw, sh = meta['source_wh']
        x,y,w,h = meta['crop_xywh']
        # Keep the full sensor coordinate system for the normal model at comparison resolution.
        size = (min(sw,960), round(sh*min(sw,960)/sw))
        def scaled(v, axis):
            return round(v*size[axis]/(sw,sh)[axis])
        left,top = scaled(x,0),scaled(y,1)
        width,height = scaled(x+w,0)-left,scaled(y+h,1)-top
        blank = cv2.cvtColor(cv2.resize(cv2.imread(str(folder/'untouched.png')), size,
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        roi = dict(cell_roi_xywh=cell_roi(blank.shape))
        seen = {}
        count = 0
        cmd = ['ffmpeg','-v','error','-nostdin','-i',str(video),'-map','0:v:0','-vf',
               f'scale={width}:{height}:flags=area','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
        with (out/(folder.name+'.log')).open('wb') as err, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc:
            while True:
                data = proc.stdout.read(width*height*3)
                if len(data) != width*height*3:
                    break
                count += 1
                key = hashlib.sha256(data).digest()
                if key not in seen:
                    rgb = blank.copy()
                    rgb[top:top+height,left:left+width] = np.frombuffer(data,np.uint8).reshape(height,width,3)
                    depth,normals = native_fields(rgb, blank, WEIGHTS, meta['regularization'])
                    seen[key] = add(f'{folder.name} frame {count}', *(cell_view(f,roi) for f in
                                    (rgb[:,:,::-1], depth, normals)),cell_view(blank,roi),meta.get('blank_noise_dn',3.))
                observations.append([seen[key],str(video.relative_to(root)),count,'','paired'])
            code = proc.wait()
        videos.append(dict(session=folder.name,decoded=count,distinct=len(seen),decoder_exit=code))
        print(videos[-1],flush=True)

    def write_csv(name, header, rows):
        with (out/name).open('w',newline='',encoding='utf8') as fp:
            writer = csv.writer(fp)
            writer.writerow(header)
            writer.writerows(rows)
    write_csv('photos.csv',['representative','source','video_frame_1based','grid_cell','blank'],observations)
    (out/'videos.json').write_text(json.dumps(videos,indent=2))
    def evaluate(pair):
        a,b = pair
        votes = {k:match_neighbors(v, features[b][k], use_position=False)
                 for k,v in features[a].items()}
        shifts = np.array([v[0] for v in votes.values() if v is not None])
        agree = len(shifts) and np.max(np.linalg.norm(shifts[:,None]-shifts[None,:],axis=2)) <= 2.5
        xy = np.round(np.median(shifts,axis=0),2) if agree else ['','']
        status = 'translation' if agree else ('disagreement' if len(shifts) else 'no match')
        return [a,b,status,*[votes[k][1] if votes[k] else 0 for k in ('rgb','normal','depth')],*xy]

    matched = []
    n = len(features)
    with (out/'pairs.csv').open('w',newline='') as fp, ThreadPoolExecutor(max_workers=6) as pool:
        writer = csv.writer(fp)
        writer.writerow(['a','b','result','rgb_inliers','normal_inliers','depth_inliers','dx_panorama_px','dy_panorama_px'])
        for a in range(n):
            for row in pool.map(evaluate, ((a,b) for b in range(a+1,n))):
                writer.writerow(row)
                if row[2]=='translation':
                    matched.append(row)
            fp.flush()
            if a%25==0: print('Compared representative',a,'of',n,flush=True)
    import html
    def photo(i):
        return f'<a href="previews/{i}-fields.jpg"><img loading="lazy" src="previews/{i}.jpg"></a><br>{html.escape(labels[i])}'
    matched.sort(key=lambda r:(sum(v>0 for v in r[3:6]),sum(r[3:6])),reverse=True)
    with (out/'index.html').open('w',encoding='utf8') as f:
        f.write('<meta charset=utf-8><title>ArtFrame photo comparisons</title><style>body{font:16px system-ui;max-width:1050px;margin:2em auto}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:left}</style><h1>ArtFrame photo comparisons</h1>')
        f.write(f'<p>{len(observations)} photos and timeline frames · {n} representatives · {n*(n-1)//2:,} distinct pairs · {len(matched):,} translation candidates. <a href="compare.html">Compare any two photos</a>.</p>')
        f.write('<p>Video repeats at comparison resolution share a representative. Each original frame maps to a row in <a href="photos.csv">photos.csv</a>. Look up its two representative IDs in <a href="pairs.csv">pairs.csv</a>. Equal IDs mean identical comparison input within that clip.</p><p>Ranked by agreeing channels, then inliers. Gel texture can match across unrelated contacts. These are image translations, not measured probe positions.</p><table><tr><th>Photo A<th>Photo B<th>RGB<th>Normal<th>Depth<th>Shift (px)')
        for a,b,_,r,no,d,x,y in matched:
            f.write(f'<tr><td>{photo(a)}<td>{photo(b)}<td>{r}<td>{no}<td>{d}<td>{x}, {y}')
        f.write('</table>')
    write_viewer(out)
    print('Finished',len(observations),n,len(matched),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    compare(args.captures,args.output)
