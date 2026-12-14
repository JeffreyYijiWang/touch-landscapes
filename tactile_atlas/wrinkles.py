"""Offline candidate wrinkle valleys on captured tiles, before stitching or gap fill."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .motion import Settings
from .touchnet import cnn_height
from .native_gel import cell_view, contact_mask


PAPER = 'https://doi.org/10.1002/adhm.202504402'
TOUCHNET = 'https://doi.org/10.5281/zenodo.18462608'


def thin(binary):
    """Zhang-Suen thinning; keep connected troughs one pixel wide."""
    img = np.pad(binary.astype(np.uint8),1)
    while True:
        changed = False
        for step in (0,1):
            p = (img[:-2,1:-1],img[:-2,2:],img[1:-1,2:],img[2:,2:],img[2:,1:-1],
                 img[2:,:-2],img[1:-1,:-2],img[:-2,:-2])
            count = sum(p)
            turns = sum((p[i]==0).astype(np.uint8)*p[(i+1)%8] for i in range(8))
            north,east,south,west = p[::2]
            if step==0:
                protect = north*east*south | east*south*west
            else:
                protect = north*east*west | north*south*west
            core = img[1:-1,1:-1]
            remove = (core==1)&(count>=2)&(count<=6)&(turns==1)&(protect==0)
            if remove.any():
                core[remove] = 0
                changed = True
        if not changed:
            return img[1:-1,1:-1].astype(bool)


def analyze(height, width_mm=14., height_mm=10., contact=None):
    z = np.asarray(height,dtype=np.float32)
    if z.ndim!=2 or not np.isfinite(z).all():
        raise ValueError('Expected a finite two-dimensional height field')
    h,w = z.shape
    px,py = width_mm/w,height_mm/h
    # Gaussian high-pass half-amplitude wavelength of 3.85 mm.
    sigma = 3.85*np.sqrt(np.log(2))/(np.sqrt(2)*np.pi)
    smooth = cv2.GaussianBlur(z,(0,0),.7)
    detrended = smooth-cv2.GaussianBlur(smooth,(0,0),sigma/px,sigmaY=sigma/py)
    y,x = np.indices(z.shape,dtype=np.float32)
    valleys = np.zeros(z.shape,bool)
    for degrees in range(0,180,30):
        theta = np.deg2rad(degrees)
        dx = float(np.cos(theta)*max(px,py)/px)
        dy = float(np.sin(theta)*max(px,py)/py)
        def flank(sign):
            return cv2.remap(detrended,x+sign*dx,y+sign*dy,cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        valleys |= (flank(-1)>detrended)&(flank(1)>detrended)
    valid = (x*px>=.77)&((w-1-x)*px>=.77)&(y*py>=.77)&((h-1-y)*py>=.77)
    if contact is not None:
        if contact.shape != z.shape:
            raise ValueError('Contact mask must align with the height field')
        valid &= contact
    valley = thin(valleys&valid)
    rx,ry = int(np.ceil(.23/px)),int(np.ceil(.23/py))
    yy,xx = np.ogrid[-ry:ry+1,-rx:rx+1]
    disk = ((xx*px)**2+(yy*py)**2<=.23**2).astype(np.uint8)
    local = cv2.dilate(detrended,disk)-detrended
    # Suppress weak camera texture and dot-like pits. A trough should curve
    # more strongly across its width than along its length.
    dyy,dyx = np.gradient(np.gradient(detrended,py,axis=0),py,px)
    dxx = np.gradient(np.gradient(detrended,px,axis=1),px,axis=1)
    half_trace = .5*(dxx+dyy)
    spread = np.hypot(.5*(dxx-dyy),dyx)
    noise = z-smooth
    mad = np.median(np.abs(noise-np.median(noise)))
    valley &= (half_trace+spread>2*np.abs(half_trace-spread)) & (local>4*1.4826*mad)
    _,labels,stats,_ = cv2.connectedComponentsWithStats(valley.astype(np.uint8),8)
    elongated = np.maximum(stats[:,cv2.CC_STAT_WIDTH]*px,stats[:,cv2.CC_STAT_HEIGHT]*py)>=.4
    elongated[0] = False
    valley = elongated[labels]
    return valley,local[valley]


def overlay(rgb, mask):
    marked = rgb.copy()
    marked[mask] = np.round(.3*rgb[mask]+.7*np.array([255,85,40])).astype(np.uint8)
    return marked


def save_png(path,img):
    if not cv2.imwrite(str(path),img):
        raise OSError(f'Could not write {path}')

def later_blank_mask(rgb, blank):
    """Align stationary gel texture and remove a constant RGB exposure offset."""
    def texture(img):
        gray = cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype(np.float32)
        return gray-cv2.GaussianBlur(gray,(0,0),3)

    h,w = rgb.shape[:2]
    window = cv2.createHanningWindow((w,h),cv2.CV_32F)
    shift,response = cv2.phaseCorrelate(texture(blank),texture(rgb),window)
    if not np.isfinite([*shift,response]).all() or response < .35 or max(map(abs,shift)) > 3:
        return None,response
    transform = np.float32([[1,0,shift[0]],[0,1,shift[1]]])
    aligned = cv2.warpAffine(blank,transform,(w,h),borderMode=cv2.BORDER_REPLICATE)
    diff = rgb.astype(np.float32)-aligned
    diff -= np.median(diff,axis=(0,1))
    change = cv2.GaussianBlur(np.max(np.abs(diff),axis=2),(3,3),0)
    mid = np.median(change)
    threshold = max(4.,mid+4*1.4826*np.median(np.abs(change-mid)))
    return change>threshold,response


def process(out, report, model=None, external_blank=None):
    archive = out/'captures'
    if external_blank and model:
        raise ValueError('TouchNet requires the original paired reference')
    destination = out/('wrinkles-external-blank' if external_blank else 'wrinkles-touchnet' if model else 'wrinkles')
    external = None
    if external_blank:
        bgr_blank = cv2.imread(str(external_blank))
        if bgr_blank is None:
            raise ValueError(f'Could not read full-camera reference {external_blank}')
        external = cv2.cvtColor(bgr_blank,cv2.COLOR_BGR2RGB)
    destination.mkdir(exist_ok=True)
    overlays = destination/'overlays'
    overlays.mkdir(exist_ok=True)
    fields = destination/'fields'
    if model:
        fields.mkdir(exist_ok=True)
    entries = json.loads((archive/'index.json').read_text())
    placements = {p['capture']:p for p in report['placement']}
    grid = Settings().full_grid()
    ppm = report['pixels_per_mm']
    pano = np.zeros((round(grid.max_x*ppm),round(grid.max_y*ppm),3),np.uint8)
    net = cv2.dnn.readNetFromONNX(str(model)) if model else None
    results = []
    for entry in entries:
        stem = entry['id']
        row = dict(capture=stem,x_index=entry['cell'][0],y_index=entry['cell'][1],
                   panorama_member=int(stem in placements),status='processed',
                   valley_pixels=0,p80_relative=None,background='no matched blank',
                   changed_fraction=None,analysis_width=None,analysis_height=None,alignment_response=None)
        results.append(row)
        bgr = cv2.imread(str(archive/'gelsight'/(stem+'.png')))
        if bgr is None:
            raise ValueError(f'Could not read GelSight RGB for {stem}')
        meta = json.loads((archive/'metadata'/(stem+'.json')).read_text())
        rgb = cell_view(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),meta)
        h,w = rgb.shape[:2]
        scale = min(1., 960/w)
        size = (320,240) if net is not None else (round(w*scale),round(h*scale))
        row['analysis_width'],row['analysis_height'] = size
        small = cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
        contact = None
        with np.load(archive/'geometry'/(stem+'.npz')) as data:
            if 'untouched_rgb' in data:
                blank = cell_view(data['untouched_rgb'],meta)
                if blank.shape != rgb.shape:
                    raise ValueError(f'Blank dimensions differ from capture in {stem}')
                blank = cv2.resize(blank,size,interpolation=cv2.INTER_AREA)
                contact = contact_mask(small,blank,meta.get('blank_noise_dn',3.))
                row['background'] = 'matched RGB subtraction'
                row['changed_fraction'] = float(contact.mean())
            elif external is not None:
                settings = json.loads(meta['calibration'])
                crop = settings.get('crop',{})
                if crop != dict(x=.1,y=.1,w=.8,h=.8) or not settings.get('source','').startswith('camera:'):
                    row['status'] = 'incompatible capture settings'
                    (overlays/(stem+'.png')).unlink(missing_ok=True)
                    continue
                eh,ew = external.shape[:2]
                x,y = round(.1*ew),round(.1*eh)
                ref = external[y:y+round(.8*eh),x:x+round(.8*ew)]
                contact,response = later_blank_mask(small,cv2.resize(ref,size,interpolation=cv2.INTER_AREA))
                row['alignment_response'] = float(response)
                if contact is None:
                    row['status'] = 'later blank alignment rejected'
                    (overlays/(stem+'.png')).unlink(missing_ok=True)
                    continue
                row['background'] = 'registered later blank (exploratory)'
                row['changed_fraction'] = float(contact.mean())
            if net is not None:
                if contact is None:
                    row['status']='missing matched untouched RGB'
                    (overlays/(stem+'.png')).unlink(missing_ok=True)
                    (fields/(stem+'.npz')).unlink(missing_ok=True)
                    continue
                depth = cnn_height(net,small,blank)
            else:
                depth = cv2.resize(cell_view(data['depth'],meta),size,interpolation=cv2.INTER_AREA)
        mask,values = analyze(depth,grid.cell_height,grid.cell_width,contact)
        if net is not None and stem in placements:
            np.savez_compressed(fields/(stem+'.npz'),height=depth,contact=contact,valley=mask)
        row['valley_pixels'] = len(values)
        row['p80_relative'] = float(np.percentile(values,80)) if len(values) else None
        mask = cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
        img = overlay(rgb,mask)
        bgr_overlay = cv2.cvtColor(img,cv2.COLOR_RGB2BGR)
        save_png(overlays/(stem+'.png'),bgr_overlay)
        if stem in placements:
            # Only display examined tiles. Keep analysis off mosaic seams and synthetic fill.
            left,top = placements[stem]['top_left_px']
            tile = cv2.resize(bgr_overlay,(round(grid.cell_height*ppm),round(grid.cell_width*ppm)),
                              interpolation=cv2.INTER_AREA)
            h,w = tile.shape[:2]
            x0,y0 = max(0,left),max(0,top)
            x1,y1 = min(pano.shape[1],left+w),min(pano.shape[0],top+h)
            if x1 > x0 and y1 > y0:
                pano[y0:y1,x0:x1] = tile[y0-top:y1-top,x0-left:x1-left]
    with (destination/'per-capture.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    panorama_path = destination/'valley-panorama.png'
    preview_path = destination/'preview.png'
    if any(row['panorama_member'] and row['status']=='processed' for row in results):
        save_png(panorama_path,pano)
        save_png(preview_path,cv2.resize(pano,None,fx=1/3,fy=1/3,interpolation=cv2.INTER_AREA))
    else:
        panorama_path.unlink(missing_ok=True)
        preview_path.unlink(missing_ok=True)
    # Section 2.4, group means of participant-level P80 depths, in micrometres.
    (destination/'study-reference.csv').write_text(
        'site,pre1_mean_p80_um,pre2_mean_p80_um,post_mean_p80_um\n'
        'palm,19.10,18.77,13.90\nwrist,16.73,16.34,11.33\nelbow,29.88,29.05,18.57\n')
    summary = dict(source=PAPER,model_source=TOUCHNET if model else 'saved GelSight reconstruction',
                   units='relative CNN height' if model else 'GelSight solver units',
                   processed=sum(r['status']=='processed' for r in results),total=len(results),
                   background_subtracted=sum(r['background']=='matched RGB subtraction' for r in results),
                   treatment_conditions='unlabeled',radius_mm=.23,detrending_wavelength_mm=3.85,
                   label='candidate valleys; local texture, sensor noise and gel marks can also produce troughs')
    if model:
        summary['model_sha256'] = hashlib.sha256(Path(model).read_bytes()).hexdigest()
    if external_blank:
        summary.update(external_blank=str(Path(external_blank).resolve()),
                       external_blank_sha256=hashlib.sha256(Path(external_blank).read_bytes()).hexdigest(),
                       later_blank_accepted=sum(r['background'].startswith('registered later') for r in results))
    (destination/'analysis.json').write_text(json.dumps(summary,indent=2))
    return summary


def compare(before, after, filename):
    """Pair user-designated sessions by cell, retaining acquisition-setting mismatches."""
    def load(folder):
        rows = {}
        with (folder/'per-capture.csv').open(newline='',encoding='utf8') as f:
            for row in csv.DictReader(f):
                if row['panorama_member']=='1':
                    rows[int(row['x_index']),int(row['y_index'])] = row
        return rows,json.loads((folder/'analysis.json').read_text())

    a,meta_a = load(before)
    b,meta_b = load(after)
    if (before.resolve()==after.resolve() or meta_a['model_source']!=meta_b['model_source']
            or meta_a.get('model_sha256')!=meta_b.get('model_sha256')):
        raise ValueError('Choose distinct sessions analyzed with the same height estimator')
    def signature(folder,row):
        path = folder.parent/'captures'/'metadata'/(row['capture']+'.json')
        record = json.loads(path.read_text())
        return record['calibration'], record.get('model'), record.get('saved_wh')
    with filename.open('w',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['x_index','y_index','pre_capture','post_capture','pre_p80','post_p80',
                         'post_minus_pre','status'])
        for cell in sorted(a.keys()|b.keys()):
            pre,post = a.get(cell,{}),b.get(cell,{})
            low,high = pre.get('p80_relative',''),post.get('p80_relative','')
            change = ''
            status = 'missing capture or eligible valleys'
            if low and high:
                if signature(before,pre)==signature(after,post):
                    change = float(high)-float(low)
                    status = 'paired by machine cell; contact conditions unverified'
                else:
                    status = 'different acquisition settings'
            writer.writerow([*cell,pre.get('capture',''),post.get('capture',''),low,high,change,status])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reconstruction',type=Path)
    parser.add_argument('--touchnet',type=Path,help='converted GS Mini checkpoint; requires a paired untouched RGB')
    parser.add_argument('--before',type=Path,help='before-treatment reconstruction to compare with this after session')
    parser.add_argument('--external-blank',type=Path,help='full-frame later reference for a separate exploratory saved-depth overlay')
    args = parser.parse_args()
    if args.external_blank and (args.before or args.touchnet):
        parser.error('Use an external blank with standalone saved-depth analysis')
    print(process(args.reconstruction,json.loads((args.reconstruction/'reconstruction.json').read_text()),args.touchnet,args.external_blank))
    if args.before:
        name = 'wrinkles-touchnet' if args.touchnet else 'wrinkles'
        after = args.reconstruction/name
        compare(args.before/name,after,after/'paired-before-after.csv')

