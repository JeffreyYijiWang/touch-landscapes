"""Compare every native wrinkle trace with the co-located GS Mini TouchNet reconstruction."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


TOLERANCE_MM = .10
PANEL = (392,280)
INK = '#e8eeee'
MUTED = '#c3cbcd'
ORANGE = '#ff933a'
GREEN = (73,255,138)


def sample_line(points, closed, step_mm=.02):
    points = np.asarray(points,dtype=float)
    if closed:
        points = np.vstack([points,points[0]])
    cumulative = np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    length = float(cumulative[-1])
    count = max(1,int(np.ceil(length/step_mm)))
    positions = (np.arange(count)+.5)*length/count
    samples = np.column_stack([np.interp(positions,cumulative,axis) for axis in points.T])
    return samples,length


def nearby_valleys(mask, cell_mm):
    h,w = mask.shape
    px,py = np.array(cell_mm)/[w,h]
    rx,ry = np.ceil(TOLERANCE_MM/np.array([px,py])).astype(int)
    y,x = np.ogrid[-ry:ry+1,-rx:rx+1]
    disk = (x*x*px*px+y*y*py*py <= TOLERANCE_MM**2+1e-12)
    return cv2.dilate(mask.astype(np.uint8),disk.astype(np.uint8)).astype(bool)


def crop_box(points, cell_mm):
    lo,hi = points.min(axis=0),points.max(axis=0)
    width,height = cell_mm
    aspect = width/height
    extent = min(width,max(2.8,hi[0]-lo[0]+.8,(hi[1]-lo[1]+.8)*aspect))
    size = np.array([extent,extent/aspect])
    start = np.clip((lo+hi-size)/2,0,np.maximum(0,cell_mm-size))
    return np.r_[start,start+size]


@lru_cache
def font(size):
    try:
        return ImageFont.truetype('segoeui.ttf',size)
    except OSError:
        return ImageFont.load_default(size=size)


def image_crop(image, bounds, cell_mm, resample):
    box = bounds * np.tile(np.array(image.size)/cell_mm,2)
    box = np.clip(box,0,np.tile(image.size,2))
    return image.resize(PANEL,resample,box=tuple(box))


def draw_pair(path, info, points, closed, rgb, heat, valleys, cell_mm, limit):
    box = crop_box(points,cell_mm)
    coords = (points-box[:2])/(box[2:]-box[:2])*PANEL
    left = image_crop(rgb,box,cell_mm,Image.Resampling.BILINEAR)
    if heat is None:
        right = Image.new('RGB',PANEL,'#30363a')
        ImageDraw.Draw(right).text((18,110),'Paired CNN output unavailable',font=font(16),fill=INK)
    else:
        right = image_crop(heat,box,cell_mm,Image.Resampling.BILINEAR)
        right.paste(GREEN,(0,0,*PANEL),image_crop(valleys,box,cell_mm,Image.Resampling.NEAREST))
    line = [tuple(p) for p in coords]
    if closed:
        line.append(line[0])
    if len(line)>1:
        ImageDraw.Draw(left).line(line,fill=ORANGE,width=2)
    for panel in ([left,right] if heat is not None else [left]):
        draw = ImageDraw.Draw(panel)
        for x,y in ([coords[0]] if closed else [coords[0],coords[-1]]):
            draw.ellipse((x-4,y-4,x+4,y+4),outline='black',width=3)
            draw.ellipse((x-4,y-4,x+4,y+4),outline='white',width=1)
    sheet = Image.new('RGB',(828,421),'#192124')
    draw = ImageDraw.Draw(sheet)
    draw.text((16,7),f"Trace {info['trace']}   ·   Group {info['group']}   ·   Cell ({info['x']}, {info['y']})",
              font=font(20),fill=INK)
    draw.text((16,41),'GelSight RGB  /  native trace in orange',font=font(16),fill=MUTED)
    draw.text((420,41),'TouchNet height  /  accepted valleys in green',font=font(16),fill=MUTED)
    sheet.paste(left,(16,67))
    sheet.paste(right,(420,67))
    draw.text((16,355),f"Crop width {box[2]-box[0]:.2f} mm   ·   White rings locate the same trace",font=font(14),fill=MUTED)
    if heat is not None:
        bar = np.tile(np.arange(256,dtype=np.uint8),(10,1))
        palette = cv2.cvtColor(cv2.applyColorMap(bar,cv2.COLORMAP_MAGMA),cv2.COLOR_BGR2RGB)
        sheet.paste(Image.fromarray(palette).resize((128,9)),(422,363))
        draw.text((559,354),f'0 to {limit:.3g}  ·  relative CNN height',font=font(14),fill=MUTED)
        text = (f"{info['contact_fraction']:.1%} of trace passes the contact filter     ·     "
                f"{info['near_valley_fraction']:.1%} lies within {TOLERANCE_MM:.2f} mm of an accepted CNN valley")
    else:
        text = info['status']
    draw.text((16,386),text,font=font(16),fill=INK)
    sheet.save(path,compress_level=2)


def build(matrix, out):
    cnn = matrix.parent/'wrinkles-touchnet'
    network = json.loads((matrix/'network.json').read_text(encoding='utf8'))
    summary = json.loads((cnn/'analysis.json').read_text(encoding='utf8'))
    with (cnn/'per-capture.csv').open(newline='',encoding='utf8') as f:
        reports = {row['capture']:row for row in csv.DictReader(f)}
    cell_mm = np.array(network['cell_mm'],dtype=float)
    by_cell = defaultdict(list)
    for trace in network['traces']:
        by_cell[tuple(trace['cell'])].append(trace)
    # One color scale across all cells. All numeric comparisons use the original floats.
    samples = []
    for cell in network['cells']:
        stem = cell['capture']
        if reports[stem]['status']=='processed':
            with np.load(cnn/'fields'/f'{stem}.npz') as blob:
                samples.append(blob['height'][::4,::4].ravel())
    values = np.concatenate(samples) if samples else np.zeros(1)
    high = float(np.percentile(values,99.5)) or float(values.max())
    images = out/'pairs'
    images.mkdir()
    records = []
    for cell in network['cells']:
        x,y = cell['cell']
        stem = cell['capture']
        status = reports[stem]['status']
        heat = valley_image = None
        if status=='processed':
            with np.load(cnn/'fields'/f'{stem}.npz') as blob:
                z,contact,valley = (blob[name] for name in ('height','contact','valley'))
            if z.shape!=(240,320) or contact.shape!=z.shape or valley.shape!=z.shape or not np.isfinite(z).all():
                raise ValueError(f'Invalid TouchNet fields for {stem}')
            if int(valley.sum())!=int(reports[stem]['valley_pixels']):
                raise ValueError(f'Valley mask differs from the CNN report for {stem}')
            near = nearby_valleys(valley,cell_mm)
            scaled = np.uint8(np.clip(z/max(high,1e-12),0,1)*255)
            heat = Image.fromarray(cv2.cvtColor(cv2.applyColorMap(scaled,cv2.COLORMAP_MAGMA),cv2.COLOR_BGR2RGB))
            valley_image = Image.fromarray(valley.astype(np.uint8)*255)
        with Image.open(matrix/'tiles'/f"{cell['tag']}-rgb.png") as inp:
            rgb = inp.convert('RGB')
        for trace in by_cell[x,y]:
            points = np.asarray(trace['xy_mm'])-cell['origin_mm']
            samples,length = sample_line(points,trace['closed'])
            row = dict(trace=trace['id'],group=trace['group'],x=x,y=y,capture=stem,length_mm=round(length,4),
                       contact_fraction=None,near_valley_fraction=None,height_median_relative=None,status=status)
            if heat is not None:
                wh = np.array(z.shape[::-1])
                ix,iy = np.clip(np.floor(samples/cell_mm*wh).astype(int),0,wh-1).T
                row.update(contact_fraction=float(contact[iy,ix].mean()),
                           near_valley_fraction=float(near[iy,ix].mean()),
                           height_median_relative=float(np.median(z[iy,ix])))
            draw_pair(images/f"trace-{trace['id']}.png",row,points,trace['closed'],rgb,heat,valley_image,cell_mm,high)
            records.append(row)
    records.sort(key=lambda row:row['trace'])
    with (out/'per-trace.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=['trace','group','x','y','capture','length_mm','contact_fraction',
                                              'near_valley_fraction','height_median_relative','status'])
        writer.writeheader()
        writer.writerows(records)
    catalog = dict(traces=records,model_sha256=summary['model_sha256'],color_max=high,
                   cell_count=len(network['cells']),tolerance_mm=TOLERANCE_MM)
    template = Path(__file__).with_name('gsmini_comparison.html').read_text(encoding='utf8')
    (out/'index.html').write_text(template.replace('/*DATA*/',json.dumps(catalog,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
    return records


def write_comparison(matrix):
    from .wrinkle_matrix import write_viewer
    dest = matrix/'gsmini-comparison'
    if dest.exists():
        dest = matrix/('gsmini-comparison-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    with tempfile.TemporaryDirectory(dir=matrix) as tmp:
        stage = Path(tmp)/'report'
        stage.mkdir()
        records = build(matrix,stage)
        stage.rename(dest)
    write_viewer(matrix,json.loads((matrix/'network.json').read_text(encoding='utf8')),dest.name)
    return dest,records


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix',type=Path)
    folder,records = write_comparison(parser.parse_args().matrix)
    print(f'{len(records)} trace comparisons in {folder}')
