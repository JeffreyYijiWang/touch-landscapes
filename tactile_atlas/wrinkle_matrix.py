"""Offline edge overlays, eight-neighbor comparisons and inferred wrinkle connections."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .motion import Settings
from .native_gel import cell_view
from .wrinkle_edges import CROSS_CELL_GAP_MM, Thresholds, crease_edges, sensor_pattern, recurrent_votes, trace_paths, connect_traces


COLORS = {'candidates':(255,132,41), 'repeat':(38,219,229), 'links':(244,75,168)}
BASES = ('rgb','normal','depth')


def save_layer(path, mask, color):
    layer = Image.new('RGBA',(mask.shape[1],mask.shape[0]),(*color,255))
    layer.putalpha(Image.fromarray(mask.astype(np.uint8)*255))
    layer.save(path)


def group_traces(traces, links):
    groups = {t['id']:t['id'] for t in traces}
    def root(key):
        while groups[key]!=key:
            groups[key] = groups[groups[key]]
            key = groups[key]
        return key
    for link in links:
        a,b = root(link['a']),root(link['b'])
        groups[max(a,b)] = min(a,b)
    for trace in traces:
        trace['group'] = root(trace['id'])


def compare_endpoints(traces, pairs):
    ends = {}
    for trace in traces:
        if not trace['closed']:
            points = trace['xy_mm']
            ends.setdefault(tuple(trace['cell']),[]).extend((points[0],points[-1]))
    for pair in pairs:
        a = ends.get(tuple(pair['a']))
        b = ends.get(tuple(pair['b']))
        closest = None
        if a and b:
            # Query each end's nearest neighbor without allocating a full distance matrix.
            distances,_ = cv2.batchDistance(np.float32(a),np.float32(b),cv2.CV_32F,
                                            normType=cv2.NORM_L2,K=1)
            closest = round(float(distances.min()),4)
        pair['closest_endpoint_gap_mm'] = closest


def build(root, report, out, thresholds=Thresholds()):
    from .reconstruct import neighbor_pairs, registration_evidence, stitch_features
    tiles_dir = out/'tiles'
    tiles_dir.mkdir()
    archive = root/'captures'
    grid = Settings().full_grid()
    cells = {tuple(p['cell']):p for p in report['placement']}
    neighbors = list(neighbor_pairs(cells))
    known = {(tuple(p['a']),tuple(p['b'])):p for p in report['neighbors']}
    need_features = {c for pair in neighbors if pair not in known for c in pair}
    sift = cv2.SIFT_create(nfeatures=900,contrastThreshold=.01)
    features,tiles = {},{}
    width,height = grid.cell_height,grid.cell_width
    # Compare the same camera-relative coordinates in legacy and native captures.
    metadata = {}
    source_sizes = []
    for cell,p in cells.items():
        stem = p['capture']
        meta = json.loads((archive/'metadata'/f'{stem}.json').read_text())
        metadata[cell] = meta
        with Image.open(archive/'gelsight'/f'{stem}.png') as img:
            source_sizes.append(meta.get('cell_roi_xywh',[0,0,*img.size])[2:])
    w,h = min(640,min(s[0] for s in source_sizes)),min(480,min(s[1] for s in source_sizes))
    pitch = np.array([width/w,height/h])
    ppm = report['pixels_per_mm']
    low,high = report['depth_color_range']
    for cell in sorted(cells):
        stem = cells[cell]['capture']
        meta = metadata[cell]
        def resized(field):
            return cv2.resize(cell_view(field,meta),(w,h),interpolation=cv2.INTER_AREA)
        full = cv2.imread(str(archive/'gelsight'/f'{stem}.png'))
        if full is None:
            raise ValueError(f'Missing RGB image for {stem}')
        rgb = cv2.cvtColor(resized(full),cv2.COLOR_BGR2RGB)
        with np.load(archive/'geometry'/f'{stem}.npz') as data:
            depth,normals = data['depth'].astype(np.float32,copy=False),data['normals'].astype(np.float32,copy=False)
            if depth.shape!=full.shape[:2] or normals.shape!=full.shape:
                raise ValueError(f'Unaligned geometry in {stem}')
            if cell in need_features:
                channels = stitch_features(cell_view(full,meta),cell_view(depth,meta),cell_view(normals,meta),sift)
                x,y = meta['position'][:2]
                origin = np.array([grid.max_y-y-width/2,grid.max_x-x-height/2])*ppm
                features[cell] = dict(channels=channels,origin=origin,cell=cell)
            z,n = resized(depth),resized(normals)
            n /= np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8)
            blank = resized(data['untouched_rgb']) if 'untouched_rgb' in data else None
        if not np.isfinite(z).all() or not np.isfinite(n).all():
            raise ValueError(f'Nonfinite geometry in {stem}')
        mask,theta,evidence = crease_edges(rgb,z,n,blank,width,height,thresholds)
        tag = f'x{cell[0]:02d}_y{cell[1]:02d}'
        gray = np.clip((z-low)*(255/max(high-low,1e-6)),0,255).astype(np.uint8)
        color_z = cv2.cvtColor(cv2.applyColorMap(gray,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
        for name,img in zip(BASES,(rgb,np.uint8((n.clip(-1,1)+1)*127.5),color_z)):
            Image.fromarray(img).save(tiles_dir/f'{tag}-{name}.png')
            save_layer(tiles_dir/f'{tag}-{name}-edges.png',evidence[name],(255,220,84))
        tiles[cell] = dict(tag=tag,capture=stem,mask=mask,pattern=sensor_pattern(mask,theta,max(pitch)),
                           votes=np.zeros((h,w),np.uint8),neighbors=0,paired_blank=blank is not None,
                           origin=np.array(cells[cell]['top_left_px'])/ppm)

    pairs = []
    for a,b in neighbors:
        one,two = tiles[a],tiles[b]
        edge = known.get((a,b)) or registration_evidence(features[a],features[b])
        votes_a = recurrent_votes(one['mask'],one['pattern'],two['pattern'])
        votes_b = recurrent_votes(two['mask'],two['pattern'],one['pattern'])
        one['votes'] += votes_a
        two['votes'] += votes_b
        one['neighbors'] += 1
        two['neighbors'] += 1
        pairs.append(dict(a=a,b=b,registration=edge['method'],inliers=edge.get('channel_inliers',{}),
                          recurrent_a_px=int(votes_a.sum()),recurrent_b_px=int(votes_b.sum())))

    traces,records = [],[]
    for cell,tile in tiles.items():
        mask = tile['mask']
        repeat = mask & (tile['votes']>=max(2,(tile['neighbors']+1)//2))
        candidate = np.zeros_like(mask)
        for points,closed in trace_paths(mask & ~repeat,pitch,thresholds.min_extent_mm):
            indices = points.astype(int)
            candidate[indices[:,1],indices[:,0]] = True
            traces.append(dict(id=len(traces)+1,cell=cell,closed=closed,xy_mm=tile['origin']+(points+.5)*pitch))
        for name,m in [('candidates',candidate),('repeat',repeat)]:
            save_layer(tiles_dir/f"{tile['tag']}-{name}.png",m,COLORS[name])
        records.append(dict(cell=cell,tag=tile['tag'],capture=tile['capture'],neighbors=tile['neighbors'],
                            candidate_px=int(candidate.sum()),recurring_px=int(repeat.sum()),
                            paired_blank=tile['paired_blank'],origin_mm=tile['origin'].tolist()))
    links = connect_traces(traces)
    group_traces(traces,links)
    for tr in traces:
        coords = tr['xy_mm'].astype(np.float32)
        tr['xy_mm'] = cv2.approxPolyDP(coords,.012,tr['closed']).reshape(-1,2).round(4).tolist()
    for pair in pairs:
        pair['links'] = sum({tuple(k['cell_a']),tuple(k['cell_b'])}=={pair['a'],pair['b']} for k in links)
    median = np.median(list(tiles),axis=0)
    center = min(tiles,key=lambda c:(-tiles[c]['neighbors'],np.linalg.norm(np.array(c)-median),c))
    result = dict(grid=report['grid'],cell_mm=[width,height],analysis_wh=[w,h],center=center,
                  cells=records,pairs=pairs,traces=traces,links=links,cross_cell_gap_mm=CROSS_CELL_GAP_MM,
                  thresholds=asdict(thresholds),
                  frame='panorama coordinates in mm, right and down from upper left',
                  method='Canny edges in RGB, signed normal slopes and float depth; signed depth valleys; tangent continuation',
                  geometry_source='observed cell crops; normal and depth share the same optical measurement')
    write_outputs(out,result)
    return result


def write_outputs(out, data):
    compare_endpoints(data['traces'],data['pairs'])
    (out/'network.json').write_text(json.dumps(data,separators=(',',':')),encoding='utf8')
    with (out/'neighbor-pairs.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['a_x','a_y','b_x','b_y','placement_evidence','rgb_inliers','normal_inliers','depth_inliers',
                         'a_pixels_recur_in_b','b_pixels_recur_in_a','inferred_links','closest_endpoint_gap_mm'])
        for p in data['pairs']:
            writer.writerow([*p['a'],*p['b'],p['registration'],*(p['inliers'].get(k,0) for k in BASES),
                             p['recurrent_a_px'],p['recurrent_b_px'],p['links'],p['closest_endpoint_gap_mm']])
    draw_outputs(out,data)


def draw_outputs(out, data):
    cells = {tuple(c['cell']):c for c in data['cells']}
    nx,ny = data['grid']
    def font(size):
        try:
            return ImageFont.truetype('DejaVuSans.ttf',size)
        except OSError:
            return ImageFont.load_default(size=size)

    def render_grid(base, xs, ys, cw, ch, title, filename):
        board = Image.new('RGB',(60+len(ys)*cw,90+len(xs)*ch),'#141a1e')
        draw = ImageDraw.Draw(board)
        draw.text((15,10),title,font=font(24),fill='white')
        for label, name, left in [('Candidate trace','candidates',18),('Sensor recurrence','repeat',230),
                                  ('Inferred continuation','links',460)]:
            if name=='links':
                for offset in (0,8,16):
                    draw.line((left+offset,55,left+offset+4,55),fill=COLORS[name],width=3)
            else:
                draw.line((left,55,left+21,55),fill=COLORS[name],width=3)
            draw.text((left+30,44),label,font=font(16),fill='#d4dee1')
        for j,y in enumerate(ys):
            draw.text((60+(j+.5)*cw,78),f'Y {y}',anchor='mm',font=font(13),fill='#c1ccd0')
        for i,x in enumerate(xs):
            draw.text((28,90+(i+.5)*ch),f'X {x}',anchor='mm',font=font(13),fill='#c1ccd0')
            for j,y in enumerate(ys):
                ox,oy = 60+j*cw,90+i*ch
                draw.rectangle((ox,oy,ox+cw-2,oy+ch-2),fill='#21292d')
                if (x,y) not in cells:
                    continue
                tile = cells[x,y]
                prefix = out/'tiles'/tile['tag']
                size = (cw-2,ch-2)
                with Image.open(f'{prefix}-{base}.png') as src:
                    thumb = src.convert('RGB').resize(size,Image.Resampling.LANCZOS)
                for name in ('repeat','candidates'):
                    with Image.open(f'{prefix}-{name}.png') as layer:
                        alpha = np.asarray(layer.getchannel('A'))
                    alpha = cv2.dilate(alpha,np.ones((3,3),np.uint8))
                    alpha = cv2.resize(alpha,size,interpolation=cv2.INTER_AREA)
                    thumb.paste(COLORS[name],(0,0,*size),Image.fromarray(alpha))
                board.paste(thumb,(ox,oy))
        for link in data['links']:
            a = cells[tuple(link['cell_a'])]
            b = cells[tuple(link['cell_b'])]
            if any(t['cell'][0] not in xs or t['cell'][1] not in ys for t in (a,b)):
                continue
            def grid_point(xy, tile):
                x,y = tile['cell']
                uv = (np.array(xy)-tile['origin_mm'])/data['cell_mm']
                return np.array([60+ys.index(y)*cw,90+xs.index(x)*ch])+uv*[cw-2,ch-2]
            start,end = [grid_point(point,tile) for point,tile in zip(link['xy_mm'],(a,b))]
            steps = max(1,int(np.ceil(np.linalg.norm(end-start)/4)))
            for i in range(0,steps,2):
                draw.line((tuple(start+(end-start)*i/steps),tuple(start+(end-start)*min(i+1,steps)/steps)),
                          fill=COLORS['links'],width=2)
        board.save(out/filename)
    for base in BASES:
        render_grid(base,range(nx-1,-1,-1),range(ny-1,-1,-1),138,100,
                    f'Wrinkle candidates on {base.upper()}   |   {len(cells)} captured cells',f'matrix-{base}.png')
    x,y = data['center']
    render_grid('rgb',range(x+1,x-2,-1),range(y+1,y-2,-1),300,220,
                f'GelSight wrinkle candidates around cell ({x}, {y})','neighborhood.png')
    svg = ET.Element('svg',xmlns='http://www.w3.org/2000/svg',
                     viewBox=f"0 0 {Settings().max_y} {Settings().max_x}")
    for tr in data['traces']:
        xy = tr['xy_mm'] + ([tr['xy_mm'][0]] if tr['closed'] else [])
        line = ET.SubElement(svg,'polyline',points=' '.join(f'{x:.3f},{y:.3f}' for x,y in xy),
                             fill='none',stroke='#de7020',**{'stroke-width':'.055'})
        ET.SubElement(line,'title').text = f"Trace {tr['id']} · group {tr['group']} · cell {tr['cell']}"
    for link in data['links']:
        (x1,y1),(x2,y2) = link['xy_mm']
        ET.SubElement(svg,'line',x1=str(x1),y1=str(y1),x2=str(x2),y2=str(y2),stroke='#d92483',
                      **{'stroke-width':'.075','stroke-dasharray':'.10 .07'})
    ET.ElementTree(svg).write(out/'wrinkle-network.svg',encoding='utf-8')
    write_viewer(out,data)


def write_viewer(out, data, comparison=None):
    template = Path(__file__).with_name('wrinkle_matrix.html').read_text(encoding='utf8')
    if comparison:
        from urllib.parse import quote
        path = quote(comparison)+'/index.html'
        template = template.replace('<!--comparison-->',f'<a id="cnnComparison" href="{path}" data-page="{path}">Compare with GS Mini TouchNet</a>')
    (out/'index.html').write_text(template.replace('/*DATA*/',json.dumps(data,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')


def write_matrix(root, report, thresholds=Thresholds()):
    folder = root/'wrinkle-matrix'
    if folder.exists():
        folder = root/('wrinkle-matrix-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/'matrix'
        stage.mkdir()
        result = build(root,report,stage,thresholds)
        stage.rename(folder)
    return folder,result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reconstruction',type=Path)
    parser.add_argument('--edge-percent',type=int,default=65)
    parser.add_argument('--prominence-percent',type=int,default=60)
    parser.add_argument('--min-extent-mm',type=float,default=.15)
    args = parser.parse_args()
    root = args.reconstruction
    report = json.loads((root/'reconstruction.json').read_text())
    path,data = write_matrix(root,report,Thresholds(args.edge_percent,args.prominence_percent,args.min_extent_mm))
    from .stitch_diagram import write_stitch_diagram
    write_stitch_diagram(root,report,matrix_folder=path.name)
    print(f"{path} - {len(data['traces'])} traces, {len(data['links'])} links, {len(data['pairs'])} neighbor pairs")
