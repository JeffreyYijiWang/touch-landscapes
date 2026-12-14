"""Write a standalone viewer for an exhaustive ArtFrame comparison run."""
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np


def write_viewer(out):
    with (out/'photos.csv').open(encoding='utf8',newline='') as f:
        photos = [[int(r['representative']),r['source'],r['video_frame_1based'],r.get('blank','unknown')] for r in csv.DictReader(f)]
    with (out/'pairs.csv').open(encoding='utf8',newline='') as f:
        pairs = [[r['result'],int(r['rgb_inliers']),int(r['normal_inliers']),int(r['depth_inliers']),
                  r['dx_panorama_px'],r['dy_panorama_px']] for r in csv.DictReader(f)]
    n = len(set(p[0] for p in photos))
    assert len(pairs)==n*(n-1)//2
    video_ids = {p[0] for p in photos if p[2]}
    matrix = np.full((n,n,3),(41,42,45),np.uint8)
    colors = [(41,42,45),(240,175,77),(56,168,185),(70,224,158)]
    i,j = np.triu_indices(n,1)
    candidates = (k for k,row in enumerate(pairs) if row[0]=='translation' and
                  ((i[k] in video_ids) != (j[k] in video_ids)))
    best = max(candidates,key=lambda k:(sum(v>0 for v in pairs[k][1:4]),sum(pairs[k][1:4])),default=None)
    initial = [int(i[best]),int(j[best])] if best is not None else [0,min(n-1,1)]
    values = [colors[sum(v>0 for v in row[1:4])] if row[0]=='translation' else
              (165,103,179) if row[0]=='disagreement' else colors[0] for row in pairs]
    matrix[i,j] = matrix[j,i] = values
    matrix[np.arange(n),np.arange(n)] = (175,178,184)
    bands = {}
    for k,source,frame,_ in photos:
        group = Path(source).parent.name if frame else Path(source).parent.parent.name
        bands.setdefault(group,k)
    side = max(720,n)
    canvas = Image.new('RGB',(side+175,side+112),'white')
    canvas.paste(Image.fromarray(matrix).resize((side,side),Image.Resampling.NEAREST),(160,40))
    draw = ImageDraw.Draw(canvas)
    draw.text((16,10),'Every pair of capture representatives | identical order on both axes',fill='black')
    last_label_y = 20
    for label,k in bands.items():
        p = round(k*side/n)
        draw.line((160+p,35,160+p,40),fill='black')
        text_y = max(40+p,last_label_y+15)
        draw.line((142,text_y+4,160,40+p),fill='black')
        draw.text((4,text_y),label,fill='black')
        last_label_y = text_y
    for k,(label,color) in enumerate(zip(['No match','1 channel','2 channels','3 channels','Disagreement'],colors+[(165,103,179)])):
        x = 20+k*150
        draw.rectangle((x,side+68,x+13,side+81),fill=color)
        draw.text((x+20,side+68),label,fill='black')
    canvas.save(out/'pair-matrix.png')
    data = json.dumps([n,photos,pairs],separators=(',',':')).replace('<','\\u003c')
    page = """<!doctype html><meta charset=utf-8><title>Compare ArtFrame captures</title>
<style>body{background:#1d1e20;color:#eee;font:16px system-ui;margin:2em auto;max-width:1500px;padding:0 20px}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}select,img{width:100%;box-sizing:border-box}a{color:#9ddafa}select{padding:8px}img{display:block;margin-top:10px}output{display:block;margin:1em 0;padding:12px;background:#303237}small{color:#ccc}</style>
<h1>Compare ArtFrame captures</h1><p>Select two stills or video frames. Each panel shows GelSight RGB and surface normals above relative depth and candidate wrinkle traces. Depth colors scale separately in each panel. Video fields use the paired calibration blank and a 960-pixel-wide sensor image before the cell crop. Still photos use their saved geometry.</p>
<section><div><label>Photo A<select id=a></select></label><small id=blankA></small><a id=linkA><img id=imgA></a></div>
<div><label>Photo B<select id=b></select></label><small id=blankB></small><a id=linkB><img id=imgB></a></div></section>
<output id=result></output><p>Translations use panorama pixels (12 px/mm nominal). Similar stationary gel patterns can also produce a match. Older stills without a paired blank use ungated wrinkle tracing.</p>
<a href="pair-matrix.png">Pair matrix</a> · <a href="index.html">Ranked translation candidates</a> · <a href="pairs.csv">All comparison results</a> · <a href="photos.csv">Frame inventory</a>
<script>const [n,photos,pairs]=DATA;
for(const el of [a,b]){const opts=document.createDocumentFragment();for(const [i,source,frame] of photos){opts.append(new Option(frame?source.split(/[\\\\/]/).slice(-2,-1)[0]+' · frame '+frame:source,i));}el.append(opts);el.onchange=show}
function show(){const ai=+a.value,bi=+b.value;for(const [id,im,link] of [[ai,imgA,linkA],[bi,imgB,linkB]]){im.src=link.href='previews/'+id+'-fields.jpg'}
for(const [el,label] of [[a,blankA],[b,blankB]])label.textContent='Calibration blank: '+photos[el.selectedIndex][3];
if(ai===bi){result.textContent='Same comparison input.';return}
const i=Math.min(ai,bi),j=Math.max(ai,bi),k=i*(2*n-i-1)/2+j-i-1;
const [status,r,no,d,x,y]=pairs[k], sign=ai===i?1:-1;
result.textContent=status+' · RGB inliers '+r+' · Normal inliers '+no+' · Depth inliers '+d+(x!==''?' · B relative to A: '+(sign*x)+', '+(sign*y)+' px':'')}
[a.value,b.value]=INITIAL;
const selected=new URLSearchParams(location.search);
for(const [key,el] of [['a',a],['b',b]]){const id=selected.get(key);if(id!==null && photos.some(p=>String(p[0])===id))el.value=id}
show()</script>"""
    page = page.replace('=INITIAL;', '='+json.dumps(initial)+';')
    (out/'compare.html').write_text(page.replace('=DATA;', '='+data+';'),encoding='utf8')


if __name__=='__main__':
    import sys
    write_viewer(Path(sys.argv[1]))
