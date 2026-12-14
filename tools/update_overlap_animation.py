"""Add reversible 1.5 s rigid registration playback to the inspector template."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
p = root / 'tactile_atlas/overlap_viewer.html'
s = p.read_text(encoding='utf8')
if 'function rigidLerp' not in s:
    s = s.replace('<button id="fit">', '<button id="animateGraph">Animate alignment · 1.5 s</button><label>Alignment <input id="graphBlend" type="range" min="0" max="100" value="100"></label><button id="fit">')
    s = s.replace('<p id="metrics">', '<button id="animatePair">Replay slide · 1.5 s</button><label>Alignment <input id="pairBlend" type="range" min="0" max="100" value="100"></label><p id="metrics">')
    s = s.replace('function poses(){', 'function targetPoses(){')
    insert = r'''
// Interpolate translation and shortest-angle rotation, preserving rigid geometry.
function rigidLerp(a,b,t){
 const aa=Math.atan2(a[1][0],a[0][0]),bb=Math.atan2(b[1][0],b[0][0]);
 const angle=aa+Math.atan2(Math.sin(bb-aa),Math.cos(bb-aa))*t,c=Math.cos(angle),s=Math.sin(angle);
 return [[c,-s,a[0][2]+(b[0][2]-a[0][2])*t],[s,c,a[1][2]+(b[1][2]-a[1][2])*t],[0,0,1]];
}
function clippedOverlap(m){
 let polygon=corners.map(p=>point(m,p));
 for(const [axis,limit,sign] of [[0,0,1],[0,W,-1],[1,0,1],[1,H,-1]]){
   const output=[]; if(!polygon.length)break;
   for(let i=0;i<polygon.length;i++){
    const a=polygon[i],b=polygon[(i+1)%polygon.length],ia=sign*(a[axis]-limit)>=0,ib=sign*(b[axis]-limit)>=0;
    if(ia)output.push(a);
    if(ia!==ib){const t=(limit-a[axis])/(b[axis]-a[axis]);output.push([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]);}
   }polygon=output;
 }
 const area=Math.abs(polygon.reduce((s,a,i)=>{const b=polygon[(i+1)%polygon.length];return s+a[0]*b[1]-b[0]*a[1]},0))/2;
 return {polygon,a_percent:100*area/(W*H),b_percent:100*area/(W*H),iou_percent:100*area/(2*W*H-area)};
}
let graphProgress=1,pairProgress=1,animations={},frame=0;
function poses(){return targetPoses().map((m,i)=>rigidLerp(data.tiles[i].nominal,m,graphProgress))}
function tickAnimation(now){
 frame=0;
 for(const [kind,start] of Object.entries(animations)){
  const t=Math.min(1,(now-start)/1500),v=t*t*(3-2*t);
  if(kind==='graph')graphProgress=v;else pairProgress=v;
  $(kind+'Blend').value=Math.round(v*100);if(t===1)delete animations[kind];
 }
 render();if(Object.keys(animations).length)frame=requestAnimationFrame(tickAnimation);
}
function animate(kind){
 if(matchMedia('(prefers-reduced-motion: reduce)').matches){if(kind==='graph')graphProgress=1;else pairProgress=1;$(kind+'Blend').value=100;render();return;}
 if(kind==='graph')graphProgress=0;else pairProgress=0;
 animations[kind]=performance.now();if(!frame)frame=requestAnimationFrame(tickAnimation);
}
'''
    s = s.replace('function fit(){', insert+'\nfunction fit(){')
    s = s.replace('const ps=poses().flatMap', 'const ps=[...data.tiles.map(t=>t.nominal),...targetPoses()].flatMap')
    s = s.replace('select.value=active;render()}', "select.value=active;animate('pair');render()}")
    s = s.replace("m=$('pairMode').value==='feature'&&e.matrix?e.matrix:nominal;", "target=$('pairMode').value==='feature'&&e.matrix?e.matrix:nominal,m=rigidLerp(nominal,target,pairProgress);")
    s = s.replace('...corners.map(p=>point(m,p))]', '...corners.map(p=>point(nominal,p)),...corners.map(p=>point(target,p))]')
    s = s.replace("const ov=$('pairMode').value==='feature'&&e.overlap?e.overlap:e.nominal_overlap;", 'const ov=clippedOverlap(m);')
    s = s.replace("active=+$('pairSelect').value;render()", "active=+$('pairSelect').value;animate('pair');render()")
    s = s.replace("'features','pairMode','forestOnly'", "'features','forestOnly'")
    s = s.replace("$('placement').onchange=fit;", "$('placement').onchange=()=>{fit();animate('graph')};")
    s = s.replace("$('saveGraph').onclick", """$('animateGraph').onclick=()=>animate('graph');
$('animatePair').onclick=()=>animate('pair');
$('pairMode').onchange=()=>animate('pair');
for(const kind of ['graph','pair'])$(kind+'Blend').oninput=e=>{delete animations[kind];if(kind==='graph')graphProgress=+e.target.value/100;else pairProgress=+e.target.value/100;render()};
$('saveGraph').onclick""")
    p.write_text(s,encoding='utf8')

# Refresh existing reports without recalculating or changing their match evidence.
updated=[]
for report in (root/'captures').rglob('report.json'):
    if not (report.parent/'index.html').exists(): continue
    try: data=json.loads(report.read_text(encoding='utf8'))
    except (ValueError,OSError): continue
    if not all(k in data for k in ['tiles','pairs','size']):continue
    if not data['tiles'] or not all(k in data['tiles'][0] for k in ['nominal','pose']):continue
    (report.parent/'index.html').write_text(s.replace('/*DATA*/',json.dumps(data).replace('<',r'\u003c')),encoding='utf8')
    updated.append(str(report.parent.relative_to(root)))
print(json.dumps({'refreshed':updated}))
