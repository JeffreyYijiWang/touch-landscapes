"""Draw the cell-pair graph directly from the reconstruction's registration audit."""
import io
import json
from urllib.parse import quote

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def write_stitch_diagram(out, report, matrix_folder=None):
    xs, ys = report['grid']
    cells = {tuple(p['cell']): p['capture'] for p in report['placement']}
    edges = report['neighbors']
    matched = sum(e['method'] == 'feature translation' for e in edges)
    ink, paper, green, amber = '#172c35', '#fafaf7', '#08744c', '#a46223'
    fig = Figure(figsize=(12, 8), facecolor=paper)
    ax = fig.add_axes([.075, .105, .89, .72], facecolor=paper)
    ax.set(xlim=(ys-.4,-.6), ylim=(-.65,xs-.35), xticks=range(ys), yticks=range(xs),
           xlabel='Y cell index   (increases to the left)', ylabel='X cell index')
    ax.tick_params(length=0, colors=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.055,.935,'Cell stitching graph',fontsize=23,weight='bold',color=ink)
    fig.text(.055,.891,f'{len(cells)} captured cells   /   {len(edges)} neighboring pairs tested'
             f'   /   {matched} accepted feature matches',fontsize=12,color=ink)
    for index, edge in enumerate(edges):
        (x,y),(nx,ny) = edge['a'],edge['b']
        ok = edge['method'] == 'feature translation'
        ax.plot([y,ny],[x,nx],color=green if ok else amber,
                lw=2.8 if ok else 1.4,ls='-' if ok else '--',gid=f'edge-{index}')
    for x in range(xs):
        for y in range(ys):
            if (x,y) in cells:
                ax.text(y,x,f'{x},{y}',ha='center',va='center',fontsize=8.4,color='white',
                        bbox=dict(boxstyle='round,pad=.32',facecolor=ink,edgecolor='none'),
                        gid=f'cell-{x}-{y}')
            else:
                ax.plot(y,x,'o',ms=3.5,mfc='none',mec='#bcbab6')
    handles = [Line2D([],[],color=green,lw=2.8,label='Accepted feature match'),
               Line2D([],[],color=amber,ls='--',label='Tested; machine placement'),
               Line2D([],[],ls='',marker='o',mfc='none',mec='#aaa',label='No capture')]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.048,.873),ncol=3,frameon=False)
    fig.savefig(out/'stitch-neighbors.png',dpi=155)
    buf = io.StringIO()
    with mpl.rc_context({'svg.fonttype':'none'}):
        fig.savefig(buf,format='svg')
    svg = buf.getvalue()
    graph = svg[svg.index('<svg'):]
    payload = json.dumps({'cells':{f'{x},{y}': name for (x,y),name in cells.items()},'edges':edges})
    html = INSPECTOR.replace('<!--graph-->',graph).replace('/*report*/',payload.replace('<',r'\u003c'))
    matrix_link = (f'<p><a href="{quote(matrix_folder)}/index.html">Wrinkle overlays and 3 × 3 comparisons</a></p>'
                   if matrix_folder else '')
    if (out/'overlap-study/index.html').exists():
        matrix_link += '<p><a href="overlap-study/index.html">Rotated images, feature matches and overlap percentages</a></p>'
    html = html.replace('<!--matrix-link-->',matrix_link)
    (out/'stitch-neighbors.html').write_text(html,encoding='utf8')


INSPECTOR = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cell stitching graph</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#fafaf7;color:#172c35;font:16px system-ui}
main{display:grid;grid-template-columns:minmax(0,3fr) minmax(260px,1fr);max-width:1600px;margin:auto}
svg{width:100%;height:auto}aside{padding:24px;align-self:start;background:#fff;border-left:1px solid #ddd}
h2{margin:0 0 8px;font-size:22px}h3{font-size:15px;margin:16px 0 6px}
button{margin:2px;padding:6px 10px;border:1px solid #aaa;border-radius:4px;background:#fff;cursor:pointer}
button[aria-pressed=true]{background:#172c35;color:white}aside img{width:100%;max-width:240px;display:block}
g[role=button]{cursor:pointer}g.active path,g[role=button]:focus path{stroke:#1578cf;stroke-width:2.5px}
g.near path{stroke:#539bcc;stroke-width:1.4px}g.dim{opacity:.16}
@media(max-width:800px){main{grid-template-columns:1fr}aside{border-left:0;border-top:1px solid #ddd}}
</style>
<main><section><!--graph--></section><aside><h2 id="heading">Inspect a cell</h2>
<p id="hint">Select a labeled cell to see its capture and every neighboring pair tested.</p>
<!--matrix-link-->
<div id="panel"></div></aside></main>
<script>
const report=/*report*/;
const panel=document.getElementById('panel');
function add(parent,tag,text){
  const el=document.createElement(tag); el.textContent=text; parent.append(el); return el;
}
function thumbnail(parent,id){
  const img=add(parent,'img',''); img.src='captures/gelsight/'+encodeURIComponent(report.cells[id])+'.png';
  img.alt='GelSight RGB for cell '+id;
}
function inspect(id){
  panel.replaceChildren();
  document.getElementById('heading').textContent='Cell ('+id+')';
  document.getElementById('hint').textContent='Indices are (X, Y).';
  thumbnail(panel,id);
  const neighbors=[];
  report.edges.forEach((edge,k)=>{
    const a=edge.a.join(','), b=edge.b.join(',');
    const near=id===a||id===b;
    document.getElementById('edge-'+k).classList.toggle('dim',!near);
    if(near)neighbors.push({id:id===a?b:a,edge});
  });
  Object.keys(report.cells).forEach(key=>{
    const node=document.getElementById('cell-'+key.replace(',','-'));
    node.classList.toggle('active',key===id);
    node.classList.toggle('near',neighbors.some(n=>n.id===key));
  });
  add(panel,'h3',neighbors.length+' neighboring pairs tested');
  const detail=document.createElement('div');
  const buttons=neighbors.map(n=>{
    const btn=add(panel,'button','('+n.id+')');
    btn.onclick=()=>{
      buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
      detail.replaceChildren();
      add(detail,'h3','('+id+') ↔ ('+n.id+')');
      if(n.edge.method==='feature translation'){
        add(detail,'p','Accepted feature match · '+n.edge.inliers+' inliers');
        add(detail,'p','Translation from ('+n.edge.a+') to ('+n.edge.b+') in panorama pixels: '+n.edge.vector_px.join(', '));
      } else add(detail,'p','No accepted feature match. The reconstruction used machine coordinates.');
      if(n.edge.channel_inliers){
        add(detail,'p',Object.entries(n.edge.channel_inliers).map(([name,count])=>name.toUpperCase()+' '+count).join(' · ')+' inliers');
        if(n.edge.used_channels)add(detail,'p','Accepted evidence from '+n.edge.used_channels.join(', '));
        if(n.edge.reason)add(detail,'p',n.edge.reason);
      }
      thumbnail(detail,n.id);
    };
    return btn;
  });
  panel.append(detail);
  if(buttons.length)buttons[0].click();
}
Object.keys(report.cells).forEach(id=>{
  const node=document.getElementById('cell-'+id.replace(',','-'));
  node.setAttribute('role','button');node.setAttribute('tabindex','0');node.setAttribute('aria-label','Inspect cell '+id);
  node.onclick=()=>inspect(id);
  node.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();inspect(id)}};
});
</script></html>"""
