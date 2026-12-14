// Exact rectangular linear assignment for the small browser collection (<= 500).
// This is a browser fallback, not a port of ShuffleSnap's native windowed solver.
export function snapGrid(points){
 const n=points.length;if(!n)return [];const width=Math.ceil(Math.sqrt(n*1.4)),height=Math.ceil(n/width),m=width*height;
 const xs=points.map(p=>p.x),ys=points.map(p=>p.y),minX=Math.min(...xs),minY=Math.min(...ys),sx=(width-1)/(Math.max(...xs)-minX||1),sy=(height-1)/(Math.max(...ys)-minY||1);
 const targets=points.map(p=>[(p.x-minX)*sx,(p.y-minY)*sy]);
 const u=new Float64Array(n+1),v=new Float64Array(m+1),p=new Int32Array(m+1),way=new Int32Array(m+1);
 for(let i=1;i<=n;i++){p[0]=i;let j0=0;const minv=new Float64Array(m+1).fill(Infinity),used=new Uint8Array(m+1);do{used[j0]=1;const i0=p[j0];let delta=Infinity,j1=0;for(let j=1;j<=m;j++)if(!used[j]){const x=(j-1)%width,y=Math.floor((j-1)/width),cur=(targets[i0-1][0]-x)**2+(targets[i0-1][1]-y)**2-u[i0]-v[j];if(cur<minv[j]){minv[j]=cur;way[j]=j0}if(minv[j]<delta){delta=minv[j];j1=j}}for(let j=0;j<=m;j++)if(used[j]){u[p[j]]+=delta;v[j]-=delta}else minv[j]-=delta;j0=j1}while(p[j0]!==0);do{const j1=way[j0];p[j0]=p[j1];j0=j1}while(j0!==0)}
 const out=new Array(n);for(let j=1;j<=m;j++)if(p[j])out[p[j]-1]={id:points[p[j]-1].id,x:(j-1)%width,y:Math.floor((j-1)/width)};return out;
}
