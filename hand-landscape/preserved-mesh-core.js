// Exact subdivision by default; optional cubic B-spline surface is an artistic approximation.
export const PATCH_CELLS=16;
export const TRIANGLE_BUDGET=1_500_000;
export const SAMPLE_STEPS=[1,2,4,8];
export function samplingPlan(meta,step=4){
 const samples=SAMPLE_STEPS.includes(Number(step))?Number(step):4;
 const factor=samples*samples,triangles=meta.triangles*factor;
 return {samples,factor,width:(meta.width-1)*samples+1,height:(meta.height-1)*samples+1,
  triangles,budget:Math.max(TRIANGLE_BUDGET,triangles+1_000_000)};
}
function weights(meta,x,y){
 const ix=Math.min(meta.width-2,Math.max(0,Math.floor(x))),iy=Math.min(meta.height-2,Math.max(0,Math.floor(y)));
 const fx=x-ix,fy=y-iy,a=iy*meta.width+ix,b=a+1,c=a+meta.width,d=c+1;
 return fx+fy<=1?[[a,1-fx-fy],[b,fx],[c,fy]]:[[d,fx+fy-1],[c,1-fx],[b,1-fy]];
}
export function originalHeight(z,meta,x,y){return weights(meta,x,y).reduce((sum,[i,w])=>sum+z[i]*w,0)}
function cubicWeights(t){return [(1-t)**3/6,(3*t**3-6*t*t+4)/6,(-3*t**3+3*t*t+3*t+1)/6,t**3/6]}
function cubicDerivatives(t){return [-((1-t)**2)/2,1.5*t*t-2*t,-1.5*t*t+t+.5,t*t/2]}
export function smoothSample(z,meta,x,y){
 const ix=Math.floor(x),iy=Math.floor(y),u=x-ix,v=y-iy;
 const wx=cubicWeights(u),wy=cubicWeights(v),dx=cubicDerivatives(u),dy=cubicDerivatives(v);
 let height=0,gx=0,gy=0;
 for(let j=0;j<4;j++)for(let i=0;i<4;i++){
  const a=Math.min(meta.width-1,Math.max(0,ix+i-1)),b=Math.min(meta.height-1,Math.max(0,iy+j-1)),h=z[b*meta.width+a];
  height+=h*wx[i]*wy[j];gx+=h*dx[i]*wy[j];gy+=h*wx[i]*dy[j];
 }
 return {height,gx,gy};
}
export function originalNormals(z,meta){
 const n=new Float32Array(z.length*3),w=meta.width;
 const add=(ids,x,y)=>{for(const i of ids){n[i*3]+=x;n[i*3+1]+=y;n[i*3+2]+=1}};
 for(let y=0;y<meta.height-1;y++)for(let x=0;x<w-1;x++){
  const a=y*w+x,b=a+1,c=a+w,d=c+1;
  add([a,c,b],z[a]-z[b],z[c]-z[a]);add([b,c,d],z[c]-z[d],z[d]-z[b]);
 }
 for(let i=0;i<z.length;i++){const j=i*3,l=Math.hypot(n[j],n[j+1],n[j+2]);n[j]/=l;n[j+1]/=l;n[j+2]/=l}
 return n;
}
export function patchLayout(meta){
 const patches=[];
 for(let y=0;y<meta.height-1;y+=PATCH_CELLS)for(let x=0;x<meta.width-1;x+=PATCH_CELLS){
  const w=Math.min(PATCH_CELLS,meta.width-1-x),h=Math.min(PATCH_CELLS,meta.height-1-y);
  patches.push({id:patches.length,x,y,w,h,triangles:2*w*h});
 }
 return patches;
}
export function buildPreservedPatch(z,normals,meta,patch,factor,smooth=false){
 if(![1,4,16,64,100,1000].includes(factor))throw Error('Unsupported subdivision factor');
 if(z.length!==meta.width*meta.height)throw Error('Invalid original mesh grid');
 const n=factor===1000?10:Math.sqrt(factor),cols=patch.w*n+1,rows=patch.h*n+1,count=cols*rows;
 const faces=patch.triangles*n*n,capacity=factor===1000?count+faces*6:count;
 const p=new Float32Array(capacity*3),normal=new Float32Array(capacity*3),uv=new Float32Array(capacity*2);
 const base=new Uint32Array(faces*3);let out=0,used=count;
 for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
  const i=y*cols+x,gx=patch.x+x/n,gy=patch.y+y/n,ws=weights(meta,gx,gy);
  p.set([gx,-gy,ws.reduce((sum,[j,w])=>sum+z[j]*w,0)],i*3);
  for(let axis=0;axis<3;axis++)normal[i*3+axis]=ws.reduce((sum,[j,w])=>sum+normals[j*3+axis]*w,0);
  if(smooth){const s=smoothSample(z,meta,gx,gy),length=Math.hypot(s.gx,s.gy,1);p[i*3+2]=s.height;normal.set([-s.gx/length,s.gy/length,1/length],i*3)}
  const crop=meta.crop;
  uv.set([(crop.x+gx/(meta.width-1)*(crop.width-1))/(meta.capture_size[0]-1),1-(crop.y+gy/(meta.height-1)*(crop.height-1))/(meta.capture_size[1]-1)],i*2);
  if(x<cols-1&&y<rows-1){base.set([i,i+cols,i+1,i+1,i+cols,i+cols+1],out);out+=6}
 }
 let index=base;
 if(factor===1000){
  index=new Uint32Array(faces*10*3);out=0;const edges=new Map();
  const average=ids=>{const result=used++;for(const [array,stride] of [[p,3],[normal,3],[uv,2]])for(let axis=0;axis<stride;axis++)array[result*stride+axis]=ids.reduce((s,i)=>s+array[i*stride+axis],0)/ids.length;return result};
  const midpoint=(a,b)=>{const key=Math.min(a,b)*count+Math.max(a,b);if(!edges.has(key))edges.set(key,average([a,b]));return edges.get(key)};
  const triangle=(a,b,c)=>{index.set([a,b,c],out);out+=3};
  const fan=(a,b,c)=>{const g=average([a,b,c]);triangle(a,b,g);triangle(b,c,g);triangle(c,a,g)};
  // Four midpoint triangles: split the three corners into centroid fans (3+3+3+1).
  // This is exactly ten triangles, with all new points inside the original plane.
  for(let i=0;i<base.length;i+=3){const a=base[i],b=base[i+1],c=base[i+2],ab=midpoint(a,b),bc=midpoint(b,c),ca=midpoint(c,a);fan(a,ab,ca);fan(b,bc,ab);fan(c,ca,bc);triangle(ab,bc,ca)}
 }
 return {id:patch.id,factor,smooth,positions:p.slice(0,used*3),normals:normal.slice(0,used*3),uvs:uv.slice(0,used*2),indices:index};
}
export function choosePatchDetails(candidates,factor,baseTriangles,radius,budget=TRIANGLE_BUDGET,minimumFactor=1){
 const targets=new Map(candidates.map(p=>[p.id,minimumFactor]));let triangles=baseTriangles*minimumFactor;
 factor=Math.max(factor,minimumFactor);
 for(const p of [...candidates].sort((a,b)=>Number(b.foot)-Number(a.foot)||a.distance-b.distance)){
  if(!(p.foot||(p.visible&&p.distance<radius)))continue;
  const extra=p.triangles*(factor-minimumFactor);
  if(triangles+extra<=budget){targets.set(p.id,factor);triangles+=extra}
 }
 return {targets,triangles};
}
