import { existsSync } from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import crypto from 'node:crypto';
import vm from 'node:vm';
import * as THREE from 'three';
import * as core from '../public/landscape/preserved-mesh-core.js';
const dir=new URL('../public/landscape/assets/imported/',import.meta.url);
if (!existsSync(new URL('manifest.json', dir))) {
  test.skip('preserved-mesh archive integration (local archive required)', () => {});
} else {
const manifest=JSON.parse(await fs.readFile(new URL('manifest.json',dir),'utf8'));
async function heights(meta){const b=await fs.readFile(new URL(meta.z,dir));return new Float64Array(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength))}

for(const meta of manifest.meshes)test(`${meta.id}: original shape survives all whole-surface sample grids and local subdivision`,async()=>{
 const obj=await fs.readFile(new URL(meta.original,dir)),image=await fs.readFile(new URL(meta.color,dir));
 assert.equal(crypto.createHash('sha256').update(obj).digest('hex'),meta.obj_sha256);
 assert.equal(crypto.createHash('sha256').update(image).digest('hex'),meta.color_sha256);
 const z=await heights(meta),vertices=obj.toString().split('\n').filter(l=>l.startsWith('v ')).map(l=>l.split(/\s+/).slice(1).map(Number));
 assert.equal(vertices.length,76800);for(let i=0;i<z.length;i++)assert.equal(vertices[i][2],z[i]);
 const normals=core.originalNormals(z,meta),patch={id:0,x:143,y:116,w:2,h:2,triangles:8};
 for(const factor of [1,4,16,64,100,1000]){
  const data=core.buildPreservedPatch(z,normals,meta,patch,factor);
  assert.equal(data.indices.length/3,8*factor);
  assert.ok(data.indices.every(i=>i<data.positions.length/3));assert.ok(data.normals.every(Number.isFinite));
  for(let i=0;i<data.positions.length;i+=3){
   const [x,y,height]=data.positions.slice(i,i+3);
   assert.ok(Math.abs(height-core.originalHeight(z,meta,x,-y))<.00003,'New point remains on original triangle plane within Float32 rounding');
  }
  let totalArea=0;
  for(let i=0;i<data.indices.length;i+=3){
   const [a,b,c]=data.indices.slice(i,i+3).map(j=>j*3),p=data.positions;
   const area=((p[b]-p[a])*(p[c+1]-p[a+1])-(p[b+1]-p[a+1])*(p[c]-p[a]))/2;
   assert.ok(area>0,'Winding stays positive and triangles do not degenerate');totalArea+=area;
   const cx=(p[a]+p[b]+p[c])/3,cy=(p[a+1]+p[b+1]+p[c+1])/3,cz=(p[a+2]+p[b+2]+p[c+2])/3;
   assert.ok(Math.abs(cz-core.originalHeight(z,meta,cx,-cy))<.00003,'Triangle interiors cannot bridge original creases');
  }
  assert.ok(Math.abs(totalArea-4)<1e-5,'No gaps or added surface area in XY');
 }
});

test('subdivision budget retains original faces and gives priority to the walking patch',()=>{
 const patches=core.patchLayout(manifest.meshes[0]);assert.equal(patches.reduce((n,p)=>n+p.triangles,0),152482);
 const candidates=patches.map(p=>({...p,distance:p.id,visible:true,foot:p.id===250}));
 for(const factor of [1,100,1000]){
  const plan=core.choosePatchDetails(candidates,factor,152482,5000);
  assert.ok(plan.triangles<=core.TRIANGLE_BUDGET);assert.equal(plan.targets.get(250),factor);
  assert.equal([...plan.targets.values()].length,patches.length);
 }
});

test('whole-surface grids retain every patch within their complete sampling budget',()=>{
 const meta=manifest.meshes[0],patches=core.patchLayout(meta);
 for(const step of [1,2,4,8]){
  const s=core.samplingPlan(meta,step);
  assert.equal(s.width,319*step+1);assert.equal(s.height,239*step+1);
  assert.equal(s.triangles,2*(s.width-1)*(s.height-1));
  for(const extra of [1,100,1000]){
   const candidates=patches.map(p=>({...p,distance:p.id,visible:true,foot:p.id===250}));
   const plan=core.choosePatchDetails(candidates,extra,meta.triangles,5000,s.budget,s.factor);
   assert.ok(plan.triangles<=s.budget);
   assert.ok([...plan.targets.values()].every(f=>f>=step*step),'Entire mesh retains selected density, even when local refinement is off');
   assert.equal(plan.triangles,patches.reduce((n,p)=>n+p.triangles*plan.targets.get(p.id),0));
  }
 }
 assert.equal(core.samplingPlan(meta,8).triangles,9_758_848);
});

test('original mesh supports uniform 1000× scale, reverse walking and asynchronous patch replacement',async()=>{
 const meta=manifest.meshes[0],z=await heights(meta),workers=[];
 class FakeWorker{
  constructor(){this.jobs=[];workers.push(this)}
  postMessage(data){if(data.type==='init'){this.z=new Float64Array(data.z);this.meta=data.meta;this.normals=core.originalNormals(this.z,this.meta)}else this.jobs.push(data)}
  deliver(){const job=this.jobs.shift();if(job)this.onmessage({data:{...core.buildPreservedPatch(this.z,this.normals,this.meta,job.patch,job.factor,job.smooth),generation:job.generation}})}
  terminate(){this.terminated=true}
 }
 const context=vm.createContext({console,URL,setTimeout,Float64Array,Worker:FakeWorker,fetch:async url=>url.endsWith('manifest.json')?{ok:true,json:async()=>manifest}:{ok:true,arrayBuffer:async()=>z.buffer}});
 const module=new vm.SourceTextModule(await fs.readFile(new URL('../public/landscape/preserved-mesh.js',import.meta.url),'utf8'),{context,initializeImportMeta:m=>m.url=new URL('../public/landscape/preserved-mesh.js',import.meta.url).href});
 await module.link(specifier=>{const values=specifier==='three'?{...THREE,TextureLoader:class{async loadAsync(){return new THREE.Texture()}}}:core;return new vm.SyntheticModule(Object.keys(values),function(){for(const [k,v]of Object.entries(values))this.setExport(k,v)},{context})});
 await module.evaluate();const terrain=await module.namespace.loadPreservedMesh(meta.id),group=terrain.group,root=new THREE.Group();root.add(group);group.rotation.x=-Math.PI/2;root.scale.setScalar(1000);root.updateMatrixWorld(true);
 assert.equal(terrain.patches.reduce((n,p)=>n+p.mesh.geometry.index.count/3,0),152482);
 const x=157.36*1000,y=119.42*1000,height=terrain.floorAt(x,y);
 const hit=new THREE.Raycaster(new THREE.Vector3(x,100000,y),new THREE.Vector3(0,-1,0)).intersectObjects(group.children,false)[0];assert.ok(Math.abs(height-hit.point.y)<.01);
 const originalVertices=group.children[0].geometry.attributes.position.array.slice();
 group.scale.z=12;root.updateMatrixWorld(true);
 assert.ok(Math.abs(terrain.floorAt(x,y)-height*12)<.001,'Walking height follows Z exaggeration');
 const deepHit=new THREE.Raycaster(new THREE.Vector3(x,100000,y),new THREE.Vector3(0,-1,0)).intersectObjects(group.children,false)[0];assert.ok(Math.abs(terrain.floorAt(x,y)-deepHit.point.y)<.02);
 root.rotation.x=Math.PI;root.updateMatrixWorld(true);assert.ok(Math.abs(terrain.floorAt(x,-y)+height*12)<.001,'Flipped side uses exaggerated depth');
 assert.deepEqual(group.children[0].geometry.attributes.position.array,originalVertices,'Original samples remain recoverable');
 group.scale.z=1;root.updateMatrixWorld(true);assert.ok(Math.abs(terrain.floorAt(x,-y)+height)<.001);

 const box=new THREE.Box3().setFromObject(root).getSize(new THREE.Vector3());assert.equal(Math.round(box.x),319000);assert.equal(Math.round(box.z),239000);
 root.rotation.x=0;root.scale.setScalar(1);root.updateMatrixWorld(true);const camera=new THREE.PerspectiveCamera(55,1,.1,10000);camera.position.set(157,10,119);camera.lookAt(157,0,119);
 terrain.factor=1000;terrain.update(camera,1000);assert.equal(workers[0].jobs.length,1);assert.ok(terrain.patches.every(p=>p.factor===1));workers[0].deliver();assert.ok(terrain.patches.some(p=>p.factor===1000));
 assert.ok(Math.abs(terrain.floorAt(157.36,119.42)-height/1000)<.00001,'Refinement never changes the walking surface');
 terrain.update(camera,1300);terrain.factor=1;terrain.update(camera,1600);workers[0].deliver();assert.ok(terrain.patches.every(p=>p.factor===1),'Stale fine result is discarded');
 terrain.samples=4;terrain.update(camera,1900);
 assert.ok(terrain.patches.every(p=>p.factor===1),'Original mesh remains usable while samples load');
 // Simulate a background tab with no animation frames after the initial plan.
 for(let i=0;i<terrain.patches.length;i++)workers[0].deliver();
 assert.ok(terrain.patches.every(p=>p.factor===16),'Every patch, including offscreen patches, reaches chosen density');
 assert.equal(terrain.patches.reduce((n,p)=>n+p.mesh.geometry.index.count/3,0),2_439_712);
 assert.match(terrain.stats(),/300\/300 patches ready/);
 assert.ok(Math.abs(terrain.floorAt(157.36,119.42)-height/1000)<.00001,'Higher sampling preserves collision surface');
 const denseRay=new THREE.Raycaster(new THREE.Vector3(157.36,1000,119.42),new THREE.Vector3(0,-1,0)).intersectObjects(group.children,false)[0];
 assert.ok(Math.abs(denseRay.point.y-height/1000)<.00001,'Rendered dense surface matches the original floor');
 terrain.samples=8;terrain.update(camera,10000);terrain.samples=1;terrain.update(camera,10300);workers[0].deliver();
 assert.ok(terrain.patches.every(p=>p.factor===1),'Lowering density releases buffers and rejects obsolete high-density work');
 terrain.smooth=true;terrain.samples=4;terrain.update(camera,11000);
 const oldGeometry=terrain.patches[0].mesh.geometry;
 for(let i=0;i<terrain.patches.length-1;i++)workers[0].deliver();
 assert.equal(terrain.activeSmooth,false);assert.equal(terrain.patches[0].mesh.geometry,oldGeometry,'No mixed original/smooth patch seams while loading');
 workers[0].deliver();assert.equal(terrain.activeSmooth,true);assert.ok(terrain.patches.every(p=>p.factor===16));
 const sx=157.36,sy=119.42;
 const smoothRay=new THREE.Raycaster(new THREE.Vector3(sx,1000,sy),new THREE.Vector3(0,-1,0)).intersectObjects(group.children,false)[0];
 assert.ok(Math.abs(smoothRay.point.y-terrain.floorAt(sx,sy))<1e-5,'Smooth walking follows the actual rendered triangles');
 root.rotation.x=Math.PI;group.scale.z=12;root.scale.setScalar(1000);root.updateMatrixWorld(true);
 const flippedRay=new THREE.Raycaster(new THREE.Vector3(sx*1000,100000,-sy*1000),new THREE.Vector3(0,-1,0)).intersectObjects(group.children,false)[0];
 assert.ok(Math.abs(flippedRay.point.y-terrain.floorAt(sx*1000,-sy*1000))<.02,'Smooth underside and depth exaggeration share collision geometry');
 terrain.samples=8;terrain.update(camera,12000);workers[0].deliver();terrain.samples=4;terrain.update(camera,13000);workers[0].deliver();
 assert.ok(terrain.patches.every(p=>p.factor===16),'Cancelled staged density does not replace the active surface');
 terrain.smooth=false;terrain.samples=1;terrain.factor=1;terrain.update(camera,14000);
 for(let i=0;i<terrain.patches.length;i++)workers[0].deliver();
 assert.equal(terrain.activeSmooth,false);assert.ok(terrain.patches.every(p=>p.factor===1),'Exact triangles remain recoverable');
 terrain.dispose();assert.ok(workers[0].terminated);
});
}

test('cubic surface has continuous analytic gradients and matching patch boundaries',()=>{
 const meta={width:8,height:8,crop:{x:0,y:0,width:8,height:8},capture_size:[8,8]};
 const z=Float64Array.from({length:64},(_,i)=>Math.sin(i%8)+Math.cos(Math.floor(i/8)*.7));
 for(const x of [2,3,4,5]){
  const a=core.smoothSample(z,meta,x-1e-7,3.2),b=core.smoothSample(z,meta,x+1e-7,3.2);
  assert.ok(Math.abs(a.height-b.height)<1e-6);assert.ok(Math.abs(a.gx-b.gx)<1e-6);
 }
 const a=core.buildPreservedPatch(z,core.originalNormals(z,meta),meta,{id:0,x:1,y:1,w:2,h:2,triangles:8},16,true);
 const b=core.buildPreservedPatch(z,core.originalNormals(z,meta),meta,{id:1,x:3,y:1,w:2,h:2,triangles:8},16,true);
 for(let row=0;row<9;row++)for(const attr of ['positions','normals'])assert.deepEqual(a[attr].slice((row*9+8)*3,(row*9+9)*3),b[attr].slice(row*9*3,(row*9+1)*3));
 const min=Math.min(...z),max=Math.max(...z);
 for(let y=0;y<7;y+=.13)for(let x=0;x<7;x+=.13){const s=core.smoothSample(z,meta,x,y);assert.ok(s.height>=min-1e-8&&s.height<=max+1e-8,'Convex spline does not overshoot source range')}
});
