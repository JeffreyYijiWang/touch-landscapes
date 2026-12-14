import { existsSync } from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import vm from 'node:vm';
import * as THREE from 'three';
import * as core from '../public/landscape/cell-terrain-core.js';
const base=new URL('../public/wrinkle-landscape/assets/cells/',import.meta.url);
if (!existsSync(new URL('manifest.json', base))) {
  test.skip('cell-terrain archive integration (local archive required)', () => {});
} else {
const catalog=JSON.parse(await fs.readFile(new URL('manifest.json',base),'utf8'));
const meta=catalog.cells.find(c=>c.index===11);
const bytes=await fs.readFile(new URL(meta.height,base));
const field=new Uint16Array(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));

test('all catalog fields match their captures, stay finite, and include an untouched reference',async()=>{
  assert.equal(catalog.cells.length,31);
  for(const c of catalog.cells){
    assert.ok(c.blank_reference);assert.deepEqual(c.source_pixels,[3280,2464]);
    assert.equal((await fs.stat(new URL(c.height,base))).size,c.field_pixels[0]*c.field_pixels[1]*2);
    assert.ok((await fs.stat(new URL(c.color,base))).size>0);
  }
});
test('million-triangle geometry has valid indices, matching tile edges and real displacement',()=>{
  assert.equal(core.MAX_SURFACE_TRIANGLES,991232);
  const a=core.buildTile(field,meta,2,3,88),b=core.buildTile(field,meta,3,3,88);
  assert.equal(a.indices.length/3,2*88*88+8*88);
  assert.ok(a.positions.some((x,i)=>i%3===2&&x<-.01));
  assert.ok(a.positions.every(Number.isFinite));assert.ok(a.normals.every(Number.isFinite));
  assert.ok(a.indices.every(x=>x<a.positions.length/3));
  for(let y=0;y<89;y++){
    const ai=(y*89+88)*3,bi=y*89*3;
    assert.deepEqual(a.positions.slice(ai,ai+3),b.positions.slice(bi,bi+3));
    assert.deepEqual(a.normals.slice(ai,ai+3),b.normals.slice(bi,bi+3));
  }
  assert.equal(core.desiredSegments(5,10,true),88);
  assert.equal(core.desiredSegments(15,10,true),44);
  assert.equal(core.desiredSegments(5,10,false),11);
  assert.equal(core.desiredSegments(9999,10,false,true),88);
});

test('progressive terrain stays walkable when flipped, refines without replacing the world, and releases workers',async()=>{
  const workers=[];
  class FakeWorker{
    constructor(){workers.push(this);this.pending=[]}
    postMessage(data){if(data.type==='init'){this.field=new Uint16Array(data.field);this.meta=data.meta}else this.pending.push(data)}
    deliver(){const job=this.pending.shift();if(job)this.onmessage({data:{...core.buildTile(this.field,this.meta,job.tx,job.ty,job.segments),id:job.id}})}
    terminate(){this.terminated=true}
  }
  const context=vm.createContext({console,URL,setTimeout,Uint16Array,performance,Worker:FakeWorker,fetch:async url=>{
    if(url.endsWith('manifest.json'))return {ok:true,json:async()=>catalog};
    return {ok:true,arrayBuffer:async()=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength)};
  }});
  const module=new vm.SourceTextModule(await fs.readFile(new URL('../public/landscape/cell-terrain.js',import.meta.url),'utf8'),{context,initializeImportMeta:m=>m.url=new URL('../public/landscape/cell-terrain.js',import.meta.url).href});
  await module.link(specifier=>{
    const values=specifier==='three'?{...THREE,TextureLoader:class{async loadAsync(){return new THREE.Texture()}}}:core;
    return new vm.SyntheticModule(Object.keys(values),function(){for(const [k,v]of Object.entries(values))this.setExport(k,v)},{context});
  });await module.evaluate();
  const terrain=await module.namespace.loadCellTerrain(11),worker=workers[0];
  assert.equal(terrain.tiles.length,64);assert.ok(terrain.tiles.every(t=>t.segments===11));
  const group=terrain.group,root=new THREE.Group();root.add(group);group.rotation.x=-Math.PI/2;root.scale.setScalar(10000);root.updateMatrixWorld(true);
  const top=terrain.floorAt(0,0);assert.ok(Number.isFinite(top)&&top<0);
  // Compare analytic walking collision with actual rendered triangles away from seams.
  for(const [u,v] of [[.36,.42],[.61,.57],[.12,.18]]){
    const point=group.localToWorld(new THREE.Vector3((u-.5)*meta.span[0],(.5-v)*meta.span[1],0));
    const hit=new THREE.Raycaster(new THREE.Vector3(point.x,100000,point.z),new THREE.Vector3(0,-1,0)).intersectObjects(group.children,false)[0];
    assert.ok(hit);assert.ok(Math.abs(terrain.floorAt(point.x,point.z)-hit.point.y)<.02);
  }
  root.rotation.x=Math.PI;root.updateMatrixWorld(true);assert.ok(Math.abs(terrain.floorAt(0,0)+top)<1e-5);
  assert.equal(terrain.floorAt(1e10,0),null);
  root.rotation.x=0;root.scale.setScalar(1);root.updateMatrixWorld(true);
  const camera=new THREE.PerspectiveCamera(55,1,.1,10000);camera.position.set(0,30,0);camera.lookAt(0,0,0);
  terrain.full=true;terrain.update(camera,1000);assert.equal(worker.pending.length,1);
  assert.ok(terrain.tiles.every(t=>t.segments===11),'Base remains available while refinement is in flight');
  worker.deliver();assert.equal(terrain.tiles.filter(t=>t.segments===88).length,1);
  assert.equal(terrain.group,group,'LOD never replaces the world transform');
  for(let i=0;i<63;i++){terrain.update(camera,1300+i*250);worker.deliver()}
  assert.ok(terrain.tiles.every(t=>t.segments===88));assert.match(terrain.stats(),/64\/64/);
  const high=terrain.tiles[0].mesh.geometry;let disposed=false;high.addEventListener('dispose',()=>disposed=true);
  terrain.full=false;camera.position.set(100000,100000,100000);terrain.update(camera,20000);
  assert.ok(terrain.tiles.every(t=>t.segments===11));assert.ok(disposed);
  terrain.dispose();assert.equal(worker.terminated,true);
});

test('worker returns transferable mesh buffers and reports malformed requests',async()=>{
  const outputs=[];
  const self={postMessage:(data,transfer)=>outputs.push({data,transfer})};
  const source=(await fs.readFile(new URL('../public/landscape/cell-terrain-worker.js',import.meta.url),'utf8')).replace(/^import .*;\n/,'');
  vm.runInNewContext(source,{self,Uint16Array,buildTile:core.buildTile});
  self.onmessage({data:{type:'init',field:field.buffer,meta}});
  self.onmessage({data:{type:'tile',tx:0,ty:0,segments:88,id:1}});
  assert.equal(outputs[0].data.id,1);assert.equal(outputs[0].transfer.length,4);
  self.onmessage({data:{type:'tile',tx:0,ty:0,segments:9000,id:2}});
  assert.match(outputs[1].data.error,/Invalid tile detail/);
});
}
