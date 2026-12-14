import { existsSync } from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import * as THREE from 'three';
import {displaceGeometry} from '../public/landscape/displacement.js';
import {STLExporter} from 'three/addons/exporters/STLExporter.js';

test('displacement changes vertices, normals, ray hits, and exported STL',()=>{
  const g=new THREE.PlaneGeometry(2,2,2,2);
  const base=g.attributes.position.array.slice(),delta=new Float32Array(base.length);
  delta[4*3+2]=.01;
  displaceGeometry(g,base,delta,1);const one=g.attributes.position.getZ(4);
  displaceGeometry(g,base,delta,100);assert.ok(Math.abs(g.attributes.position.getZ(4)/one-100)<.001);
  const mesh=new THREE.Mesh(g,new THREE.MeshStandardMaterial({side:THREE.DoubleSide}));mesh.updateMatrixWorld(true);
  const hit=new THREE.Raycaster(new THREE.Vector3(0,0,3),new THREE.Vector3(0,0,-1)).intersectObject(mesh)[0];
  assert.ok(Math.abs(hit.point.z-1)<1e-6);
  assert.ok(g.boundingSphere.radius>1);assert.ok(g.boundingBox.max.z===1);
  const bytes=new STLExporter().parse(mesh,{binary:true});
  let highest=-Infinity;const count=bytes.getUint32(80,true);
  for(let i=0;i<count;i++)for(let j=0;j<3;j++)highest=Math.max(highest,bytes.getFloat32(84+i*50+12+j*12+8,true));
  assert.equal(highest,1);
  displaceGeometry(g,base,delta,0);assert.ok(g.attributes.position.array.every((value,i)=>value===base[i]));
  assert.throws(()=>displaceGeometry(g,base,delta,NaN));
});

test('all baked displacement records have finite, nonempty geometry deltas',async t=>{
  const dir=new URL('../public/wrinkle-landscape/assets/',import.meta.url);
  if (!existsSync(new URL('displacement.json', dir))) return t.skip('Local archive required');
  const data=JSON.parse(await fs.readFile(new URL('displacement.json',dir),'utf8'));
  for(const mode of ['terrain','hand']){
   let displacedInMode=0;
   for(const entry of data[mode].meshes){
    const base=await fs.readFile(new URL(entry.base,dir)),delta=await fs.readFile(new URL(entry.delta,dir));
    assert.equal(base.byteLength,entry.vertices*3*4);assert.equal(delta.byteLength,base.byteLength);
    let nonzero=0;
    for(let i=0;i<delta.byteLength;i+=4){const b=base.readFloatLE(i),d=delta.readFloatLE(i);assert.ok(Number.isFinite(b+d*100));if(d!==0)nonzero++}
    // Side-facing hand patches can legitimately remain untouched.
    assert.equal(nonzero>0,entry.changed_vertices>0);displacedInMode+=nonzero;
   }
   assert.ok(displacedInMode>0);
  }
});
