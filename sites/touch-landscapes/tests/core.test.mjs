import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {describePixels,distance,interpolateDescriptor} from '../public/texture-features.js';
import {snapGrid} from '../public/grid-layout.js';
import {validateMetadata,imageMime} from '../lib/atlas-validation.ts';

test('texture vectors reject flat images and distinguish perpendicular grooves',()=>{
 const make=horizontal=>{const a=new Uint8Array(64*64*4);for(let y=0;y<64;y++)for(let x=0;x<64;x++){const i=4*(y*64+x),v=((horizontal?y:x)%8)<4?220:35;a.set([v,v,v,255],i)}return describePixels(a,64,64)};
 const a=make(true),b=make(false);assert.equal(a.length,128);assert.ok(Math.abs(Math.hypot(...a)-1)<1e-10);assert.ok(distance(a,a)<1e-10);assert.ok(distance(a,b)>.9);assert.ok(Math.abs(Math.hypot(...interpolateDescriptor(a,b,.5))-1)<1e-10);assert.throws(()=>describePixels(new Uint8Array(64*64*4),64,64),/little texture/);
});
test('grid layout is injective, bounded and preserves IDs for awkward counts',()=>{
 for(const n of [0,1,2,31,127]){const points=Array.from({length:n},(_,i)=>({id:String(i),x:Math.sin(i*.3),y:Math.cos(i*.7)})),grid=snapGrid(points);assert.equal(grid.length,n);assert.equal(new Set(grid.map(p=>p.x+','+p.y)).size,n);assert.deepEqual(grid.map(p=>p.id),points.map(p=>p.id));assert.ok(grid.every(p=>p.x>=0&&p.y>=0))}
});
test('upload validation rejects malformed descriptors and unrecognized image bytes',()=>{
 const d={category:'knuckles',label:'Test',width:100,height:80,featureVersion:'spatial-gradient-v1',descriptor:Array(128).fill(1/Math.sqrt(128))};assert.equal(validateMetadata(d).label,'Test');assert.throws(()=>validateMetadata({...d,category:'invented'}));assert.throws(()=>validateMetadata({...d,descriptor:Array(128).fill(0)}));assert.throws(()=>validateMetadata({...d,descriptor:[NaN]}));assert.throws(()=>imageMime(new Uint8Array(12)));assert.equal(imageMime(new Uint8Array([255,216,255,0])),'image/jpeg');
});
test('rigid animation uses shortest rotation and computes current intersection',()=>{
 const html=fs.readFileSync('../../tactile_atlas/overlap_viewer.html','utf8'),begin=html.indexOf('function rigidLerp'),end=html.indexOf('let graphProgress',begin);
 const c=vm.createContext({Math});vm.runInContext('const W=100,H=100,corners=[[0,0],[W,0],[W,H],[0,H]];function point(m,p){return [m[0][0]*p[0]+m[0][1]*p[1]+m[0][2],m[1][0]*p[0]+m[1][1]*p[1]+m[1][2]]};'+html.slice(begin,end),c);
 const rot=(a,x=0)=>[[Math.cos(a),-Math.sin(a),x],[Math.sin(a),Math.cos(a),0],[0,0,1]];
 const half=c.rigidLerp(rot(170*Math.PI/180),rot(-170*Math.PI/180,100),.5);assert.ok(Math.abs(half[0][0]+1)<1e-10);assert.equal(half[0][2],50);assert.ok(Math.abs(half[0][0]*half[1][1]-half[0][1]*half[1][0]-1)<1e-10);assert.equal(c.clippedOverlap(rot(0,50)).a_percent,50);assert.equal(c.clippedOverlap(rot(0,150)).a_percent,0);
});
test('t-SNE executes in a worker-like context and returns finite positions',()=>{
 const c=vm.createContext({Math,Float64Array,Float32Array,Array,console});c.window=c;vm.runInContext(fs.readFileSync('public/vendor/tsne.js','utf8'),c);const tsne=new c.tsnejs.tSNE({dim:2,perplexity:2,epsilon:10});tsne.initDataRaw([[1,0,0],[.9,.1,0],[0,1,0],[0,.9,.1],[0,0,1]]);for(let i=0;i<300;i++)tsne.step();assert.equal(tsne.getSolution().length,5);assert.ok(tsne.getSolution().flat().every(Number.isFinite));
});
