import test from 'node:test';
import assert from 'node:assert/strict';
import {skinNormalData,injectSkinShader} from '../public/landscape/skin-shader.js';
import {ShaderLib} from 'three';

test('seeded skin normals are deterministic unit vectors with varied pore slopes',()=>{
 const a=skinNormalData(128,17),b=skinNormalData(128,17),c=skinNormalData(128,18);
 assert.deepEqual(a,b);assert.notDeepEqual(a,c);let strong=0;
 for(let i=0;i<a.length;i+=4){const x=a[i]/127.5-1,y=a[i+1]/127.5-1,z=a[i+2]/127.5-1;assert.ok(Math.abs(Math.hypot(x,y,z)-1)<.015);assert.ok(z>0);assert.equal(a[i+3],255);if(Math.hypot(x,y)>.1)strong++}
 assert.ok(strong>1000);
});
test('micro normals feed both physical lighting and subsurface approximation',()=>{
 const shader={uniforms:{},vertexShader:ShaderLib.standard.vertexShader,fragmentShader:ShaderLib.standard.fragmentShader};
 injectSkinShader(shader,{});
 assert.ok(shader.vertexShader.includes('skinUv=uv'));
 assert.ok(shader.fragmentShader.indexOf('poreN.xy*=uSkinStrength')<shader.fragmentShader.indexOf('#include <lights_physical_fragment>'));
 assert.ok(shader.fragmentShader.includes('dot(-normal,L)'));
 assert.ok(shader.fragmentShader.includes('texture2D(uSkinNormal,skinUv*uSkinRepeat)'));
});
