// Runtime unit harness: real Three.js geometry/raycasts, stubbed GPU and controls.
// This does not replace visual/WebGL verification in a browser.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import vm from 'node:vm';
import * as THREE from 'three';
import * as skinShader from '../public/landscape/skin-shader.js';
import {worldSettings,renderRatio} from '../public/landscape/landscape-settings.js';

test('100x world size and supersampling stay within the GPU budget',()=>{
  assert.equal(worldSettings(100).span/worldSettings(1).span,100);
  assert.equal(worldSettings(10000).span/worldSettings(1).span,10000);
  assert.equal(worldSettings(Infinity).scale,10000);
  for(const [w,h,d] of [[1920,1080,1],[3840,2160,2],[800,600,3]]){
    const r=renderRatio(w,h,d,2,8192);
    assert.ok(w*h*r*r<=8_000_001);
    assert.ok(Math.max(w,h)*r<=8192);
  }
});

for(const mode of ['hand','wrinkles'])test(`${mode} viewer loads the right asset and supports scaled walking`,async()=>{
  const directory=mode==='hand'?'landscape':'wrinkle-landscape';
  const html=await fs.readFile(new URL(`../public/${directory}/index.html`,import.meta.url),'utf8');
  const source=await fs.readFile(new URL('../public/landscape/landscape.js',import.meta.url),'utf8');
  // Synthetic strip of adjacent cells keeps the interaction test independent of personal scans.
  const metadata = {
    cell_count: 31, texture_pixels: [320, 240], triangles: 400, base_span: [300, 80],
    supported_link_count: 30, blank_flag_count: 31,
    cells: Array.from({length: 31}, (_, i) => ({
      index: i + 1, cell: [0, i],
      polygon_uv: [[i/31,0],[(i+1)/31,0],[(i+1)/31,1],[i/31,1]],
    })),
  };
  const elements=new Map();
  for(const match of html.matchAll(/id="([^"]+)"/g))elements.set(match[1],{
    value:'',checked:false,textContent:'',style:{},options:[],
    add(option){this.options.push(option)},focus(){},addEventListener(){},setPointerCapture(){},
  });
  for(const [id,value] of Object.entries({up:'z',height:'1',heading:'0',worldScale:'100',quality:'auto',light:'2.5',lightX:'0',repeat:'1'}))elements.get(id).value=value;
  elements.get('idle').checked=true;
  if(mode==='wrinkles')elements.get('cellGrid').checked=true;
  const requested=[],loaded=[],renderers=[],windowEvents={};
  class Renderer{
    constructor({canvas}){this.domElement=canvas;this.capabilities={maxTextureSize:8192,getMaxAnisotropy:()=>16};renderers.push(this)}
    setClearColor(){} setPixelRatio(r){this.ratio=r} setSize(w,h){this.width=w;this.height=h}
    setAnimationLoop(fn){this.animate=fn} render(){}
  }
  class Controls{constructor(camera){this.camera=camera;this.target=new THREE.Vector3()}addEventListener(){}update(){this.camera.lookAt(this.target);this.camera.updateMatrixWorld(true)}}
  class Loader{load(url,onload){requested.push(url);const group=new THREE.Group();group.add(new THREE.Mesh(new THREE.PlaneGeometry(300,80,20,10),new THREE.MeshStandardMaterial({map:new THREE.Texture(),normalMap:new THREE.Texture()})));loaded.push(group);queueMicrotask(()=>onload({scene:group}))}}
  const context=vm.createContext({console,performance,setTimeout,queueMicrotask,requestAnimationFrame:fn=>fn(),innerWidth:1920,innerHeight:1080,devicePixelRatio:1,
    matchMedia:()=>({matches:false}),Option:class{constructor(text,value){this.text=text;this.value=value}},
    document:{body:{dataset:{landscape:mode==='wrinkles'?'wrinkles':undefined}},getElementById:id=>elements.get(id),querySelectorAll:()=>[],querySelector:()=>({textContent:''})},
    window:{addEventListener:(type,fn)=>windowEvents[type]=fn},fetch:async url=>{assert.equal(url,'./assets/manifest.json');return {ok:true,json:async()=>metadata}}});
  const module=new vm.SourceTextModule(source+'\nexport {update,camera};',{context});
  await module.link(async specifier=>{
    let exports;
    if(specifier.endsWith('skin-shader.js'))return new vm.SyntheticModule(Object.keys(skinShader),function(){for(const [k,v]of Object.entries(skinShader))this.setExport(k,v)},{context});
    if(specifier.endsWith('preserved-mesh.js'))return new vm.SyntheticModule(['loadPreservedMesh'],function(){this.setExport('loadPreservedMesh',async()=>{const group=new THREE.Group();group.add(new THREE.Mesh(new THREE.PlaneGeometry(319,239),new THREE.MeshStandardMaterial()));const controller={group,meta:{label:'Imported shape'},originalUrl:'original.obj',floorAt:()=>0,spawnPoint:()=>new THREE.Vector3(),update(){},stats:()=>'',dispose(){}};group.userData.preservedMesh=controller;loaded.push(group);return controller})},{context});
    if(specifier.endsWith('cell-terrain.js')){exports={loadCellTerrain:async()=>{throw Error('Use dedicated terrain tests')},cellCatalog:async()=>({cells:[]})};return new vm.SyntheticModule(Object.keys(exports),function(){for(const [key,value]of Object.entries(exports))this.setExport(key,value)},{context})}
    if(specifier.endsWith('displacement.js')){exports={setObjectRelief:()=>1,loadReliefAsset:async(kind,loader)=>{const url=kind==='hand'?'../wrinkle-landscape/assets/hand-wrinkles-100.glb':'../wrinkle-landscape/assets/wrinkles-displaced.glb';const result=await new Promise(resolve=>loader.load(url,resolve));return {scene:result.scene,strength:kind==='hand'?100:1}}};return new vm.SyntheticModule(Object.keys(exports),function(){for(const [key,value]of Object.entries(exports))this.setExport(key,value)},{context})}
    if(specifier==='three')exports={...THREE,WebGLRenderer:Renderer};
    else if(specifier.endsWith('OrbitControls.js'))exports={OrbitControls:Controls};
    else if(specifier.endsWith('landscape-settings.js'))exports={worldSettings,renderRatio};
    else exports={[specifier.split('/').at(-1).replace('.js','')]:Loader};
    return new vm.SyntheticModule(Object.keys(exports),function(){for(const [key,value] of Object.entries(exports))this.setExport(key,value)},{context});
  });
  await module.evaluate();await new Promise(resolve=>setImmediate(resolve));
  assert.deepEqual(requested,[mode==='wrinkles'?'../wrinkle-landscape/assets/wrinkles-displaced.glb':'../demo.glb']);
  assert.ok(elements.get('geometryStats').textContent.includes('100×'));
  assert.equal(Math.round(new THREE.Box3().setFromObject(loaded[0]).getSize(new THREE.Vector3()).x),30000);
  if(mode==='wrinkles'){
    assert.equal(elements.get('cell').options.length,31);
    elements.get('cell').value='11';elements.get('cell').onchange();
    assert.match(elements.get('status').textContent,/Cell .*optical wrinkle relief/);
  }else{elements.get('walk').onclick();assert.match(elements.get('status').textContent,/Walking/)}
  renderers[0].animate();
  assert.equal(elements.get('cross').style.display,'block');
  const mesh=loaded[0].children[0];
  const originalPositions=mesh.geometry.attributes.position.array.slice();
  elements.get('flipSide').onclick();
  assert.equal(elements.get('surfaceSide').value,'underside');
  assert.ok(new THREE.Vector3(0,0,1).transformDirection(mesh.matrixWorld).y<-.99);
  assert.match(elements.get('status').textContent,/Walking · underside/);
  assert.equal(elements.get('cross').style.display,'block');
  const box=new THREE.Box3().setFromObject(loaded[0]),center=box.getCenter(new THREE.Vector3());
  const undersideHit=new THREE.Raycaster(new THREE.Vector3(center.x,box.max.y+100,center.z),new THREE.Vector3(0,-1,0)).intersectObject(mesh);
  assert.ok(undersideHit.length>0,'Reverse surface remains walkable');
  assert.deepEqual(mesh.geometry.attributes.position.array,originalPositions,'Flip rotates rather than overwrites displacement');
  elements.get('flipSide').onclick();
  assert.equal(elements.get('surfaceSide').value,'upper');
  assert.ok(new THREE.Vector3(0,0,1).transformDirection(mesh.matrixWorld).y>.99);
  elements.get('worldScale').value='1';elements.get('worldScale').onchange();
  assert.equal(Math.round(new THREE.Box3().setFromObject(loaded[0]).getSize(new THREE.Vector3()).x),300);
  assert.equal(elements.get('cross').style.display,'none');
  elements.get('worldScale').value='100';elements.get('worldScale').onchange();
  assert.equal(Math.round(new THREE.Box3().setFromObject(loaded[0]).getSize(new THREE.Vector3()).x),30000);
  const shader={uniforms:{},vertexShader:THREE.ShaderLib.standard.vertexShader,fragmentShader:THREE.ShaderLib.standard.fragmentShader};
  loaded[0].children[0].material.onBeforeCompile(shader);
  assert.equal(shader.uniforms.uWorldScale.value,100);
  elements.get('surfaceMode').value='hand100';await elements.get('surfaceMode').onchange();
  assert.equal(elements.get('reliefStrength').value,'100');assert.equal(elements.get('reliefStrength').disabled,false);
  assert.ok(requested.includes('../wrinkle-landscape/assets/hand-wrinkles-100.glb'));
  elements.get('reliefStrength').value='25';elements.get('reliefStrength').oninput();
  assert.match(elements.get('status').textContent,/25× relief applied/);
  elements.get('walk').onclick();
  elements.get('surfaceSide').value='underside';elements.get('surfaceSide').onchange();
  assert.match(elements.get('status').textContent,/Walking · underside/);
  assert.ok(new THREE.Vector3(0,0,1).transformDirection(loaded.at(-1).children[0].matrixWorld).y<-.99);
  assert.ok(shader.fragmentShader.includes('outgoingLight+=vec3'));
  assert.ok(shader.fragmentShader.includes('poreN.xy*=uSkinStrength'));
  elements.get('skinStrength').value='0.8';elements.get('skinStrength').oninput();assert.equal(shader.uniforms.uSkinStrength.value,.8);
  elements.get('skinColor').value='neutral';elements.get('skinColor').onchange();assert.equal(shader.uniforms.uNeutralSkin.value,1);
  const initialPores=shader.uniforms.uSkinNormal.value;elements.get('poreSeed').onclick();assert.notEqual(shader.uniforms.uSkinNormal.value,initialPores);
  assert.equal(shader.uniforms.uSkinNormal.value.generateMipmaps,true);
  elements.get('walkingEye').value='320';elements.get('walkingEye').oninput();
  const startHeight=module.namespace.camera.position.y;
  windowEvents.keydown({target:{tagName:'CANVAS'},code:'Space',repeat:false,preventDefault(){}});
  for(let step=0;step<40;step++)module.namespace.update(.01,performance.now());
  const jumpHeight=module.namespace.camera.position.y-startHeight;
  assert.ok(jumpHeight>200&&jumpHeight<245,'Jump height scales with the walking viewpoint');
  elements.get('surfaceMode').value='scan-121233';await elements.get('surfaceMode').onchange();
  assert.equal(elements.get('height').disabled,true);assert.equal(elements.get('height').value,'1');assert.equal(elements.get('reliefStrength').disabled,true);
  elements.get('meshSamples').value='8';elements.get('meshSamples').onchange();renderers[0].animate();
  assert.equal(loaded.at(-1).userData.preservedMesh.samples,8,'Both viewers apply whole-surface sample controls');
  elements.get('worldScale').value='1000';elements.get('worldScale').onchange();
  const originalBox=new THREE.Box3().setFromObject(loaded.at(-1)).getSize(new THREE.Vector3());
  assert.equal(Math.round(originalBox.x),319000);assert.equal(Math.round(originalBox.z),239000);
  assert.equal(loaded.at(-1).parent.scale.x,loaded.at(-1).parent.scale.y,'Imported shape uses uniform scaling');
  elements.get('walk').onclick();const footprint=module.namespace.camera.position.clone();
  elements.get('meshDepth').value='12';elements.get('meshDepth').oninput();
  assert.equal(loaded.at(-1).scale.z,12);assert.equal(loaded.at(-1).scale.x,1);assert.equal(loaded.at(-1).scale.y,1);
  assert.equal(elements.get('cross').style.display,'block','Depth control keeps walking active');
  assert.equal(module.namespace.camera.position.x,footprint.x);assert.equal(module.namespace.camera.position.z,footprint.z);
  elements.get('resetMeshDepth').onclick();assert.equal(loaded.at(-1).scale.z,1);

});
