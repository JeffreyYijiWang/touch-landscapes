import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {OBJLoader} from 'three/addons/loaders/OBJLoader.js';
import {STLLoader} from 'three/addons/loaders/STLLoader.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MTLLoader} from 'three/addons/loaders/MTLLoader.js';
import {STLExporter} from 'three/addons/exporters/STLExporter.js';
import {loadReliefAsset,setObjectRelief} from './displacement.js';
import {loadPreservedMesh} from './preserved-mesh.js';
import {loadCellTerrain,cellCatalog} from './cell-terrain.js';
import {skinNormalData,injectSkinShader} from './skin-shader.js';
import {worldSettings,renderRatio} from './landscape-settings.js';
const wrinkleMode=document.body.dataset.landscape==='wrinkles';
const query=typeof location==='undefined'?{get:()=>null}:new URLSearchParams(location.search);
let activeSurface=/^scan-(121233|121206|121153|121052)$/.test(query.get('surface')||'')?query.get('surface'):query.get('surface')==='cell'?'cell':wrinkleMode?'geometry':query.get('surface')==='hand'?'hand':'demo';
let cellTerrain=null,preservedMesh=null,cellMenuReady=false;
let world=worldSettings(query.get('scale')||100), manifest=null, gridLines=null, floorMeshes=[];
const $=id=>document.getElementById(id),status=s=>$('status').textContent=s;
let renderer;try{renderer=new THREE.WebGLRenderer({canvas:$('view'),antialias:true,logarithmicDepthBuffer:true,powerPreference:'high-performance'})}catch(e){status('WebGL is unavailable: '+e.message);throw e}
renderer.setClearColor('#08080b');renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.15;
const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(55,innerWidth/innerHeight,.05,world.far);camera.position.set(180,180,220);
const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.dampingFactor=.08;controls.maxDistance=world.orbitDistance;controls.minDistance=2;
scene.add(new THREE.HemisphereLight(0xabbcd5,0x130807,.25));const key=new THREE.DirectionalLight(0xffd4b5,1.7);key.position.set(80,150,80);scene.add(key);const under=new THREE.PointLight(0xff6c35,15000,700,2);under.position.set(0,-35,0);scene.add(under);
let root=null,source=null,materials=[],maxY=80,walking=false,lastInput=performance.now(),yaw=0,pitch=0,velocityY=0,grounded=false,lookDrag=null,customTexture=null,loadSequence=0;
let orbitBase=null,orbitStart=0;const keys=new Set(),ray=new THREE.Raycaster(),down=new THREE.Vector3(0,-1,0),clock=new THREE.Clock();let eyeHeight=3.2;
let poreSeed=17;
function makePoreTexture(){const texture=new THREE.DataTexture(skinNormalData(512,poreSeed),512,512,THREE.RGBAFormat);texture.colorSpace=THREE.NoColorSpace;texture.wrapS=texture.wrapT=THREE.RepeatWrapping;texture.generateMipmaps=true;texture.minFilter=THREE.LinearMipmapLinearFilter;texture.magFilter=THREE.LinearFilter;texture.anisotropy=renderer.capabilities.getMaxAnisotropy();texture.needsUpdate=true;return texture}
const uniforms={skinNormal:{value:makePoreTexture()},skinStrength:{value:.4},skinRepeat:{value:12},neutralSkin:{value:0},backlight:{value:under.position},scatter:{value:1.2},strength:{value:2.5},detail:{value:wrinkleMode?0:.35},worldScale:{value:world.scale}};
function skinMaterial(old,geometry){
 for(const tex of [old?.map,old?.normalMap,old?.roughnessMap])if(tex){tex.anisotropy=renderer.capabilities.getMaxAnisotropy();tex.generateMipmaps=true;tex.minFilter=THREE.LinearMipmapLinearFilter;tex.magFilter=THREE.LinearFilter;}
 const m=new THREE.MeshStandardMaterial({color:old?.map?0xffffff:0xb76f58,map:old?.map||null,normalMap:old?.normalMap||null,roughness:.64,metalness:0,side:THREE.DoubleSide});
 m.onBeforeCompile=shader=>injectSkinShader(shader,uniforms);
 m.customProgramCacheKey=()=> 'skin-layered-normal-v3';materials.push(m);return m;
}
function dispose(object){const textures=new Set();object?.traverse(o=>{if(o.isMesh){o.geometry.dispose();for(const m of Array.isArray(o.material)?o.material:[o.material]){for(const value of Object.values(m))if(value?.isTexture)textures.add(value);m.dispose()}}});for(const texture of textures)texture.dispose()}
function install(obj,name){preservedMesh?.dispose();preservedMesh=obj.userData.preservedMesh||null;cellTerrain?.dispose();cellTerrain=obj.userData.cellTerrain||null;eyeHeight=(cellTerrain||preservedMesh)?Math.max(3.2,world.scale*2):3.2;$('walkingEye').value=String(eyeHeight);$('walkingEyeValue').textContent=eyeHeight.toFixed(1)+' display units';$('meshEye').value=String(eyeHeight);$('meshEyeValue').textContent=eyeHeight.toFixed(1)+' display units';if(root){scene.remove(root);dispose(root)}source=obj;materials=[];floorMeshes=[];root=new THREE.Group();root.add(obj);scene.add(root);obj.traverse(o=>{if(!o.isMesh)return;floorMeshes.push(o);if(!o.geometry.attributes.normal)o.geometry.computeVertexNormals();if(!o.geometry.attributes.uv){const p=o.geometry.attributes.position,uv=new Float32Array(p.count*2);o.geometry.computeBoundingBox();const b=o.geometry.boundingBox,s=b.getSize(new THREE.Vector3());for(let i=0;i<p.count;i++){uv[2*i]=(p.getX(i)-b.min.x)/(s.x||1);uv[2*i+1]=(p.getY(i)-b.min.y)/(s.y||1)}o.geometry.setAttribute('uv',new THREE.BufferAttribute(uv,2))}o.material=skinMaterial(Array.isArray(o.material)?o.material[0]:o.material,o.geometry)});if(preservedMesh)preservedMesh.onSurfaceChanged=()=>{root.updateMatrixWorld(true);maxY=new THREE.Box3().setFromObject(root).max.y;if(walking){const floor=floorAt(camera.position.x,camera.position.z);if(floor!==null)camera.position.y=floor+eyeHeight}updateStats()};orient();if(customTexture)applyTexture(customTexture);let vertices=0;obj.traverse(o=>{if(o.isMesh)vertices+=o.geometry.attributes.position.count});document.querySelector('header p').textContent=(preservedMesh?preservedMesh.meta.label+(preservedMesh.activeSmooth?' · smooth':' · original')+' · Z depth '+source.scale.z.toFixed(1)+'×':cellTerrain?'Cell '+cellTerrain.meta.cell.join(', ')+' · optical wrinkle terrain':'Skin as landscape')+' · '+world.scale.toLocaleString()+'× scale';status(name+' · '+vertices.toLocaleString()+' vertices · '+world.scale+'× world scale · double-click to descend');}
function orient(){if(!source)return;root.scale.set(1,1,1);root.position.set(0,0,0);root.rotation.set(0,0,0);source.rotation.set(0,0,0);if($('up').value==='z')source.rotation.x=-Math.PI/2;else if($('up').value==='x')source.rotation.z=Math.PI/2;root.rotation.set($('surfaceSide').value==='underside'?Math.PI:0,THREE.MathUtils.degToRad(+$('heading').value),0,'YXZ');root.updateMatrixWorld(true);const b=new THREE.Box3().setFromObject(root),s=b.getSize(new THREE.Vector3()),center=b.getCenter(new THREE.Vector3()),scale=preservedMesh?world.scale:world.span/Math.max(s.x,s.z,.001);root.scale.set(scale,scale*+$('height').value,scale);root.position.set(-center.x*scale,-b.min.y*scale*+$('height').value,-center.z*scale);root.updateMatrixWorld(true);maxY=new THREE.Box3().setFromObject(root).max.y;controls.target.set(0,maxY*.35,0);updateScaleLighting();rebuildCellGrid();resetOrbit();updateStats();}
function resetOrbit(){walking=false;controls.enabled=true;$('cross').style.display='none';camera.position.set(210*world.scale,maxY+150*world.scale,220*world.scale);controls.target.set(0,maxY*.35,0);controls.update();activity();status('Inspect / orbit · double-click the surface to walk')}
function floorAt(x,z){if(!root)return null;if(cellTerrain)return cellTerrain.floorAt(x,z);if(preservedMesh)return preservedMesh.floorAt(x,z);ray.set(new THREE.Vector3(x,maxY+100*world.scale,z),down);const hits=ray.intersectObjects(floorMeshes,false);return hits[0]?.point.y??null}
function enterWalk(position){if(!root)return;let p=position;if(!p&&preservedMesh)p=preservedMesh.spawnPoint();if(!p&&cellTerrain)p=cellTerrain.spawnPoint();if(!p){let found=null;for(let iz=-2;iz<=2;iz++)for(let ix=-2;ix<=2;ix++){const x=ix*10*world.scale,z=iz*10*world.scale,y=floorAt(x,z);if(y!==null&&(!found||y>found.y))found=new THREE.Vector3(x,y,z)}p=found}if(!p){status('No walkable surface found. Double-click the mesh.');return}walking=true;controls.enabled=false;camera.position.copy(p).add(new THREE.Vector3(0,eyeHeight,0));yaw=Math.atan2(p.x,p.z);pitch=-.35;velocityY=0;grounded=true;$('cross').style.display='block';activity();status('Walking · '+($('surfaceSide').value==='underside'?'underside':'upper side')+' · WASD / arrows · drag to look · Space jump · Esc inspect');$('view').focus()}
function activity(){lastInput=performance.now();orbitBase=null}
controls.addEventListener('start',activity);controls.addEventListener('end',activity);
renderer.domElement.addEventListener('pointerdown',e=>{activity();if(walking){lookDrag={x:e.clientX,y:e.clientY};renderer.domElement.setPointerCapture(e.pointerId)}});
renderer.domElement.addEventListener('pointermove',e=>{activity();if(walking&&lookDrag){yaw-=(e.clientX-lookDrag.x)*.003;pitch=THREE.MathUtils.clamp(pitch-(e.clientY-lookDrag.y)*.003,-1.45,1.45);lookDrag={x:e.clientX,y:e.clientY}}});
renderer.domElement.addEventListener('pointerup',()=>lookDrag=null);renderer.domElement.addEventListener('pointercancel',()=>lookDrag=null);renderer.domElement.addEventListener('wheel',activity,{passive:true});
renderer.domElement.addEventListener('dblclick',e=>{if(!root)return;ray.setFromCamera(new THREE.Vector2(e.clientX/innerWidth*2-1,-e.clientY/innerHeight*2+1),camera);const hit=ray.intersectObjects(floorMeshes,false)[0];if(hit)enterWalk(hit.point)});
function typing(e){return /INPUT|SELECT|TEXTAREA|BUTTON/.test(e.target.tagName)}
window.addEventListener('keydown',e=>{if(typing(e))return;if(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space','ShiftLeft','ShiftRight'].includes(e.code)){e.preventDefault();activity();keys.add(e.code);if(walking&&e.code==='Space'&&grounded&&!e.repeat){velocityY=12*(eyeHeight/3.2);grounded=false}}if(e.code==='Escape')resetOrbit()});window.addEventListener('keyup',e=>keys.delete(e.code));window.addEventListener('blur',()=>{keys.clear();lookDrag=null});
document.querySelectorAll('[data-key]').forEach(b=>{b.onpointerdown=e=>{e.preventDefault();activity();keys.add(b.dataset.key);if(b.dataset.key==='Space'&&walking&&grounded){velocityY=12*(eyeHeight/3.2);grounded=false}b.setPointerCapture(e.pointerId)};b.onpointerup=b.onpointercancel=()=>keys.delete(b.dataset.key)});
$('worldScale').onchange=()=>{world=worldSettings($('worldScale').value);uniforms.worldScale.value=world.scale;camera.far=world.far;camera.updateProjectionMatrix();controls.maxDistance=world.orbitDistance;if(cellTerrain||preservedMesh){eyeHeight=Math.max(3.2,world.scale*2);$('meshEye').value=String(eyeHeight);$('meshEyeValue').textContent=eyeHeight.toFixed(1)+' display units';$('walkingEye').value=String(eyeHeight);$('walkingEyeValue').textContent=eyeHeight.toFixed(1)+' display units'}orient()};
function changeSurfaceSide(){
 const wasWalking=walking;
 // Remember the same footprint in source coordinates before rotating the world.
 let localFoot=null;
 if(wasWalking&&source){const y=floorAt(camera.position.x,camera.position.z);if(y!==null)localFoot=source.worldToLocal(new THREE.Vector3(camera.position.x,y,camera.position.z))}
 orient();
 if(wasWalking){
  let foot=null;
  if(localFoot){foot=source.localToWorld(localFoot);const y=floorAt(foot.x,foot.z);if(y!==null)foot.y=y;else foot=null}
  enterWalk(foot);
 }else status(($('surfaceSide').value==='underside'?'Underside':'Upper side')+' facing up · click Walk this side or double-click the mesh');
}
$('surfaceSide').onchange=changeSurfaceSide;
$('flipSide').onclick=()=>{$('surfaceSide').value=$('surfaceSide').value==='underside'?'upper':'underside';changeSurfaceSide()};
$('orbit').onclick=resetOrbit;$('walk').onclick=()=>enterWalk();for(const id of ['height','heading','up'])$(id).oninput=orient;
$('light').oninput=e=>{uniforms.strength.value=+e.target.value;under.intensity=+e.target.value*6000*world.scale**2};$('lightX').oninput=e=>under.position.x=+e.target.value*world.scale;$('scatter').oninput=e=>uniforms.scatter.value=+e.target.value;$('detail').oninput=e=>uniforms.detail.value=+e.target.value;
let currentRatio=0;function resize(){const close=walking||camera.position.distanceTo(controls.target)<world.span*.2;const requested=$('quality').value==='auto'?(close?2:1.25):+$('quality').value;const ratio=renderRatio(innerWidth,innerHeight,devicePixelRatio,requested,renderer.capabilities.maxTextureSize);if(Math.abs(ratio-currentRatio)>.01){renderer.setPixelRatio(ratio);currentRatio=ratio}renderer.setSize(innerWidth,innerHeight,false);camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();if($('sampling'))$('sampling').textContent=`${Math.round(innerWidth*ratio)} × ${Math.round(innerHeight*ratio)} render · up to ${renderer.capabilities.getMaxAnisotropy()}× anisotropic texture filtering`;}window.addEventListener('resize',resize);$('quality').onchange=resize;resize();
function applyTexture(tex){tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=renderer.capabilities.getMaxAnisotropy();tex.wrapS=tex.wrapT=THREE.RepeatWrapping;tex.repeat.setScalar(+$('repeat').value);for(const m of materials){m.map=tex;m.color.set(0xffffff);m.needsUpdate=true}}
$('texture').onchange=async e=>{const file=e.target.files[0];if(!file)return;const url=URL.createObjectURL(file);try{const tex=await new THREE.TextureLoader().loadAsync(url);customTexture?.dispose();customTexture=tex;applyTexture(tex);status('Texture applied; procedural detail remains adjustable.')}catch(error){status(error.message)}finally{URL.revokeObjectURL(url)}};$('repeat').oninput=()=>{if(customTexture)applyTexture(customTexture)};
$('model').onchange=async e=>{const files=[...e.target.files],file=files.find(f=>/\.(obj|stl|glb|gltf)$/i.test(f.name));if(!file)return;const token=++loadSequence;if(file.size>512*1024*1024){status('Mesh limit is 512 MB. Export a tiled or optimized GLB for larger scans.');return}status('Loading '+file.name+'…');const manager=new THREE.LoadingManager(),urls=new Map(files.map(f=>[f.name,URL.createObjectURL(f)]));manager.setURLModifier(url=>{if(url.startsWith('blob:')||url.startsWith('data:'))return url;return urls.get(decodeURIComponent(url.split('/').pop()))||url});try{let obj;if(/\.obj$/i.test(file.name)){const loader=new OBJLoader(manager),mtl=files.find(f=>/\.mtl$/i.test(f.name));if(mtl){const material=new MTLLoader(manager).parse(await mtl.text(),'');material.preload();loader.setMaterials(material)}obj=loader.parse(await file.text());$('up').value='z'}else if(/\.stl$/i.test(file.name)){obj=new THREE.Mesh(new STLLoader(manager).parse(await file.arrayBuffer()));$('up').value='z'}else{obj=(await new GLTFLoader(manager).parseAsync(await file.arrayBuffer(),'' )).scene;$('up').value='y'}if(token===loadSequence){activeSurface='custom';$('up').disabled=false;$('height').disabled=false;$('detail').disabled=false;$('preservedMeshPanel').hidden=true;$('cellTerrainPanel').hidden=true;$('surfaceMode').value='';$('surfaceMode').disabled=false;$('reliefStrength').disabled=true;if(wrinkleMode){manifest=null;rebuildCellGrid();$('cell').disabled=true;$('cellGrid').disabled=true;$('palette').disabled=true;$('collectionNote').textContent='Custom mesh loaded; archived cell overlays are disabled. Reload this page to restore the collection.'}install(obj,file.name)}else dispose(obj)}catch(error){status('Could not load mesh: '+error.message)}finally{setTimeout(()=>urls.forEach(url=>URL.revokeObjectURL(url)),10000)}};
function update(dt,now){if(walking){const forward=new THREE.Vector3(-Math.sin(yaw),0,-Math.cos(yaw)),right=new THREE.Vector3(Math.cos(yaw),0,-Math.sin(yaw)),dir=new THREE.Vector3();if(keys.has('KeyW')||keys.has('ArrowUp'))dir.add(forward);if(keys.has('KeyS')||keys.has('ArrowDown'))dir.sub(forward);if(keys.has('KeyD')||keys.has('ArrowRight'))dir.add(right);if(keys.has('KeyA')||keys.has('ArrowLeft'))dir.sub(right);if(dir.lengthSq()){dir.normalize().multiplyScalar(world.travelSpeed*dt*(keys.has('ShiftLeft')||keys.has('ShiftRight')?2.5:1));const next=camera.position.clone().add(dir),floor=floorAt(next.x,next.z);if(floor!==null&&(cellTerrain||preservedMesh||floor+eyeHeight-camera.position.y<Math.max(5,world.travelSpeed*dt*8))){camera.position.x=next.x;camera.position.z=next.z}}
 const floor=floorAt(camera.position.x,camera.position.z);if(floor!==null){velocityY-=30*(eyeHeight/3.2)*dt;camera.position.y+=velocityY*dt;if(camera.position.y<=floor+eyeHeight){camera.position.y=floor+eyeHeight;velocityY=0;grounded=true}}camera.rotation.set(pitch,yaw,0,'YXZ');
 }else{controls.update();const active=keys.size>0;if(active){activity();const delta=new THREE.Vector3();if(keys.has('KeyW')||keys.has('ArrowUp'))delta.z-=1;if(keys.has('KeyS')||keys.has('ArrowDown'))delta.z+=1;if(keys.has('KeyA')||keys.has('ArrowLeft'))delta.x-=1;if(keys.has('KeyD')||keys.has('ArrowRight'))delta.x+=1;delta.multiplyScalar(dt*50*Math.sqrt(world.scale));camera.position.add(delta);controls.target.add(delta)}if($('idle').checked&&!matchMedia('(prefers-reduced-motion: reduce)').matches&&now-lastInput>5000&&!active){if(!orbitBase){orbitBase=camera.position.clone().sub(controls.target);orbitStart=now}const t=(now-orbitStart)/1000,angle=.3*Math.sin(t*.18),v=orbitBase.clone().applyAxisAngle(new THREE.Vector3(0,1,0),angle);v.y+=5*world.scale*Math.sin(t*.24);camera.position.copy(controls.target).add(v);camera.lookAt(controls.target)}}}
let frameCount=0;renderer.setAnimationLoop(()=>{const dt=Math.min(clock.getDelta(),.05);update(dt,performance.now());if(cellTerrain){cellTerrain.radius=Number($('detailRadius').value)||.35;cellTerrain.full=$('detailCoverage').value==='full';cellTerrain.update(camera,performance.now());if(frameCount%15===0){$('cellDetailStats').textContent=cellTerrain.stats();updateStats()}}if(preservedMesh){preservedMesh.smooth=$('meshSurface').value==='smooth';preservedMesh.samples=Number($('meshSamples').value)||4;preservedMesh.factor=Number($('meshDensity').value)||100;preservedMesh.radius=Number($('meshRadius').value)||.2;preservedMesh.update(camera,performance.now());if(frameCount%15===0){$('meshDetailStats').textContent=preservedMesh.stats();updateStats()}}if(++frameCount%30===0)resize();renderer.render(scene,camera)});
$('worldScale').value=String(world.scale);
selectSurface(activeSurface);
if(wrinkleMode)loadManifest();

function updateScaleLighting(){
 key.position.set(80*world.scale,150*world.scale,80*world.scale);
 under.position.set(+$('lightX').value*world.scale,-35*world.scale,0);
 under.distance=700*world.scale;under.intensity=+$('light').value*6000*world.scale**2;
}
function updateStats(){
 document.querySelector('header p').textContent=(preservedMesh?preservedMesh.meta.label+(preservedMesh.activeSmooth?' · smooth':' · original')+' · Z depth '+source.scale.z.toFixed(1)+'×':cellTerrain?'Cell '+cellTerrain.meta.cell.join(', ')+' · optical wrinkle terrain':'Skin as landscape')+' · '+world.scale.toLocaleString()+'× scale';
 let triangles=0;for(const m of floorMeshes)triangles+=(m.geometry.index?.count||m.geometry.attributes.position.count)/3;
 $('geometryStats').textContent=`${Math.round(triangles).toLocaleString()} triangles · ${world.scale}× larger than the original viewer · eye height ${eyeHeight.toFixed(1)} display units`;
}
async function loadManifest(){
 try{const response=await fetch('./assets/manifest.json');if(!response.ok)throw Error('Manifest unavailable');manifest=await response.json();
 $('bakeStats').textContent=`${manifest.cell_count} captures · ${manifest.texture_pixels.join(' × ')} baked color / normal textures · ${manifest.triangles.toLocaleString()} triangles`;
 $('collectionNote').textContent=`Optical relief, not measured depth. ${manifest.supported_link_count} verified overlap links; cells without accepted links retain machine XY. The report records an available blank reference for ${manifest.blank_flag_count}/${manifest.cell_count} captures; this visual field uses the collection median.`;
 for(const cell of manifest.cells)$('cell').add(new Option(`Cell ${cell.cell.join(', ')} · image ${cell.index}`,cell.index));
 $('cell').onchange=()=>{if($('cell').value!=='')focusCell(Number($('cell').value))};$('cellGrid').onchange=()=>{if(gridLines)gridLines.visible=$('cellGrid').checked};
 $('palette').onchange=async()=>{try{const t=await new THREE.TextureLoader().loadAsync('./assets/'+($('palette').value==='rgb'?'wrinkle-color.png':'wrinkle-relief.png'));t.flipY=false;customTexture?.dispose();customTexture=t;applyTexture(t)}catch(e){status(e.message)}};
 rebuildCellGrid();
 }catch(e){status('Collection details: '+e.message)}
}
function cellWorld(uv){return source.localToWorld(new THREE.Vector3((uv[0]-.5)*manifest.base_span[0],(.5-uv[1])*manifest.base_span[1],0))}
function focusCell(index){if(!manifest||!source||!['geometry','baked'].includes(activeSurface))return;const cell=manifest.cells.find(c=>c.index===index);if(!cell)return;const uv=cell.polygon_uv.reduce((s,p)=>[s[0]+p[0]/4,s[1]+p[1]/4],[0,0]);const p=cellWorld(uv),floor=floorAt(p.x,p.z);if(floor!==null){p.y=floor;enterWalk(p);status(`Cell ${cell.cell.join(', ')} · optical wrinkle relief · WASD / arrows to explore`)}}
function rebuildCellGrid(){
 if(gridLines){scene.remove(gridLines);gridLines.geometry.dispose();gridLines.material.dispose();gridLines=null}
 if(!manifest||!source||!['geometry','baked'].includes(activeSurface))return;const vertices=[];
 for(const cell of manifest.cells){const points=cell.polygon_uv.map(uv=>{const p=cellWorld(uv);p.y=(floorAt(p.x,p.z)??0)+.1*world.scale;return p});for(let i=0;i<4;i++)vertices.push(...points[i].toArray(),...points[(i+1)%4].toArray())}
 const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));gridLines=new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({color:0xffb28c,transparent:true,opacity:.65}));gridLines.visible=$('cellGrid').checked;scene.add(gridLines);
}

async function selectSurface(mode){
 const token=++loadSequence;status('Loading '+mode+' surface…');$('surfaceMode').disabled=true;
 try{
  let loaded,strength=0;
  if(mode.startsWith('scan-')){const imported=await loadPreservedMesh(mode);loaded=imported.group;}else if(mode==='cell'){
   if(!cellMenuReady){const catalog=await cellCatalog();for(const c of catalog.cells)$('terrainCell').add(new Option(`Cell ${c.cell.join(', ')} · capture ${c.index}`,c.index));$('terrainCell').value=String(query.get('cell')||catalog.default_cell);cellMenuReady=true}
   const terrain=await loadCellTerrain($('terrainCell').value);$('terrainCell').value=String(terrain.meta.index);loaded=terrain.group;strength=1;
  }else if(mode==='geometry'||mode==='hand100'){
   const result=await loadReliefAsset(mode==='hand100'?'hand':'terrain',new GLTFLoader());loaded=result.scene;strength=result.strength;
  }else{
   const url=mode==='demo'?'../demo.glb':mode==='baked'?'../wrinkle-landscape/assets/wrinkles-low.glb':'../landscape/assets/hand-skin.glb';
   loaded=(await new Promise((resolve,reject)=>new GLTFLoader().load(url,resolve,undefined,reject))).scene;
  }
  if(token!==loadSequence){loaded.userData.cellTerrain?.dispose();loaded.userData.preservedMesh?.dispose();dispose(loaded);return}
  activeSurface=mode;customTexture?.dispose();customTexture=null;
  $('surfaceMode').value=mode;$('up').value='z';const importedMode=mode.startsWith('scan-');$('up').disabled=mode==='cell'||importedMode;$('height').disabled=importedMode;$('detail').disabled=importedMode;$('preservedMeshPanel').hidden=!importedMode;if(importedMode){syncMeshSurfaceControls();$('meshDepth').value='1';$('meshDepthValue').textContent='1.0× · original depth';$('detail').value='0';uniforms.detail.value=0;$('originalMeshLink').href=loaded.userData.preservedMesh.originalUrl;}$('cellTerrainPanel').hidden=mode!=='cell';$('reliefStrength').disabled=!['geometry','hand100','cell'].includes(mode);$('reliefStrength').min=mode==='cell'?'.1':'0';$('reliefStrength').step=mode==='cell'?'.1':'1';
  $('reliefStrength').value=String(strength);$('reliefValue').textContent=strength+'× vertex displacement';
  $('height').value='1';
  if(wrinkleMode){const fieldMode=['geometry','baked'].includes(mode);for(const id of ['cell','cellGrid','palette'])$(id).disabled=!fieldMode;$('palette').value='rgb'}
  install(loaded,mode==='demo'?'Synthetic terrain · demo':importedMode?loaded.userData.preservedMesh.meta.label+' · original OBJ shape':mode==='cell'?'Single capture · walk now while detail streams':mode==='hand100'?'Hand + 100× wrinkle displacement':mode==='geometry'?'Wrinkle field · real displaced geometry':mode==='baked'?'Baked normal-map comparison':'Original hand');
  $('reliefNote').textContent=importedMode?'Z wrinkle depth stretches vertical relief. Select Original triangles and 1× depth to restore the OBJ surface. Smooth mode changes geometry; pore normals change lighting only. Walking and STL export follow the displayed mesh.':mode==='cell'?'Real vertex relief from untouched-reference RGB subtraction. Optical contrast is not measured depth. Full detail uses 991,232 surface triangles plus seam skirts.':mode==='hand100'?'Wrinkles move top-facing hand vertices using machine XY projection. 100× relief is separate from world scale. Placement is approximate; extreme relief may self-intersect.':mode==='geometry'?'The displacement field moves real vertices. Recomputed normals, walking raycasts and STL export use the altered geometry.':'Comparison mode. Select a geometry mode to change wrinkle displacement.';
 }catch(error){status('Surface could not load: '+error.message);$('surfaceMode').value=activeSurface}
 finally{if(token===loadSequence)$('surfaceMode').disabled=false}
}
$('surfaceMode').onchange=()=>selectSurface($('surfaceMode').value);
$('terrainCell').onchange=()=>selectSurface('cell');
$('walkingEye').oninput=()=>{eyeHeight=Number($('walkingEye').value)||3.2;$('walkingEyeValue').textContent=eyeHeight.toFixed(1)+' display units';if(walking){const floor=floorAt(camera.position.x,camera.position.z);if(floor!==null)camera.position.y=floor+eyeHeight}updateStats()};
function applyMeshDepth(value){
 if(!preservedMesh||!source)return;
 const factor=THREE.MathUtils.clamp(Number(value)||1,.1,100);
 const oldFloor=walking?floorAt(camera.position.x,camera.position.z):null;
 $('meshDepth').value=String(factor);$('meshDepthValue').textContent=factor.toFixed(1)+'×'+(factor===1?' · original depth':'');
 // Scale source Z before its orientation into world Y; also works on the flipped side.
 source.scale.z=factor;root.updateMatrixWorld(true);maxY=new THREE.Box3().setFromObject(root).max.y;
 if(walking){const newFloor=floorAt(camera.position.x,camera.position.z);if(oldFloor!==null&&newFloor!==null)camera.position.y+=newFloor-oldFloor}
 updateStats();activity();status('Z wrinkle depth '+factor.toFixed(1)+'× · '+(walking?'walking follows the adjusted surface':'1× restores original depth'));
}
$('meshDepth').oninput=()=>applyMeshDepth($('meshDepth').value);
function syncMeshSurfaceControls(){const smooth=$('meshSurface').value==='smooth';if(smooth&&Number($('meshSamples').value)<4)$('meshSamples').value='4';$('meshDensity').disabled=smooth;$('meshRadius').disabled=smooth;}
$('meshSurface').onchange=()=>{syncMeshSurfaceControls();if(preservedMesh){preservedMesh.smooth=$('meshSurface').value==='smooth';preservedMesh.samples=Number($('meshSamples').value)||4;}activity();status('Preparing surface · switches all patches together to avoid cracks');};
$('meshSamples').onchange=()=>{syncMeshSurfaceControls();if(!preservedMesh)return;preservedMesh.samples=Number($('meshSamples').value)||4;activity();status('Preparing selected mesh samples in the background');};
$('skinStrength').oninput=()=>{uniforms.skinStrength.value=Number($('skinStrength').value);activity()};
$('skinRepeat').oninput=()=>{uniforms.skinRepeat.value=Number($('skinRepeat').value);activity()};
$('skinColor').onchange=()=>{uniforms.neutralSkin.value=$('skinColor').value==='neutral'?1:0;activity()};
$('poreSeed').onclick=()=>{poreSeed++;const old=uniforms.skinNormal.value;uniforms.skinNormal.value=makePoreTexture();old.dispose();activity();status('New seeded skin pores · artistic shading only')};
$('resetMeshDepth').onclick=()=>applyMeshDepth(1);
$('meshEye').oninput=()=>{eyeHeight=Number($('meshEye').value)||3.2;$('meshEyeValue').textContent=eyeHeight.toFixed(1)+' display units';if(walking){const floor=floorAt(camera.position.x,camera.position.z);if(floor!==null)camera.position.y=floor+eyeHeight}updateStats()};
$('detailRadius').oninput=()=>{$('detailRadiusValue').textContent=Number($('detailRadius').value).toFixed(2)+' cell widths'};
let reliefUpdatePending=false;
$('reliefStrength').oninput=()=>{
 $('reliefValue').textContent=$('reliefStrength').value+'× vertex displacement';
 if(reliefUpdatePending)return;reliefUpdatePending=true;
 requestAnimationFrame(()=>{
  reliefUpdatePending=false;if(!source)return;
  const strength=Number($('reliefStrength').value);
  if(cellTerrain){source.scale.z=Math.max(.1,strength);root.updateMatrixWorld(true);maxY=new THREE.Box3().setFromObject(root).max.y;if(walking){const floor=floorAt(camera.position.x,camera.position.z);if(floor!==null)camera.position.y=floor+eyeHeight}return}
  if(setObjectRelief(source,strength)){
   root.updateMatrixWorld(true);maxY=new THREE.Box3().setFromObject(root).max.y;rebuildCellGrid();
   if(walking){const floor=floorAt(camera.position.x,camera.position.z);if(floor!==null)camera.position.y=Math.max(camera.position.y,floor+eyeHeight)}
   status(strength+'× relief applied to real vertex positions');
  }
 });
};
$('exportGeometry').onclick=()=>{
 if(!root)return;root.updateMatrixWorld(true);
 const bytes=new STLExporter().parse(root,{binary:true});
 const url=URL.createObjectURL(new Blob([bytes],{type:'model/stl'})),link=document.createElement('a');
 link.href=url;link.download='touch-landscape-'+activeSurface+'-'+world.scale+'scale-'+(preservedMesh?(preservedMesh.activeSmooth?'smooth-':'original-')+'z'+source.scale.z+'x-':'')+$('surfaceSide').value+'.stl';link.click();setTimeout(()=>URL.revokeObjectURL(url),10000);
 status('Exported loaded geometry in display-world units; STL contains geometry only.'+(preservedMesh?' Export includes currently loaded sampling and subdivision patches. Wait for all patches ready for the selected whole-surface density. Download original OBJ for the exact unscaled source.':'')+(cellTerrain?' Choose Entire cell under Detail coverage and wait for 64/64 ultra tiles for the million-triangle export.':''));
};
