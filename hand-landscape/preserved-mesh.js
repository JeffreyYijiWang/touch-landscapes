import * as THREE from 'three';
import {originalHeight,originalNormals,buildPreservedPatch,patchLayout,choosePatchDetails,samplingPlan} from './preserved-mesh-core.js';
const BASE='../landscape/assets/imported/';
let catalog;
export const importedCatalog=()=>catalog??=fetch(BASE+'manifest.json').then(r=>{if(!r.ok)throw Error('Mesh catalog unavailable');return r.json()}).catch(e=>{catalog=null;throw e});
function geometry(data,patch,meta){
 const g=new THREE.BufferGeometry();
 g.setAttribute('position',new THREE.BufferAttribute(data.positions,3));g.setAttribute('normal',new THREE.BufferAttribute(data.normals,3));g.setAttribute('uv',new THREE.BufferAttribute(data.uvs,2));g.setIndex(new THREE.BufferAttribute(data.indices,1));
 g.boundingBox=new THREE.Box3(new THREE.Vector3(patch.x,-patch.y-patch.h,meta.bounds[0][2]),new THREE.Vector3(patch.x+patch.w,-patch.y,meta.bounds[1][2]));g.boundingSphere=g.boundingBox.getBoundingSphere(new THREE.Sphere());return g;
}
export async function loadPreservedMesh(id){
 const manifest=await importedCatalog(),meta=manifest.meshes.find(m=>m.id===id);if(!meta)throw Error('Unknown supplied mesh');
 const [response,texture]=await Promise.all([fetch(BASE+meta.z),new THREE.TextureLoader().loadAsync(BASE+meta.color)]);
 if(!response.ok){texture.dispose();throw Error('Original vertex data unavailable')}
 const z=new Float64Array(await response.arrayBuffer());if(z.length!==meta.width*meta.height){texture.dispose();throw Error('Invalid vertex data')}
 const normals=originalNormals(z,meta),group=new THREE.Group(),material=new THREE.MeshStandardMaterial({map:texture,side:THREE.DoubleSide});texture.colorSpace=THREE.SRGBColorSpace;
 const patches=patchLayout(meta);
 for(const patch of patches){patch.base=geometry(buildPreservedPatch(z,normals,meta,patch,1),patch,meta);patch.mesh=new THREE.Mesh(patch.base,material);patch.factor=patch.target=1;group.add(patch.mesh);if(patch.id%20===19)await new Promise(r=>setTimeout(r,0))}
 let worker,failed=false,busy=false,disposed=false,lastUpdate=-Infinity,lastFactor=0,lastRadius=0,lastSamples=0;
 let activeSmooth=false,generation=0,transition=null;
 try{worker=new Worker(new URL('./preserved-mesh-worker.js',import.meta.url),{type:'module'});worker.postMessage({type:'init',z:z.buffer,meta})}catch{failed=true}
 function clearTransition(){if(transition)for(const g of transition.geometries.values())g.dispose();transition=null;generation++}
 function replace(p,g,factor){const old=p.mesh.geometry;p.mesh.geometry=g;p.factor=p.target=factor;if(old!==p.base)old.dispose()}
 function refineNext(){
  if(disposed||busy||!worker||failed)return;
  const next=transition?patches.find(p=>!transition.geometries.has(p.id)):patches.filter(p=>p.target!==p.factor).sort((a,b)=>a.distance-b.distance)[0];
  if(next){busy=true;worker.postMessage({patch:{id:next.id,x:next.x,y:next.y,w:next.w,h:next.h,triangles:next.triangles},factor:transition?transition.factor:next.target,smooth:transition?transition.smooth:activeSmooth,generation})}
 }
 function renderedHeight(x,y){
  // Smooth mode walks on the actual displayed triangles, including while a new surface builds.
  const patch=patches.find(p=>x>=p.x&&x<=p.x+p.w&&y>=p.y&&y<=p.y+p.h);
  const n=Math.sqrt(patch.factor),cols=patch.w*n+1,px=(x-patch.x)*n,py=(y-patch.y)*n;
  const ix=Math.min(patch.w*n-1,Math.floor(px)),iy=Math.min(patch.h*n-1,Math.floor(py)),u=px-ix,v=py-iy;
  const a=iy*cols+ix,b=a+1,c=a+cols,d=c+1,values=patch.mesh.geometry.attributes.position.array;
  return u+v<=1?values[a*3+2]*(1-u-v)+values[b*3+2]*u+values[c*3+2]*v:values[d*3+2]*(u+v-1)+values[c*3+2]*(1-u)+values[b*3+2]*(1-v);
 }
 const controller={group,meta,patches,factor:100,samples:1,smooth:false,radius:.2,originalUrl:BASE+meta.original,
  get activeSmooth(){return activeSmooth},
  floorAt(x,worldZ){const p=group.worldToLocal(new THREE.Vector3(x,0,worldZ));if(p.x<0||p.x>meta.width-1||p.y>0||p.y<1-meta.height)return null;p.z=activeSmooth?renderedHeight(p.x,-p.y):originalHeight(z,meta,p.x,-p.y);return group.localToWorld(p).y},
  spawnPoint(){const p=group.localToWorld(new THREE.Vector3((meta.width-1)/2,-(meta.height-1)/2,0));p.y=controller.floorAt(p.x,p.z);return p},
  update(camera,now){
   if(disposed)return;
   const smooth=!!controller.smooth,sampling=samplingPlan(meta,smooth?Math.max(4,controller.samples):controller.samples);
   const needsTransition=smooth!==activeSmooth||(smooth&&patches[0].factor!==sampling.factor);
   if(needsTransition){
    if(!transition||transition.smooth!==smooth||transition.factor!==sampling.factor){clearTransition();transition={smooth,factor:sampling.factor,geometries:new Map()}}
    refineNext();return;
   }
   if(transition)clearTransition();
   if(activeSmooth)return; // Uniform samples keep curved patch edges watertight; no mixed-detail seams.
   if(now-lastUpdate>250||lastFactor!==controller.factor||lastRadius!==controller.radius||lastSamples!==controller.samples){
    lastUpdate=now;lastFactor=controller.factor;lastRadius=controller.radius;lastSamples=controller.samples;camera.updateMatrixWorld(true);group.updateWorldMatrix(true,false);
    const local=group.worldToLocal(camera.position.clone()),frustum=new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse));
    const candidates=patches.map(p=>({id:p.id,triangles:p.triangles,distance:Math.hypot(local.x-p.x-p.w/2,local.y+p.y+p.h/2,local.z),foot:local.x>=p.x&&local.x<=p.x+p.w&&-local.y>=p.y&&-local.y<=p.y+p.h,visible:frustum.intersectsObject(p.mesh)}));
    const plan=choosePatchDetails(candidates,controller.factor,meta.triangles,controller.radius*(meta.width-1),sampling.budget,sampling.factor);
    for(const p of patches){const target=plan.targets.get(p.id);p.distance=candidates[p.id].distance;if(p.factor!==1&&p.factor!==target)replace(p,p.base,1);p.target=target}
   }
   refineNext();
  },
  stats(){const faces=patches.reduce((n,p)=>n+p.mesh.geometry.index.count/3,0),s=samplingPlan(meta,controller.smooth?Math.max(4,controller.samples):controller.samples),ready=patches.filter(p=>p.factor>=s.factor).length;return `${activeSmooth?'Smooth cubic surface':'Original triangle surface'} · ${s.width.toLocaleString()} × ${s.height.toLocaleString()} samples · ${transition?transition.geometries.size:ready}/${patches.length} patches ${transition?'prepared for seamless switch':'ready'} · ${faces.toLocaleString()} loaded triangles · ${s.triangles.toLocaleString()} whole-surface triangle target${activeSmooth?' · uniform detail across patch edges':` · ${controller.factor}× near-camera density · ${s.budget.toLocaleString()} live budget`}${failed?' · worker unavailable; current surface retained':busy?' · refining…':''}`},
  dispose(){disposed=true;worker?.terminate();clearTransition();for(const p of patches)if(p.mesh.geometry!==p.base)p.base.dispose()}
 };
 if(worker){worker.onerror=()=>{failed=true;busy=false;clearTransition();worker.terminate()};worker.onmessage=({data})=>{
  busy=false;if(disposed)return;if(data.error){failed=true;clearTransition();worker.terminate();return}
  if(data.generation!==generation){refineNext();return}
  const p=patches[data.id];
  if(transition){
   if(data.smooth===transition.smooth&&data.factor===transition.factor){
    transition.geometries.set(p.id,geometry(data,p,meta));
    if(transition.geometries.size===patches.length){
     for(const patch of patches)replace(patch,transition.geometries.get(patch.id),transition.factor);
     activeSmooth=transition.smooth;transition=null;lastUpdate=-Infinity;
     controller.onSurfaceChanged?.();
    }
   }
  }else if(!activeSmooth&&!data.smooth&&data.factor===p.target)replace(p,geometry(data,p,meta),data.factor);
  refineNext();
 }};
 group.userData.preservedMesh=controller;return controller;
}
