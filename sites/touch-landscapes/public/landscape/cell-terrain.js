import * as THREE from 'three';
import {buildTile,sampleHeight,sampleTileSurface,desiredSegments,TILE_COUNT,MAX_SURFACE_TRIANGLES} from './cell-terrain-core.js';
const BASE='../wrinkle-landscape/assets/cells/';
const yieldFrame=()=>new Promise(resolve=>setTimeout(resolve,0));
let catalogPromise;
export function cellCatalog(){return catalogPromise??=fetch(BASE+'manifest.json').then(r=>{if(!r.ok)throw Error('Cell catalog unavailable');return r.json()}).catch(e=>{catalogPromise=null;throw e})}
function geometry(data,meta){
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(data.positions,3));g.setAttribute('normal',new THREE.BufferAttribute(data.normals,3));g.setAttribute('uv',new THREE.BufferAttribute(data.uvs,2));g.setIndex(new THREE.BufferAttribute(data.indices,1));
  // Stable bounds avoid moving the world/camera when a finer tile arrives.
  const [sx,sy]=meta.span;
  g.boundingBox=new THREE.Box3(new THREE.Vector3((data.tx/TILE_COUNT-.5)*sx,(.5-(data.ty+1)/TILE_COUNT)*sy,-meta.amplitude*2),new THREE.Vector3(((data.tx+1)/TILE_COUNT-.5)*sx,(.5-data.ty/TILE_COUNT)*sy,0));
  g.boundingSphere=g.boundingBox.getBoundingSphere(new THREE.Sphere());return g;
}
export async function loadCellTerrain(index){
  const catalog=await cellCatalog();const meta=catalog.cells.find(c=>c.index===Number(index))||catalog.cells.find(c=>c.index===catalog.default_cell);
  const [response,texture]=await Promise.all([fetch(BASE+meta.height),new THREE.TextureLoader().loadAsync(BASE+meta.color)]);
  if(!response.ok){texture.dispose();throw Error('Cell height samples unavailable')}
  const field=new Uint16Array(await response.arrayBuffer());
  if(field.length!==meta.field_pixels[0]*meta.field_pixels[1]){texture.dispose();throw Error('Invalid cell height samples')}
  texture.colorSpace=THREE.SRGBColorSpace;
  const group=new THREE.Group(),material=new THREE.MeshStandardMaterial({map:texture,side:THREE.DoubleSide});
  const tiles=[];
  for(let ty=0;ty<TILE_COUNT;ty++){
    for(let tx=0;tx<TILE_COUNT;tx++){
      const coarse=geometry(buildTile(field,meta,tx,ty,11),meta),mesh=new THREE.Mesh(coarse,material);
      group.add(mesh);tiles.push({tx,ty,mesh,coarse,segments:11,target:11});
    }
    await yieldFrame();
  }
  let worker=null,failed=false,busy=false,disposed=false,lastUpdate=-Infinity,requestId=0;
  try{worker=new Worker(new URL('./cell-terrain-worker.js',import.meta.url),{type:'module'});worker.postMessage({type:'init',field:field.buffer,meta})}
  catch{failed=true}
  const controller={group,meta,tiles,field,full:false,radius:.35,
    spawnPoint(){
      const [w,h]=meta.field_pixels;let best=-1,bu=.5,bv=.5;
      // Start within a central groove, rather than on a flat corner of the gel.
      for(let y=Math.floor(h*.3);y<h*.7;y+=4)for(let x=Math.floor(w*.3);x<w*.7;x+=4){
        if(field[y*w+x]>best){best=field[y*w+x];bu=x/(w-1);bv=y/(h-1)}
      }
      const p=group.localToWorld(new THREE.Vector3((bu-.5)*meta.span[0],(.5-bv)*meta.span[1],0));
      p.y=controller.floorAt(p.x,p.z);return p;
    },
    floorAt(x,z){
      const p=group.worldToLocal(new THREE.Vector3(x,0,z));
      const u=p.x/meta.span[0]+.5,v=.5-p.y/meta.span[1];
      if(u<0||u>1||v<0||v>1)return null;
      const tile=tiles[Math.min(7,Math.floor(v*8))*8+Math.min(7,Math.floor(u*8))];
      p.z=sampleTileSurface(field,meta,u,v,tile.segments);
      return group.localToWorld(p).y;
    },
    update(camera,now){
      if(disposed)return;
      if(now-lastUpdate>200){
        lastUpdate=now;camera.updateMatrixWorld(true);group.updateWorldMatrix(true,false);
        const local=group.worldToLocal(camera.position.clone());
        const frustum=new THREE.Frustum().setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse));
        for(const tile of tiles){
          const cx=((tile.tx+.5)/TILE_COUNT-.5)*meta.span[0],cy=(.5-(tile.ty+.5)/TILE_COUNT)*meta.span[1];
          tile.distance=Math.hypot(local.x-cx,local.y-cy,local.z);
          // Always retain finest detail under the walker, including behind their view.
          const foot=Math.hypot(local.x-cx,local.y-cy)<meta.span[0]/TILE_COUNT;
          const visible=foot||frustum.intersectsObject(tile.mesh);
          tile.target=desiredSegments(tile.distance,controller.radius*meta.span[0],visible,controller.full);
          if(foot)tile.target=88;
          if(tile.target===11&&tile.segments!==11){tile.mesh.geometry.dispose();tile.mesh.geometry=tile.coarse;tile.segments=11}
        }
      }
      if(!busy&&worker&&!failed){
        const next=tiles.filter(t=>t.target>11&&t.target!==t.segments).sort((a,b)=>a.distance-b.distance)[0];
        if(next){busy=true;worker.postMessage({type:'tile',tx:next.tx,ty:next.ty,segments:next.target,id:++requestId})}
      }
    },
    stats(){
      const count=tiles.reduce((n,t)=>n+t.mesh.geometry.index.count/3,0),high=tiles.filter(t=>t.segments===88).length;
      return `${count.toLocaleString()} loaded triangles (includes seam skirts) · ${high}/64 ultra tiles · ${MAX_SURFACE_TRIANGLES.toLocaleString()} surface triangles at full detail${failed?' · worker unavailable; coarse terrain remains usable':busy?' · refining nearby terrain…':' · ready to explore'}`;
    },
    dispose(){disposed=true;worker?.terminate();for(const t of tiles)if(t.mesh.geometry!==t.coarse)t.coarse.dispose()}
  };
  if(worker){worker.onerror=()=>{failed=true;busy=false;worker.terminate()};worker.onmessage=({data})=>{
    busy=false;if(disposed)return;if(data.error){failed=true;worker.terminate();return}
    const tile=tiles.find(t=>t.tx===data.tx&&t.ty===data.ty);
    if(tile.target!==data.segments)return; // Camera moved while this tile was generated.
    const old=tile.mesh.geometry;tile.mesh.geometry=geometry(data,meta);tile.segments=data.segments;
    if(old!==tile.coarse)old.dispose();
  }}
  group.userData.cellTerrain=controller;
  return controller;
}
