import {originalNormals,buildPreservedPatch} from './preserved-mesh-core.js';
let z,meta,normals;
self.onmessage=({data})=>{
 try{
  if(data.type==='init'){z=new Float64Array(data.z);meta=data.meta;normals=originalNormals(z,meta);return}
  const mesh=buildPreservedPatch(z,normals,meta,data.patch,data.factor,data.smooth);
  mesh.generation=data.generation;
  self.postMessage(mesh,[mesh.positions.buffer,mesh.normals.buffer,mesh.uvs.buffer,mesh.indices.buffer]);
 }catch(error){self.postMessage({error:error.message})}
};
