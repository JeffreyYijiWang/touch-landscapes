import {buildTile} from './cell-terrain-core.js';
let field,meta;
self.onmessage=({data})=>{
  try{
    if(data.type==='init'){field=new Uint16Array(data.field);meta=data.meta;return}
    const tile=buildTile(field,meta,data.tx,data.ty,data.segments);
    self.postMessage({...tile,id:data.id},[tile.positions.buffer,tile.normals.buffer,tile.uvs.buffer,tile.indices.buffer]);
  }catch(error){self.postMessage({id:data.id,error:error.message})}
};
