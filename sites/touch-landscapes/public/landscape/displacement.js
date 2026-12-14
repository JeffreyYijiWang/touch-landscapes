const ASSETS = '../wrinkle-landscape/assets/';
let metadataPromise;
async function json(url) {
  const response=await fetch(url);
  if(!response.ok)throw new Error(`Could not load ${url} (${response.status})`);
  return response.json();
}
async function floats(url) {
  const response=await fetch(url);
  if(!response.ok)throw new Error(`Could not load vertex data (${response.status})`);
  return new Float32Array(await response.arrayBuffer());
}
export function displaceGeometry(geometry, base, delta, strength) {
  if(!Number.isFinite(strength)||strength<0||strength>100)throw new Error('Relief strength must be between 0 and 100');
  const positions=geometry.attributes.position;
  if(base.length!==positions.count*3||delta.length!==base.length)throw new Error('Displacement vertex count mismatch');
  for(let i=0;i<base.length;i++)positions.array[i]=base[i]+delta[i]*strength;
  positions.needsUpdate=true;
  geometry.computeVertexNormals();geometry.computeBoundingBox();geometry.computeBoundingSphere();
}
export function setObjectRelief(object,strength) {
  let changed=0;
  object.traverse(mesh=>{
    const data=mesh.geometry?.userData?.relief;
    if(!data)return;
    displaceGeometry(mesh.geometry,data.base,data.delta,strength);changed++;
  });
  return changed;
}
export async function loadReliefAsset(kind,loader) {
  metadataPromise??=json(ASSETS+'displacement.json');
  const metadata=await metadataPromise,config=metadata[kind];
  if(!config)throw new Error('Unknown displacement asset');
  const [gltf,records]=await Promise.all([
    new Promise((resolve,reject)=>loader.load(ASSETS+config.asset,resolve,undefined,reject)),
    Promise.all(config.meshes.map(async entry=>({...entry,base:await floats(ASSETS+entry.base),delta:await floats(ASSETS+entry.delta)})))
  ]);
  let bound=0;
  gltf.scene.traverse(mesh=>{
    if(!mesh.isMesh)return;
    const record=records.find(r=>r.name===mesh.name);
    if(!record)throw new Error(`No displacement data for ${mesh.name}`);
    if(record.vertices!==mesh.geometry.attributes.position.count)throw new Error('Baked mesh and displacement data do not match');
    mesh.geometry.userData.relief={base:record.base,delta:record.delta};
    displaceGeometry(mesh.geometry,record.base,record.delta,config.initial_strength);bound++;
  });
  if(bound!==records.length)throw new Error('Missing displaced mesh');
  return {scene:gltf.scene,strength:config.initial_strength};
}
