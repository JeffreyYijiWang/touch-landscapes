// Pure height-field math shared by the background worker, collision and tests.
export const TILE_COUNT = 8;
export const MAX_SEGMENTS = 88;
export const MAX_SURFACE_TRIANGLES = TILE_COUNT ** 2 * MAX_SEGMENTS ** 2 * 2;
export function sampleHeight(field, width, height, u, v) {
  const x = Math.max(0, Math.min(1, u)) * (width - 1);
  const y = Math.max(0, Math.min(1, v)) * (height - 1);
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
  const a = field[iy * width + ix], b = field[iy * width + Math.min(ix + 1, width - 1)];
  const c = field[Math.min(iy + 1, height - 1) * width + ix];
  const d = field[Math.min(iy + 1, height - 1) * width + Math.min(ix + 1, width - 1)];
  return ((a * (1-fx) + b * fx) * (1-fy) + (c * (1-fx) + d * fx) * fy) / 65535;
}
export function buildTile(field, meta, tx, ty, segments) {
  if (!Number.isInteger(segments) || segments < 1 || segments > MAX_SEGMENTS) throw Error('Invalid tile detail');
  const [width, height] = meta.field_pixels, [sx, sy] = meta.span, amplitude = meta.amplitude;
  if (field.length !== width * height) throw Error('Height field size mismatch');
  const n = segments + 1, surfaceVertices = n * n;
  const positions = new Float32Array((surfaceVertices + 4*n) * 3);
  const normals = new Float32Array(positions.length), uvs = new Float32Array(positions.length / 3 * 2);
  const indices = new Uint32Array((2 * segments * segments + 8 * segments) * 3);
  let k = 0;
  const at = (u,v) => -sampleHeight(field,width,height,u,v)*amplitude;
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const i=y*n+x,u=(tx+x/segments)/TILE_COUNT,v=(ty+y/segments)/TILE_COUNT;
    positions.set([(u-.5)*sx,(.5-v)*sy,at(u,v)],i*3);uvs.set([u,1-v],i*2);
    const du=1/(width-1),dv=1/(height-1);
    const dx=(at(Math.min(1,u+du),v)-at(Math.max(0,u-du),v))/((Math.min(1,u+du)-Math.max(0,u-du))*sx);
    const dy=-(at(u,Math.min(1,v+dv))-at(u,Math.max(0,v-dv)))/((Math.min(1,v+dv)-Math.max(0,v-dv))*sy);
    const length=Math.hypot(dx,dy,1);normals.set([-dx/length,-dy/length,1/length],i*3);
    if(x<segments&&y<segments){const b=i+1,c=i+n,d=c+1;indices.set([i,c,b,b,c,d],k);k+=6}
  }
  // Downward skirts cover cracks where neighboring tiles have different detail.
  for(let edge=0;edge<4;edge++)for(let j=0;j<n;j++){
    const top=[j,j*n+segments,segments*n+segments-j,(segments-j)*n][edge];
    const bottom=surfaceVertices+edge*n+j;
    positions.set([positions[top*3],positions[top*3+1],-amplitude*2],bottom*3);
    normals.set(normals.subarray(top*3,top*3+3),bottom*3);uvs.set(uvs.subarray(top*2,top*2+2),bottom*2);
    if(j<segments){const next=[j+1,(j+1)*n+segments,segments*n+segments-j-1,(segments-j-1)*n][edge];indices.set([top,bottom,next,next,bottom,bottom+1],k);k+=6}
  }
  return {positions,normals,uvs,indices,tx,ty,segments};
}
export function desiredSegments(distance, radius, visible, forceFull=false) {
  if(forceFull)return MAX_SEGMENTS;
  if(distance < radius && visible)return MAX_SEGMENTS;
  if(distance < radius * 2 && visible)return 44;
  return 11;
}
export function sampleTileSurface(field, meta, u, v, segments) {
  const tx=Math.min(7,Math.floor(u*8)),ty=Math.min(7,Math.floor(v*8));
  const gx=(u*8-tx)*segments,gy=(v*8-ty)*segments;
  const ix=Math.min(segments-1,Math.floor(gx)),iy=Math.min(segments-1,Math.floor(gy)),fx=gx-ix,fy=gy-iy;
  const at=(x,y)=>-sampleHeight(field,...meta.field_pixels,(tx+x/segments)/8,(ty+y/segments)/8)*meta.amplitude;
  const a=at(ix,iy),b=at(ix+1,iy),c=at(ix,iy+1),d=at(ix+1,iy+1);
  return fx+fy<=1?a+fx*(b-a)+fy*(c-a):d+(1-fx)*(c-d)+(1-fy)*(b-d);
}
