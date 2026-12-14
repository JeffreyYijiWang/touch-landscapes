const assert = require('node:assert/strict');
const {inflateSync} = require('node:zlib');
require('../vendor/gelsight/gelsight_p5/export-utils.js');
const api = globalThis.GelSightExport;
const maps = api.createSurfaceMaps(new Float32Array([-3,-1,0,2]),2,2);
const decoded = api.decodeDepthPng16(maps.heightPng);
assert.equal(decoded.width,3000); assert.equal(decoded.height,2000);
assert.equal(decoded.depth[0],-3); assert.equal(decoded.depth.at(-1),2);
assert.equal(maps.normalPng[24],8); assert.equal(maps.normalPng[25],2);
const buf = Buffer.from(maps.normalPng);
assert.equal(buf.readUInt32BE(16),3000); assert.equal(buf.readUInt32BE(20),2000);
let idat = [], offset = 8;
while (offset < buf.length) {
  const n = buf.readUInt32BE(offset), type = buf.toString('ascii',offset+4,offset+8);
  if (type === 'IDAT') idat.push(buf.subarray(offset+8,offset+8+n));
  offset += n+12;
}
const raw = inflateSync(Buffer.concat(idat)), i = 1000*(1+3000*3)+1+1500*3;
const length = Math.hypot(2,3,1);
[-2,3,1].forEach((v,c)=>assert.ok(Math.abs((raw[i+c]/127.5-1)-v/length)<.005));
const saddle = api.createSurfaceMaps(new Float32Array([0,0,0,1]),2,2,5,5);
assert.equal(api.decodeDepthPng16(saddle.heightPng).depth[12],0);
assert.throws(()=>api.createSurfaceMaps([0,NaN,0,1],2,2),/finite/);
console.log('Surface map PNG dimensions, signed height, normals, mesh interpolation and invalid data checks passed');
