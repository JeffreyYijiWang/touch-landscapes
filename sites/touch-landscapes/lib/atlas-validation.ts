export const CATEGORIES=['unlabelled','knuckles','finger joints','forehead','elbows','knees'];
export const FEATURE_VERSION='spatial-gradient-v1';
export function validateMetadata(d: any){
 if(!d||!CATEGORIES.includes(d.category)||typeof d.label!=='string'||d.label.length>120||!d.label.trim())throw new Error('Choose a category and a label of 1–120 characters.');
 if(!Number.isInteger(d.width)||!Number.isInteger(d.height)||d.width<8||d.height<8||d.width*d.height>100_000_000)throw new Error('Invalid image dimensions.');
 if(d.featureVersion!==FEATURE_VERSION||!Array.isArray(d.descriptor)||d.descriptor.length!==128||!d.descriptor.every((v:any)=>typeof v==='number'&&Number.isFinite(v)&&v>=0&&v<=1))throw new Error('Invalid texture descriptor.');
 const norm=Math.sqrt(d.descriptor.reduce((s:number,v:number)=>s+v*v,0));if(norm<.99||norm>1.01)throw new Error('Image has insufficient texture, or descriptor is not normalized.');
 return {...d,label:d.label.trim()};
}
export function imageMime(bytes:Uint8Array){
 if(bytes[0]===137&&bytes[1]===80&&bytes[2]===78&&bytes[3]===71)return 'image/png';
 if(bytes[0]===255&&bytes[1]===216&&bytes[2]===255)return 'image/jpeg';
 if(String.fromCharCode(...bytes.slice(0,4))==='RIFF'&&String.fromCharCode(...bytes.slice(8,12))==='WEBP')return 'image/webp';
 throw new Error('Only PNG, JPEG and WebP images are accepted.');
}
