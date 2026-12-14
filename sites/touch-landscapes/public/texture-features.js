// Spatial gradient histogram. A handcrafted optical descriptor, not a trained CNN.
export const FEATURE_VERSION='spatial-gradient-v1';
export function describePixels(rgba,w,h){
 const gray=new Float32Array(w*h);for(let i=0;i<gray.length;i++)gray[i]=(.2126*rgba[4*i]+.7152*rgba[4*i+1]+.0722*rgba[4*i+2])/255;
 const out=new Float64Array(128);let energy=0;
 for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++){const i=y*w+x,gx=gray[i+1]-gray[i-1],gy=gray[i+w]-gray[i-w],mag=Math.hypot(gx,gy),angle=(Math.atan2(gy,gx)+Math.PI)%Math.PI,bin=Math.min(7,Math.floor(angle/Math.PI*8)),cell=Math.min(3,Math.floor(y/h*4))*4+Math.min(3,Math.floor(x/w*4));out[cell*8+bin]+=mag;energy+=mag;}
 if(energy/(w*h)<.001)throw new Error('This image has too little texture for comparison.');
 for(let c=0;c<16;c++){let sum=0;for(let b=0;b<8;b++)sum+=out[c*8+b];for(let b=0;b<8;b++)out[c*8+b]=Math.sqrt(out[c*8+b]/(sum||1));}
 const norm=Math.hypot(...out);return Array.from(out,v=>v/norm);
}
export function distance(a,b){return Math.max(0,1-a.reduce((s,v,i)=>s+v*b[i],0))}
export function interpolateDescriptor(a,b,t){const d=a.map((v,i)=>v*(1-t)+b[i]*t),n=Math.hypot(...d);return d.map(v=>v/(n||1))}
