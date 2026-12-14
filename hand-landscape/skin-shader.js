// Seeded, seamless artistic microrelief. This is not captured GelSight data.
export function skinNormalData(size=512,seed=17){
 let state=seed>>>0;const random=()=>{state=(1664525*state+1013904223)>>>0;return state/4294967296};
 const height=new Float32Array(size*size),wrap=v=>(v%size+size)%size;
 for(const [cells,amplitude] of [[8,.7],[24,.35],[64,.14]]){
  const grid=Float32Array.from({length:cells*cells},random);
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
   const gx=x/size*cells,gy=y/size*cells,ix=Math.floor(gx),iy=Math.floor(gy);
   const u=(gx-ix)**2*(3-2*(gx-ix)),v=(gy-iy)**2*(3-2*(gy-iy));
   const a=grid[iy*cells+ix],b=grid[iy*cells+(ix+1)%cells],c=grid[((iy+1)%cells)*cells+ix],d=grid[((iy+1)%cells)*cells+(ix+1)%cells];
   height[y*size+x]+=amplitude*((a*(1-u)+b*u)*(1-v)+(c*(1-u)+d*u)*v);
  }
 }
 // Irregular pore dimples, wrapped at tile boundaries.
 for(let k=0;k<600;k++){
  const cx=random()*size,cy=random()*size,r=(1.2+random()*2.4)*size/512,depth=.25+random()*.5,extent=Math.ceil(3*r);
  for(let y=Math.floor(cy)-extent;y<=Math.ceil(cy)+extent;y++)for(let x=Math.floor(cx)-extent;x<=Math.ceil(cx)+extent;x++)height[wrap(y)*size+wrap(x)]-=depth*Math.exp(-((x-cx)**2+(y-cy)**2)/(2*r*r));
 }
 const data=new Uint8Array(size*size*4);
 for(let y=0;y<size;y++)for(let x=0;x<size;x++){
  const dx=(height[y*size+wrap(x+1)]-height[y*size+wrap(x-1)])*3,dy=(height[wrap(y+1)*size+x]-height[wrap(y-1)*size+x])*3;
  const length=Math.hypot(dx,dy,1),i=(y*size+x)*4;
  data[i]=Math.round((.5-dx/length*.5)*255);data[i+1]=Math.round((.5-dy/length*.5)*255);data[i+2]=Math.round((.5+1/length*.5)*255);data[i+3]=255;
 }
 return data;
}

export function injectSkinShader(shader,u){
 Object.assign(shader.uniforms,{uBacklight:u.backlight,uScatter:u.scatter,uStrength:u.strength,uDetail:u.detail,uWorldScale:u.worldScale,uSkinNormal:u.skinNormal,uSkinStrength:u.skinStrength,uSkinRepeat:u.skinRepeat,uNeutralSkin:u.neutralSkin});
 shader.vertexShader='varying vec3 skinWorld; varying vec2 skinUv;\n'+shader.vertexShader;
 shader.vertexShader=shader.vertexShader.replace('#include <worldpos_vertex>','#include <worldpos_vertex>\nskinWorld=(modelMatrix*vec4(transformed,1.0)).xyz; skinUv=uv;');
 shader.fragmentShader=`varying vec3 skinWorld; varying vec2 skinUv;
 uniform vec3 uBacklight; uniform float uScatter,uStrength,uDetail,uWorldScale,uSkinStrength,uSkinRepeat,uNeutralSkin;
 uniform sampler2D uSkinNormal;
 `+shader.fragmentShader;
 shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
  diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.56,.28,.20),uNeutralSkin);
  vec3 porePoint=skinWorld/uWorldScale;
  float pores=sin(porePoint.x*11.3+sin(porePoint.z*8.1))*sin(porePoint.z*13.7+sin(porePoint.x*6.8));
  diffuseColor.rgb*=1.0+uDetail*0.12*pores;`);
 // Apply after any captured normal map; the resulting normal feeds both PBR and backlight.
 shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_maps>',`#include <normal_fragment_maps>
  vec3 poreN=texture2D(uSkinNormal,skinUv*uSkinRepeat).xyz*2.0-1.0;
  poreN.xy*=uSkinStrength;
  vec3 dp1=dFdx(-vViewPosition),dp2=dFdy(-vViewPosition);
  vec2 duv1=dFdx(skinUv),duv2=dFdy(skinUv);
  vec3 dp2perp=cross(dp2,normal),dp1perp=cross(normal,dp1);
  vec3 poreT=dp2perp*duv1.x+dp1perp*duv2.x;
  vec3 poreB=dp2perp*duv1.y+dp1perp*duv2.y;
  float poreInv=inversesqrt(max(max(dot(poreT,poreT),dot(poreB,poreB)),1e-20));
  normal=normalize(poreT*poreInv*poreN.x+poreB*poreInv*poreN.y+normal*max(poreN.z,.05));
 `);
 shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
  vec3 lightView=(viewMatrix*vec4(uBacklight,1.0)).xyz;
  vec3 L=normalize(lightView+vViewPosition);
  float back=max(0.0,dot(-normal,L));
  float d=length(skinWorld-uBacklight)/uWorldScale;
  float lateral=length(skinWorld.xz-uBacklight.xz)/uWorldScale;
  float glow=pow(back,0.65)*exp(-lateral*0.009)*exp(-d*0.004);
  outgoingLight+=vec3(1.0,0.16,0.055)*glow*uScatter*uStrength*0.5;
  #include <opaque_fragment>`);
}
