"""Export a procedural GLSL texture approximation and a self-contained WebGL bean preview."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def fit_waves(image,limit=256):
    h,w=image.shape[:2]
    spectrum=np.fft.fft2(image.astype(np.float64)/255,axes=(0,1))/(h*w)
    yy,xx=np.indices((h,w))
    flat=yy*w+xx
    partner=((-yy)%h)*w+((-xx)%w)
    canonical=(flat<partner)
    strength=np.sum(np.abs(spectrum)**2,axis=2)
    candidates=np.flatnonzero(canonical)
    ranked=candidates[np.argsort(strength.ravel()[candidates])[::-1]][:limit]
    waves=[]
    for index in ranked:
        y,x=divmod(int(index),w)
        c=spectrum[y,x]*2
        waves.append(dict(frequency=[x if x<=w//2 else x-w,y if y<=h//2 else y-h],
                          cosine=c.real.tolist(),sine=(-c.imag).tolist()))
    return dict(width=w,height=h,dc=spectrum[0,0].real.tolist(),waves=waves)


def evaluate(model,uv,count=None):
    uv=np.asarray(uv)
    result=np.broadcast_to(model['dc'],(*uv.shape[:-1],3)).copy()
    for wave in model['waves'][:count]:
        phase=2*np.pi*(uv@np.array(wave['frequency']))
        result+=np.cos(phase)[...,None]*wave['cosine']+np.sin(phase)[...,None]*wave['sine']
    return np.clip(result,0,1)


def glsl(model):
    def vector(values):
        return 'vec'+str(len(values))+'('+','.join(format(float(v),'.10f') for v in values)+')'
    n=len(model['waves'])
    arrays=[]
    for name,key,width in [('waveFrequency','frequency',2),('waveCosine','cosine',3),('waveSine','sine',3)]:
        values=',\n'.join(vector(w[key]) for w in model['waves'])
        arrays.append(f'const vec{width} {name}[{n}]=vec{width}[{n}](\n{values}\n);')
    return f"""// Generated from bean-texture.png. UV origin is the top-left of the source image.
// Returns an sRGB-encoded color approximation. Convert to linear for PBR lighting.
// No image sampler or tactile depth data is used.
const int MAX_WAVES={n};
const vec3 waveDC={vector(model['dc'])};
"""+'\n'.join(arrays)+"""
vec3 approximateTexture(vec2 uvTopDown,int count){
    vec3 color=waveDC;
    for(int i=0;i<MAX_WAVES;i++){
        if(i>=count)break;
        float phase=6.28318530718*dot(waveFrequency[i],uvTopDown);
        color+=waveCosine[i]*cos(phase)+waveSine[i]*sin(phase);
    }
    return clamp(color,0.0,1.0);
}
"""


VERTEX="""#version 300 es
precision highp float;
layout(location=0) in vec3 aPosition;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
uniform vec2 uRotation;
uniform float uAspect;
uniform bool uFlat;
out vec2 vUV;
out vec3 vNormal;
vec3 rotatePoint(vec3 p){
    float c=cos(uRotation.x),s=sin(uRotation.x);
    p=vec3(p.x,c*p.y-s*p.z,s*p.y+c*p.z);
    c=cos(uRotation.y);s=sin(uRotation.y);
    return vec3(c*p.x+s*p.z,p.y,-s*p.x+c*p.z);
}
void main(){
    vUV=aUV;
    if(uFlat){
        gl_Position=vec4(aPosition.xy*vec2(.92,.72),0,1);
        vNormal=vec3(0,0,1);
    }else{
        vec3 p=rotatePoint(aPosition);
        gl_Position=vec4(.78*p.x/uAspect,.78*p.y,.15*p.z,1);
        vNormal=rotatePoint(aNormal);
    }
}
"""

FRAGMENT_HEAD="""#version 300 es
precision highp float;
in vec2 vUV;
in vec3 vNormal;
uniform int uWaveCount;
uniform bool uFlat;
out vec4 fragColor;
"""
FRAGMENT_TAIL="""
vec3 toLinear(vec3 c){
    return mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(vec3(.04045),c));
}
vec3 toSrgb(vec3 c){
    return mix(c*12.92,1.055*pow(max(c,0.0),vec3(1.0/2.4))-.055,step(vec3(.0031308),c));
}
void main(){
    vec3 color=approximateTexture(vUV,uWaveCount);
    if(!uFlat){
        float light=.35+.65*max(0.0,dot(normalize(vNormal),normalize(vec3(-.3,.6,1))));
        color=toSrgb(toLinear(color)*light);
    }
    fragColor=vec4(color,1);
}
"""


def export(source,out,limit=256):
    out.mkdir(parents=True,exist_ok=True)
    image=np.asarray(Image.open(source).convert('RGB'))
    model=fit_waves(image,limit)
    code=glsl(model)
    (out/'fourier_texture.glsl').write_text(code,encoding='utf8')
    (out/'bean.vert').write_text(VERTEX)
    fragment=FRAGMENT_HEAD+code+FRAGMENT_TAIL
    (out/'bean.frag').write_text(fragment)
    (out/'wave-coefficients.json').write_text(json.dumps(model,separators=(',',':')))
    template=Path(__file__).with_name('procedural_texture.html').read_text(encoding='utf8')
    page=template.replace('/*COUNT*/',str(len(model['waves']))).replace('/*VERTEX*/',json.dumps(VERTEX)).replace('/*FRAGMENT*/',json.dumps(fragment))
    (out/'index.html').write_text(page,encoding='utf8')
    yy,xx=np.indices((max(1,image.shape[0]//3),max(1,image.shape[1]//3)))
    uv=np.stack((xx/xx.shape[1],yy/yy.shape[0]),axis=-1)
    approx=np.uint8(np.rint(evaluate(model,uv)*255))
    Image.fromarray(approx).save(out/'approximate-texture.png')
    reference=np.asarray(Image.fromarray(image).resize((approx.shape[1],approx.shape[0]),Image.Resampling.BILINEAR))
    Image.fromarray(np.hstack([reference,approx])).save(out/'original-and-shader.png')
    (out/'README.txt').write_text(
        'Open index.html to rotate the bean and change the wave count. The page is self-contained.\n'
        'fourier_texture.glsl defines approximateTexture(uvTopDown, count).\n'
        'Its output is sRGB color. Use linear color for lighting. The included shader handles this.\n'
        'This approximation retains broad color and lighting patterns. Fine wrinkles are reduced.\n'
        'The bean shape is authored independently of depth. Shader coefficients describe color only.\n'
        'UVs repeat with period one. The source patch edges differ, so wrapping may expose a seam.\n')
    print(out.resolve(),len(model['waves']),'waves')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--waves',type=int,default=256)
    args=p.parse_args()
    if not 1<=args.waves<=256:p.error('Use 1 to 256 waves')
    export(args.source,args.output,args.waves)

