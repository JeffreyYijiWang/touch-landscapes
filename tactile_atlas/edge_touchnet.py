"""Run an experimental three-channel Canny input through GS Mini TouchNet on an aligned scan."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from .alignment_data import Archive, Layer, load_layout, save_layout
from .touchnet import cnn_height
from .wrinkle_edges import Thresholds, crease_edges, trace_paths
from .wrinkles import analyze


MODEL_SIZE = (320,240)
DEFAULT_MODEL = Path(__file__).resolve().parents[1]/'research/py3dcal/gsmini.onnx'


def edge_image(rgb,depth,normal):
    return np.stack((rgb,depth,normal),axis=-1).astype(np.uint8)*255


def pixel_frame(center,angle,mm,size):
    """Map pixel centers to the scan plane in mm (right, down)."""
    theta = math.radians(angle)
    r = np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    linear = r@np.diag(np.array(mm)/size)
    matrix = np.eye(3)
    matrix[:2,:2] = linear
    matrix[:2,2] = center-linear@((np.array(size)-1)/2)
    return matrix


def frame(archive,s,size):
    return pixel_frame(archive.nominal_center(s.capture)+[s.dx,s.dy],s.angle,archive.mm,size)


def corners(matrix,size):
    w,h = size
    xy = np.array([[-.5,-.5],[w-.5,-.5],[w-.5,h-.5],[-.5,h-.5]])
    return xy@matrix[:2,:2].T+matrix[:2,2]


def region(transform,src_size,dest_size):
    xy = corners(transform,src_size)
    a = np.maximum(np.floor(xy.min(axis=0)+.5+1e-8).astype(int),0)
    b = np.minimum(np.ceil(xy.max(axis=0)+.5-1e-8).astype(int),dest_size)
    if np.any(b<=a):
        return None
    x,y = a
    w,h = b-a
    local = transform[:2].copy()
    local[:,2] -= a
    return (slice(y,y+h),slice(x,x+w)),(int(w),int(h)),local


def blend(dest,alpha,src,transform,opacity):
    size = src.shape[1::-1]
    area = region(transform,size,dest.shape[1::-1])
    if area is None:
        return
    sl,wh,local = area
    valid = cv2.warpAffine(np.ones(size[::-1],np.uint8),local,wh,flags=cv2.INTER_NEAREST)
    weight = valid.astype(np.float32)*(opacity/100)
    new_alpha = weight+alpha[sl]*(1-weight)
    fraction = weight/np.maximum(new_alpha,1e-12)
    src = cv2.warpAffine(src,local,wh,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if dest.ndim==3:
        fraction = fraction[:,:,None]
    result = dest[sl]+(src.astype(np.float32)-dest[sl])*fraction
    dest[sl] = np.rint(result) if dest.dtype==np.uint8 else result
    alpha[sl] = new_alpha


def compose_input(archive,layers,target,get_edges):
    """This exact function supplies both the editor preview and net.setInput's image."""
    size = archive.size
    dst = np.zeros((*size[::-1],3),np.uint8)
    alpha = np.zeros(size[::-1],np.float32)
    inv = np.linalg.inv(frame(archive,target,size))
    for s in layers:
        if not s.visible or not s.opacity:
            continue
        if region(inv@frame(archive,s,size),size,size) is None:
            continue
        edges = get_edges(s.capture)
        blend(dst,alpha,edges,inv@frame(archive,s,edges.shape[1::-1]),s.opacity)
    return cv2.resize(dst,MODEL_SIZE,interpolation=cv2.INTER_AREA)


def canvas(archive,layers):
    xy = np.vstack([corners(frame(archive,s,MODEL_SIZE),MODEL_SIZE) for s in layers])
    lo,hi = xy.min(axis=0),xy.max(axis=0)
    span = hi-lo
    ppm = min(40.,math.sqrt(18_000_000/np.prod(span)),10000/max(span))
    size = np.ceil(np.round(span*ppm,7)).astype(int)
    origin = np.eye(3)
    origin[:2,:2] /= ppm
    origin[:2,2] = lo+.5/ppm
    return tuple(size),origin,ppm


def render(archive,layers,tiles,name,transform,size):
    sample = tiles[layers[0].capture][name]
    image = np.zeros((*size[::-1],*sample.shape[2:]),sample.dtype)
    alpha = np.zeros(size[::-1],np.float32)
    inv = np.linalg.inv(transform)
    for s in layers:
        src = tiles[s.capture][name]
        blend(image,alpha,src,inv@frame(archive,s,src.shape[1::-1]),s.opacity)
    return image,alpha>0


def write_png(path,image,coverage):
    img = Image.fromarray(image).convert('RGBA')
    img.putalpha(Image.fromarray(coverage.astype(np.uint8)*255))
    img.save(path,compress_level=3)


def heatmap(path,field,coverage):
    # Keep valid zero responses visible and missing cells transparent.
    sample = field[::4,::4][coverage[::4,::4]]
    high = float(np.percentile(sample,99.5)) if len(sample) else 0.
    if high<=0:
        high = float(field.max())
    mapped = np.uint8(np.clip(field/max(high,1e-20),0,1)*255)
    colors = cv2.cvtColor(cv2.applyColorMap(mapped,cv2.COLORMAP_MAGMA),cv2.COLOR_BGR2RGB)
    write_png(path,colors,coverage)
    return high


def run(archive,layers,model,out,native_feed=None):
    layers = [s for s in layers if s.visible and s.opacity>0]
    if not layers:
        raise ValueError('Show at least one cell with opacity above zero.')
    size,world,ppm = canvas(archive,layers)
    net = cv2.dnn.readNetFromONNX(str(model))
    save_layout(out/'layout.json',archive,layers)
    tiles,stats = {},{}
    for s in layers:
        if native_feed is None:
            rgb,z,n,blank,small,ref = archive._fields(s.capture,cnn_inputs=True)
        else:
            rgb,z,n,blank = archive.fields(s.capture)
        if blank is None:
            raise ValueError(f'{s.capture} needs a paired untouched RGB for this comparison.')
        native,_,edges = crease_edges(rgb,z,n,blank,*archive.mm,s.thresholds)
        tiles[s.capture] = dict(rgb=rgb,edges=edge_image(edges['rgb'],edges['depth'],edges['normal']),
                                native=native.astype(np.uint8)*255)
        if native_feed is None:
            tiles[s.capture]['baseline'] = cnn_height(net,small,ref)
        stats[s.capture] = dict(cell=archive.tiles[s.capture]['cell'],canny_low_high_pct=s.thresholds.canny_levels())
    print(f'Prepared {len(layers)} calibrated RGB and Canny tiles.',flush=True)
    (out/'inputs').mkdir()
    if native_feed is not None:
        (out/'responses').mkdir()
    svg = ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox=f'0 0 {size[0]} {size[1]}')
    repeats = {}
    distinct_paths = 0
    for s in layers:
        local = frame(archive,s,MODEL_SIZE)
        key = (tuple(np.round(local.flatten(),8)),s.thresholds.min_extent_mm)
        if key not in repeats or native_feed is not None:
            # Self-subtraction leaves flat depth, front-facing normals and zero RGB residual.
            # Their Canny maps are all zero. This encoding is outside TouchNet's RGB training.
            if native_feed is None:
                inp = compose_input(archive,layers,s,lambda k:tiles[k]['edges'])
                output = cnn_height(net,inp,np.zeros_like(inp))
            else:
                from .native_feed import infer_frame
                inp,baseline,output,manifest = infer_frame(net,native_feed,layers,s,out)
                tiles[s.capture]['baseline'] = cv2.resize(baseline,archive.size,interpolation=cv2.INTER_AREA)
                stats[s.capture].update(input_tiles=len(manifest['tiles']),source_wh=manifest['source_wh'],
                                        native_input_sha256=manifest['decoded_sha256'])
                print(f"Traced {s.capture} from {len(manifest['tiles'])} native tiles.",flush=True)
            analysis_size = inp.shape[1::-1]
            radius = np.maximum(1,np.rint(2*np.array(analysis_size)/MODEL_SIZE).astype(int))
            near = cv2.dilate((inp>=32).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,tuple(2*radius+1)))
            support = near.sum(axis=2)>=2
            valley,_ = analyze(output,*archive.mm,contact=support)
            paths = trace_paths(valley,np.array(archive.mm)/analysis_size,s.thresholds.min_extent_mm)
            mask = np.zeros_like(valley,np.uint8)
            project = np.linalg.inv(world)@frame(archive,s,analysis_size)
            for pts,closed in paths:
                xy = pts.astype(int)
                mask[xy[:,1],xy[:,0]]=255
                mapped = pts@project[:2,:2].T+project[:2,2]+.5
                if closed:
                    mapped = np.vstack([mapped,mapped[0]])
                ET.SubElement(svg,'polyline',points=' '.join(f'{x:.2f},{y:.2f}' for x,y in mapped),
                              fill='none',stroke='#12a698',**{'stroke-width':'1.2','data-capture':s.capture})
            if native_feed is not None:
                # Only overview rasters are resampled, after inference and tracing.
                tiles[s.capture].update(edges=cv2.resize(inp,archive.size,interpolation=cv2.INTER_AREA),
                                        response=cv2.resize(output,archive.size,interpolation=cv2.INTER_AREA),
                                        model_lines=cv2.resize(cv2.dilate(mask,np.ones((3,3),np.uint8)),archive.size,interpolation=cv2.INTER_AREA))
                stats[s.capture]['experimental_traces'] = len(paths)
            else:
                repeats[key] = inp,output,mask,len(paths)
            distinct_paths += len(paths)
        if native_feed is not None:
            continue
        inp,output,mask,count = repeats[key]
        Image.fromarray(inp).save(out/'inputs'/f'{s.capture}.png')
        tiles[s.capture].update(response=output,model_lines=mask)
        stats[s.capture].update(input_sha256=hashlib.sha256(inp.tobytes()).hexdigest(),experimental_traces=count)
    ET.ElementTree(svg).write(out/'experimental-traces.svg',encoding='utf-8')
    def merged(name):
        return render(archive,layers,tiles,name,world,size)
    rgb,covered = merged('rgb')
    edges,_ = merged('edges')
    write_png(out/'combined-canny.png',edges,covered)
    del edges
    native,_ = merged('native')
    model_lines,_ = merged('model_lines')
    # The two colors retain source identity in the rendered trace map.
    native = native>=96
    experimental = model_lines>=96
    rgb[native] = [255,151,48]
    rgb[experimental] = [46,232,211]
    rgb[native & experimental] = [255,255,255]
    write_png(out/'wrinkle-traces.png',rgb,covered)
    values = {}
    for key,name in [('baseline','touchnet-rgb-height'),('response','touchnet-edge-response')]:
        numeric,_ = merged(key)
        values[name] = heatmap(out/(name+'.png'),numeric,covered)
    report = dict(pixels=[int(i) for i in size],pixels_per_mm=ppm,origin_mm=(world[:2,2]-.5/ppm).tolist(),
                  model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),cells=stats,
                  experimental_paths=distinct_paths,
                  input_mode='native 1:1 tiled' if native_feed is not None else 'resized overview',
                  rgb_height_and_edge_response_display_max=values,model_size=MODEL_SIZE,
                  input_channels=['RGB-minus-blank Canny','relative depth Canny','signed normal slopes Canny'],
                  reference='All-zero self-difference edge image. Experimental edge-input response is uncalibrated.',
                  traces='Native candidates orange; experimental valleys cyan; coincident pixels white.',
                  coverage_pixels=int(covered.sum()),native_display_pixels=int(native.sum()),
                  experimental_display_pixels=int(experimental.sum()),coincident_pixels=int((native&experimental).sum()))
    if native_feed is None:
        report['unique_inference_windows'] = len(repeats)
    else:
        report['native_input_tiles'] = sum(v['input_tiles'] for v in stats.values())
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(f'{size[0]} x {size[1]} px, {distinct_paths} experimental paths',flush=True)
    return report


def publish(archive,layers,model,destination,*,overview=False):
    if destination.exists():
        raise FileExistsError(f'Choose a new output folder: {destination}')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/'output'
        stage.mkdir()
        from .native_feed import NativeFeed
        feed = None if overview else NativeFeed(archive,temp)
        try:
            report = run(archive,layers,model,stage,feed)
        finally:
            if feed is not None:
                feed.edges.cache_clear()
        # Layout references are relative to the final location.
        layout = json.loads((stage/'layout.json').read_text(encoding='utf8'))
        import os
        try:
            layout['reconstruction'] = os.path.relpath(archive.root,destination)
        except ValueError:
            layout['reconstruction'] = str(archive.root)
        (stage/'layout.json').write_text(json.dumps(layout,indent=2),encoding='utf8')
        stage.rename(destination)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='Reconstruction directory or editor layout JSON')
    p.add_argument('destination',type=Path)
    p.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    p.add_argument('--overview',action='store_true',help='Use the legacy resized cell overview instead of native tiles')
    p.add_argument('--edge-percent',type=int)
    p.add_argument('--prominence-percent',type=int)
    p.add_argument('--min-extent-mm',type=float)
    p.add_argument('--feed',type=float,nargs=6,metavar=('RGB_LOW','RGB_HIGH','DEPTH_LOW','DEPTH_HIGH','NORMAL_LOW','NORMAL_HIGH'))
    args = p.parse_args()
    if args.source.is_file():
        archive,layers = load_layout(args.source)
    else:
        archive = Archive(args.source)
        layers = [Layer(k) for k in archive.tiles]
    changes = {k:v for k,v in vars(args).items() if k in ('edge_percent','prominence_percent','min_extent_mm') and v is not None}
    if args.feed:
        changes['feed_levels'] = tuple(zip(args.feed[::2],args.feed[1::2]))
    if changes:
        layers = [replace(s,thresholds=replace(s.thresholds,**changes)) for s in layers]
    publish(archive,layers,args.model,args.destination,overview=args.overview)
