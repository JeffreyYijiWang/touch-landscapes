"""Split source images into fixed-size PNGs, preserving every original pixel."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image


TILE_SIZE = (320,240)


def windows(width,height):
    tw,th = TILE_SIZE
    for y in range(0,height,th):
        for x in range(0,width,tw):
            yield x,y,min(tw,width-x),min(th,height-y)


def tile_name(x,y):
    return f'y{y:05d}_x{x:05d}.png'


def extract(array,box):
    x,y,w,h = box
    tw,th = TILE_SIZE
    values = array[y:y+h,x:x+w]
    if (w,h)==TILE_SIZE:
        return np.ascontiguousarray(values)
    return np.pad(values,[(0,th-h),(0,tw-w)]+[(0,0)]*(values.ndim-2),mode='edge')


def write_grid(size,folder,get_tile):
    folder.mkdir()
    w,h = size
    records = []
    digest = hashlib.sha256()
    strip = None
    for box in windows(w,h):
        x,y,width,height = box
        name = tile_name(x,y)
        tile = get_tile(box)
        Image.fromarray(tile).save(folder/name,compress_level=2)
        if x==0:
            strip = np.empty((height,w,*tile.shape[2:]),tile.dtype)
        strip[:,x:x+width] = tile[:height,:width]
        if x+width==w:
            digest.update(strip)
        records.append(dict(file=name,source_xywh=box))
    manifest = dict(source_wh=[w,h],tile_wh=TILE_SIZE,padding='repeat last valid row or column',
                    decoded_sha256=digest.hexdigest(),tiles=records)
    (folder/'tiles.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest


def save_tiles(array,folder):
    return write_grid(array.shape[1::-1],folder,lambda box:extract(array,box))


def export_edges(source,destination):
    from .alignment_data import Archive,Layer,load_layout
    from .native_feed import NativeFeed
    if source.is_dir():
        archive = Archive(source)
        layers = [Layer(k) for k in archive.tiles]
    else:
        archive,layers = load_layout(source)
    layers = [s for s in layers if s.visible and s.opacity]
    if not layers or destination.exists():
        raise ValueError('Choose visible cells and a new output directory')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/'tiles'
        stage.mkdir()
        feed = NativeFeed(archive,temp)
        summary = []
        for layer in layers:
            size,roi = feed.info(layer.capture)
            meta = write_grid(size,stage/layer.capture,lambda box:feed.tile(layers,layer,box))
            summary.append(dict(folder=layer.capture,size=size,cell_roi_xywh=roi,count=len(meta['tiles']),
                                canny_thresholds=layer.thresholds.canny_levels()))
            print(f'{len(summary)}/{len(layers)} native edge frames',flush=True)
        feed.edges.cache_clear()
        (stage/'index.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        stage.rename(destination)
    return summary


def export(source,destination):
    if destination.exists():
        raise FileExistsError(f'Choose a new output directory: {destination}')
    if source.is_file() and source.suffix.lower()!='.json':
        paths = [source]
    else:
        from .alignment_data import Archive,load_layout
        if source.is_file() and source.name!='reconstruction.json':
            archive,layers = load_layout(source)
            keys = [s.capture for s in layers if s.visible and s.opacity]
        else:
            archive = Archive(source if source.is_dir() else source.parent)
            keys = list(archive.tiles)
        paths = [archive.root/'captures'/'gelsight'/f'{k}.png' for k in keys]
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/'tiles'
        stage.mkdir()
        summary = []
        for path in paths:
            with Image.open(path) as image:
                if image.mode=='P':
                    image = image.convert('RGBA' if 'transparency' in image.info else 'RGB')
                meta = save_tiles(np.asarray(image),stage/path.stem)
            summary.append(dict(source=str(path.resolve()),folder=path.stem,size=meta['source_wh'],count=len(meta['tiles'])))
        (stage/'index.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        stage.rename(destination)
    return summary


def export_layout_tiles(archive,layers,destination):
    """Publish both sets together, using the editor's current transforms and thresholds."""
    from .alignment_data import save_layout
    if destination.exists():
        raise FileExistsError(f'Choose a new output directory: {destination}')
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        snapshot = Path(temp)/'layout.json'
        save_layout(snapshot,archive,layers)
        stage = Path(temp)/'output'
        stage.mkdir()
        export(snapshot,stage/'rgb')
        export_edges(snapshot,stage/'canny')
        stage.rename(destination)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Image, reconstruction directory or alignment layout')
    parser.add_argument('destination',type=Path)
    parser.add_argument('--edges',action='store_true',help='Export the aligned native RGB/depth/normal Canny inputs')
    args = parser.parse_args()
    rows = (export_edges if args.edges else export)(args.source,args.destination)
    print(f"{sum(r['count'] for r in rows)} lossless tiles from {len(rows)} images",flush=True)
