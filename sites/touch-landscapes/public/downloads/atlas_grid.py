"""Snap exported atlas t-SNE coordinates with Kyle McDonald's ShuffleSnap.

Usage: .venv/Scripts/python.exe tools/atlas_grid.py atlas-metadata.json atlas-grid.json
Import the result with the online atlas's 'Import ShuffleSnap layout' control.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import shufflesnap


def grid_layout(data):
    raw = data.get('points', [])
    if isinstance(raw, dict):
        raw = [dict(id=k,x=v[0],y=v[1]) for k,v in raw.items()]
    if not raw:
        return dict(method='shufflesnap-0.4.0', points=[], grid=[])
    xy=np.asarray([[p['x'],p['y']] for p in raw],dtype=float)
    if not np.isfinite(xy).all() or len(raw)>100000:
        raise ValueError('Expected finite coordinates for at most 100000 images.')
    if len(set(p['id'] for p in raw))!=len(raw):
        raise ValueError('Image IDs must be unique.')
    result=shufflesnap.assign(xy,preset='quality',seed=42,time_budget=10,threads=1)
    return dict(method='shufflesnap-0.4.0',points=raw,
                grid=[dict(id=p['id'],x=int(v[0]),y=int(v[1])) for p,v in zip(raw,result.xy)],
                note='Grid assignment of t-SNE points, not image registration or new feature extraction.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();out=grid_layout(json.loads(args.input.read_text(encoding='utf8')))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2),encoding='utf8')
    print(f"Saved {len(out['grid'])} unique grid placements to {args.output}")
