"""Build a synthetic test cell, native mesh, maps and incremental scene without hardware."""
import json
from pathlib import Path
import argparse
import cv2
import numpy as np
from tactile_atlas.mesh_export import export_capture
from tactile_atlas.incremental import update


def generate(root):
    cell = root/'cells'/'0001'
    cell.mkdir(parents=True, exist_ok=False)
    y,x = np.mgrid[-1:1:180j, -1:1:240j].astype(np.float32)
    track = y + .12*np.sin(4*x)
    z = (1.4*np.cos(4*x)*np.cos(2*y) - 3.2*np.exp(-80*track**2)
         + .28*np.sin(43*track + 2*x) + .12*np.cos(68*x+13*y)).astype(np.float32)
    dy,dx = np.gradient(z)
    normal = np.stack((-dx,-dy,np.ones_like(z)),axis=2)
    normal /= np.linalg.norm(normal,axis=2,keepdims=True)
    color = np.clip(np.stack((182+z*11,117+z*9,86+z*8),axis=2),0,255).astype(np.uint8)
    if not cv2.imwrite(str(cell/'rgb.png'),color[:,:,::-1]):
        raise OSError('Could not write synthetic RGB')
    heat = cv2.normalize(z, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    previews = {
        "depth.png": cv2.applyColorMap(heat, cv2.COLORMAP_TURBO),
        "normals.png": ((normal[:, :, ::-1] + 1) * 127.5).astype(np.uint8),
    }
    for name, image in previews.items():
        if not cv2.imwrite(str(cell / name), image):
            raise OSError(f"Could not write {name}")
    np.savez_compressed(cell/'geometry.npz',depth=z,normals=normal)
    metadata = dict(cell=[0,0],position=[5,7,60],acquisition_mode='synthetic',
                    position_measured=False,depth_units='synthetic solver units')
    (cell/'capture.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    mesh = export_capture(cell,root/'native')
    summary = update(root/'cells',root/'scene')
    print(f"Native mesh: {mesh['vertices']} vertices, {mesh['triangles']} triangles")
    print('Viewer file:',root/'scene'/summary['upload_mesh'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    generate(args.output)
