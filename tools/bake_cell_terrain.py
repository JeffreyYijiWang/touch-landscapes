"""Bake optical (not metric depth) terrain inputs from inspector capture IDs.

Preserves RGB/blank alignment using each capture's saved cell ROI. Large source
images stay local; compact height samples and color are fetched per selected cell.
"""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def bake():
    report = json.loads((ROOT / 'sites/touch-landscapes/public/inspector/report.json').read_text())
    out = ROOT / 'wrinkle-landscape/assets/cells'
    out.mkdir(parents=True, exist_ok=True)
    captures = ROOT / 'captures/projects/front hand/artframe'
    cells = []
    for index, tile in enumerate(report['tiles']):
        folder = captures / tile['capture'].rsplit('_', 1)[-1]
        meta = json.loads((folder / 'capture.json').read_text())
        rgb = cv2.imread(str(folder / 'rgb.png'))
        blank = cv2.imread(str(folder / 'untouched.png'))
        if rgb is None or blank is None or rgb.shape != blank.shape:
            raise ValueError(f'Missing aligned RGB / blank for {tile["capture"]}')
        native = list(rgb.shape[1::-1])
        x, y, w, h = meta.get('cell_roi_xywh', [0, 0, *native])
        rgb, blank = rgb[y:y+h, x:x+w], blank[y:y+h, x:x+w]
        # Work above the mesh sample frequency. No depth PNG is treated as height.
        shape = (1024, round(1024 * h / w))
        color = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        reference = cv2.resize(blank, shape, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        residual = np.linalg.norm(color - reference, axis=2)
        response = np.maximum(cv2.GaussianBlur(residual, (0, 0), .7) - cv2.GaussianBlur(residual, (0, 0), 8), 0)
        ceiling = max(float(np.percentile(response, 99.5)), 1e-4)
        field = np.clip(response / ceiling, 0, 1)
        # Little-endian uint16, row zero is image top. Browser never decodes this as a color texture.
        np.round(field * 65535).astype('<u2').tofile(out / f'{index}-height.bin')
        texture = cv2.resize(rgb, (min(2048, w), round(min(2048, w) * h / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f'{index}-color.jpg'), texture, [cv2.IMWRITE_JPEG_QUALITY, 94])
        cells.append(dict(index=index, cell=tile['cell'], capture=tile['capture'], source_pixels=native,
                          roi=[x,y,w,h], field_pixels=list(shape), texture_pixels=list(texture.shape[1::-1]),
                          span=[300, 300*h/w], amplitude=1.8, blank_reference=meta.get('blank_reference_id'),
                          height=f'{index}-height.bin', color=f'{index}-color.jpg'))
        print(f'Cell {index}: {shape}, reference {meta.get("blank_reference_id")}', flush=True)
    manifest = dict(default_cell=11, cells=cells, tiles_per_axis=8, max_segments_per_tile=88,
                    surface_triangles=991232, units='Artistic optical response, not measured wrinkle depth',
                    method='Untouched RGB subtraction, Gaussian bandpass, per-cell 99.5th percentile normalization',
                    source='Original captures linked by the overlap inspector; ROI from capture.json')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest

if __name__ == '__main__':
    bake()
