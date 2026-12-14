"""Export existing scan height/normal pairs at 3000x2000 and audit source profiles.

Run: .venv/Scripts/python.exe -m tools.export_surface_maps
No camera, robot, original capture, or original mesh is changed.
"""
import argparse
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from tactile_atlas.map_export import export_maps
from tactile_atlas.native_gel import cell_view

ROOT = Path(__file__).resolve().parents[1]


def main(profiles_only=False):
    out = ROOT/'outputs/surface-maps-3000x2000'
    imported = ROOT/'hand-landscape/assets/imported'
    records = json.loads((imported/'manifest.json').read_text(encoding='utf8'))['meshes']
    results = []
    fig, axes = plt.subplots(len(records), 2, figsize=(13, 3*len(records)), constrained_layout=True)
    for row, record in enumerate(records):
        w,h = record['width'],record['height']
        field = np.fromfile(imported/record['z'],dtype='<f8').reshape(h,w)
        vertices = np.array([[float(v) for v in line.split()[1:4]]
                             for line in (imported/record['original']).read_text().splitlines() if line.startswith('v ')])
        error = float(np.max(abs(vertices[:,2].reshape(h,w)-field)))
        if error != 0: raise ValueError('Packaged field differs from original OBJ')
        dest = out/record['id']
        meta = None if profiles_only else export_maps(field,dest,span=(w-1,h-1),units=record['units'],source=record['original'])
        # An exploratory broad component, never silently subtracted from measured exports.
        broad = cv2.GaussianBlur(field,(0,0),12)
        residual = field-broad
        mid = h//2
        ax = axes[row,0]
        ax.plot(field[mid],label='Source OBJ / packaged height (identical)',linewidth=1.2)
        ax.plot(broad[mid],label='Broad trend (Gaussian sigma=12 source px)',linewidth=1)
        ax.set(title=record['id']+' — center-row profile',ylabel='Original solver units',xlabel='Original X sample')
        ax.legend(fontsize=7)
        ax = axes[row,1]
        for scale in (1,3,6): ax.plot(residual[mid]*scale,label=f'{scale}× residual relief',linewidth=1)
        ax.set(title='Wrinkle-isolation preview only; exports retain original shape',xlabel='Original X sample',ylabel='Relative solver units')
        ax.legend(fontsize=7)
        results.append(dict(id=record['id'],folder=record['id'],source_obj_max_error=error,
                            source_z_range=[float(field.min()),float(field.max())],maps=meta))
        print('Exported '+record['id'],flush=True)
    fig.savefig(out/'profile-comparison.png',dpi=160)
    plt.close(fig)
    if profiles_only:
        return
    report = json.loads((ROOT/'sites/touch-landscapes/public/inspector/report.json').read_text())
    for index,tile in enumerate(report['tiles']):
        capture = ROOT/'captures/projects/front hand/artframe'/tile['capture'].rsplit('_',1)[-1]
        metadata = json.loads((capture/'capture.json').read_text())
        with np.load(capture/'geometry.npz') as data:
            field = cell_view(data['depth'],metadata).copy()
        name = f'cell-{index:02d}'
        meta = export_maps(field,out/name,span=(320,240),units=metadata['depth_units'],
                           source=str((capture/'geometry.npz').relative_to(ROOT)))
        results.append(dict(id=name,folder=name,maps=meta,blank_reference=metadata.get('blank_reference_id')))
        print('Exported '+name,flush=True)
    (out/'index.json').write_text(json.dumps(dict(
        exports=results,profile='profile-comparison.png',
        findings=[
            'Four imported fields match original OBJ Z exactly. Viewer subdivision preserves triangle planes.',
            'Original imported depth PNGs were unavailable for an independent upstream heightmap/OBJ comparison.',
            'Native captures use nnmini RGB-to-normal slopes, paired untouched slope subtraction, and regularized integration.',
            'Native depth.png is a false-color 8-bit visualization; geometry.npz contains floating-point depth.',
            'Landscape optical bandpass is artistic relief and is separate from these solver-height exports.',
            'No flat-object control is identified; finger curvature versus calibration bias remains unresolved.',
            'Resampling does not add measured detail. Broad-trend removal and 1x/3x/6x are profile previews only.'
        ]),indent=2),encoding='utf8')
    print(f'Wrote {len(results)} pairs to {out}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles-only',action='store_true')
    main(parser.parse_args().profiles_only)
