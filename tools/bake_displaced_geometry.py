"""Turn the optical wrinkle field into editable/exportable vertex geometry."""
from pathlib import Path
import copy
import json
import cv2
import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'wrinkle-landscape/assets'


def sample(field, uv):
    """Bilinear scalar lookup, with no displacement outside the measured atlas."""
    coords = np.asarray(uv)
    values = np.concatenate([cv2.remap(field,
                       (chunk[:, 0] * (field.shape[1]-1)).astype(np.float32).reshape(-1, 1),
                       (chunk[:, 1] * (field.shape[0]-1)).astype(np.float32).reshape(-1, 1),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).ravel()
                       for chunk in np.array_split(coords, max(1, int(np.ceil(len(coords)/16000))))])
    values[(coords < 0).any(axis=1) | (coords > 1).any(axis=1)] = 0
    return values


def save_mesh(scene, name, vertices, faces, uv, material, delta, strength):
    base = np.asarray(vertices, dtype='<f4')
    delta = np.asarray(delta, dtype='<f4')
    base.tofile(OUT / f'{name}-base.bin')
    delta.tofile(OUT / f'{name}-delta.bin')
    mesh = trimesh.Trimesh(base + delta * strength, faces, process=False,
            visual=trimesh.visual.TextureVisuals(uv=uv, material=material))
    # Geometry normals, not the previous residual normal texture, carry detail.
    scene.add_geometry(mesh, geom_name=name, node_name=name)
    return {'name': name, 'vertices': len(base), 'triangles': len(faces),
            'base': f'{name}-base.bin', 'delta': f'{name}-delta.bin',
            'maximum_displacement_1x': float(np.linalg.norm(delta, axis=1).max()),
            'changed_vertices': int(np.count_nonzero(np.linalg.norm(delta, axis=1) > 0))}


def main():
    field = np.asarray(Image.open(OUT / 'wrinkle-strength.png'), dtype=np.float32) / 255
    old = json.loads((OUT / 'manifest.json').read_text())
    report = json.loads((ROOT / 'sites/touch-landscapes/public/inspector/report.json').read_text())
    span_x, span_y = old['base_span']
    cols, rows = 768, round(768 * span_y / span_x)
    u, image_v = np.meshgrid(np.linspace(0, 1, cols+1), np.linspace(0, 1, rows+1))
    base = np.c_[(u.ravel()-.5)*span_x, (.5-image_v.ravel())*span_y, np.zeros(u.size)]
    delta = np.zeros_like(base)
    delta[:, 2] = -sample(field, np.c_[u.ravel(), image_v.ravel()]) * old['relief_amplitude_display_units']
    a = (np.arange(rows)[:, None]*(cols+1) + np.arange(cols)[None, :]).ravel()
    b, c, d = a+1, a+cols+1, a+cols+2
    faces = np.vstack([np.c_[a, c, b], np.c_[b, c, d]])
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(OUT / 'wrinkle-color.png'),
                     roughnessFactor=.72, metallicFactor=0, doubleSided=True)
    scene = trimesh.Scene()
    terrain = [save_mesh(scene, 'displaced_terrain', base, faces, np.c_[u.ravel(), 1-image_v.ravel()], mat, delta, 1)]
    scene.export(OUT / 'wrinkles-displaced.glb')
    hand = trimesh.load(ROOT / 'hand-landscape/assets/hand-skin.glb')
    hand_bounds = hand.bounds
    hand_span = float((hand_bounds[1]-hand_bounds[0])[:2].max())
    amplitude = hand_span / span_x * old['relief_amplitude_display_units']
    w, h = report['size']
    corners = np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1]])
    corners = np.concatenate([(np.array(t['pose']) @ corners.T).T[:, :2] for t in report['tiles']])
    lo, hi = corners.min(0), corners.max(0)
    atlas_scale = (field.shape[1]-64)/(hi[0]-lo[0])
    hand_scene, hand_entries = trimesh.Scene(), []
    for index, mesh in enumerate(hand.geometry.values()):
        vertices, faces, attrs = mesh.vertices.copy(), mesh.faces.copy(), {'uv': mesh.visual.uv.copy()}
        for _ in range(2):
            vertices, faces, attrs = trimesh.remesh.subdivide(vertices, faces, vertex_attributes=attrs)
        dense = trimesh.Trimesh(vertices, faces, process=False)
        # Existing GLB is normalized machine-space metres: X=0..0.110, Y=0..0.225.
        # The inspector displays +Y leftward and +X upward, at 40 px/mm.
        machine_mm = vertices[:, :2]*1000
        report_pixels = np.c_[(225-machine_mm[:, 1])*40, (110-machine_mm[:, 0])*40]
        atlas_uv = ((report_pixels-lo)*atlas_scale+32) / np.array([field.shape[1]-1,field.shape[0]-1])
        top = np.clip((dense.vertex_normals[:, 2]-.15)/.85, 0, 1)
        delta = np.zeros_like(vertices)
        delta[:, 2] = -sample(field, atlas_uv)*amplitude*top
        material = copy.copy(mesh.visual.material)
        material.normalTexture = None
        hand_entries.append(save_mesh(hand_scene, f'displaced_hand_{index}', vertices, faces,
                            attrs['uv'], material, delta, 100))
    hand_scene.export(OUT / 'hand-wrinkles-100.glb')
    metadata = {
        'terrain': {'asset':'wrinkles-displaced.glb','initial_strength':1,'meshes':terrain},
        'hand': {'asset':'hand-wrinkles-100.glb','initial_strength':100,'meshes':hand_entries},
        'field':'wrinkle-strength.png', 'strength_units':'Multiplier of optical-relief displacement, separate from world scale',
        'hand_projection':'Machine XY projection; +Y left, +X up; top-facing vertices only. Approximate placement, not verified anatomical registration.',
        'height_warning':'Optical relief, not measured skin depth. Extreme exaggeration can produce self-intersections; meshes are not certified printable solids.',
        'normal_maps':'Disabled on displaced meshes. Normals are recomputed from actual vertex positions.',
    }
    (OUT / 'displacement.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    for name in ['terrain','hand']:
        print(name, sum(m['triangles'] for m in metadata[name]['meshes']), 'triangles',
              sum(m['changed_vertices'] for m in metadata[name]['meshes']), 'displaced vertices')


if __name__ == '__main__':
    main()
