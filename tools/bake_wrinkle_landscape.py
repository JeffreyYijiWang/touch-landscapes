"""Bake the inspector's actual collection into an explicitly optical relief.

No depth PNG values are interpreted as metric height. A collection-median
reference suppresses stationary illumination; it is not a measured blank.
The full-resolution field is baked into normals while a coarse grid carries
only its low frequencies. This preserves provenance and avoids subdivision.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import trimesh


ROOT = Path(__file__).resolve().parents[1]


def smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma)


def bake(report_path: Path, output: Path, texture_width: int = 4096, mesh_width: int = 192) -> dict:
    report = json.loads(report_path.read_text())
    tiles = report['tiles']
    if not tiles:
        raise ValueError('The collection is empty')
    width, height = report['size']
    folder = report_path.parent
    poses = [np.asarray(t['pose'], dtype=np.float64) for t in tiles]
    corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]])
    polygons = [(m @ corners.T).T[:, :2] for m in poses]
    points = np.concatenate(polygons)
    lo, hi = points.min(0), points.max(0)
    pad = 32
    scale = (texture_width - 2 * pad) / (hi[0] - lo[0])
    out_h = int(np.ceil((hi[1] - lo[1]) * scale)) + 2 * pad
    size = (texture_width, out_h)
    transform = np.array([[scale, 0, pad - lo[0] * scale], [0, scale, pad - lo[1] * scale], [0, 0, 1]])
    rgb = [np.asarray(Image.open(folder / f'{i}-rgb.png').convert('RGB'), dtype=np.float32) / 255 for i in range(len(tiles))]
    normals = [np.asarray(Image.open(folder / f'{i}-normal.png').convert('RGB'), dtype=np.float32) / 255 for i in range(len(tiles))]
    reference = np.median(np.stack(rgb), axis=0)
    normal_reference = np.median(np.stack(normals), axis=0)
    fields = []
    for color, normal in zip(rgb, normals):
        residual = np.linalg.norm(color - reference, axis=2)
        optical = np.maximum(smooth(residual, 1) - smooth(residual, 9), 0)
        slope_change = np.linalg.norm(normal[..., :2] - normal_reference[..., :2], axis=2)
        optical += .35 * np.maximum(smooth(slope_change, 1) - smooth(slope_change, 9), 0)
        fields.append(optical)
    ceiling = max(float(np.percentile(np.stack(fields), 99.5)), 1e-4)
    weights = np.zeros((out_h, texture_width), np.float32)
    colors = np.zeros((out_h, texture_width, 3), np.float32)
    relief = np.zeros_like(weights)
    yy, xx = np.mgrid[:height, :width]
    edge = np.minimum.reduce([xx + 1, yy + 1, width - xx, height - yy]).astype(np.float32)
    feather = np.clip(edge / 24, 0, 1)
    cells = []
    for i, (tile, pose, color, field) in enumerate(zip(tiles, poses, rgb, fields)):
        matrix = (transform @ pose)[:2]
        warp = lambda a: cv2.warpAffine(a, matrix, size, flags=cv2.INTER_LINEAR)
        weight = warp(feather)
        weights += weight
        colors += warp(color * feather[..., None])
        relief += warp(np.clip(field / ceiling, 0, 1) * feather)
        poly = (transform @ np.c_[polygons[i], np.ones(4)].T).T[:, :2]
        cells.append({'index': i, 'cell': tile['cell'], 'capture': tile['capture'],
                      'flagged_blank': bool(tile.get('blank')), 'polygon_uv': (poly / [texture_width - 1, out_h - 1]).tolist()})
    occupied = weights > .001
    colors /= np.maximum(weights[..., None], 1e-8)
    colors[~occupied] = [.105, .085, .085]
    relief /= np.maximum(weights, 1e-8)
    # Edges ease into a flat unobserved substrate, never across missing samples.
    edge_distance = cv2.distanceTransform(occupied.astype(np.uint8), cv2.DIST_L2, 5)
    relief *= np.clip(edge_distance / 12, 0, 1)
    relief = smooth(relief, .6)
    # Optical response becomes a shallow groove in arbitrary display units.
    span_x = 300.0
    span_y = span_x * (out_h - 1) / (texture_width - 1)
    amplitude = 1.8
    high = -relief * amplitude
    cols = mesh_width
    rows = max(24, round(cols * span_y / span_x))
    low = cv2.resize(smooth(high, 2), (cols + 1, rows + 1), interpolation=cv2.INTER_AREA)
    coarse_up = cv2.resize(low, size, interpolation=cv2.INTER_LINEAR)
    detail = high - coarse_up
    dy, dx = np.gradient(detail, span_y / (out_h - 1), span_x / (texture_width - 1))
    normal = np.stack([-dx, dy, np.ones_like(dx)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    baked_normal = np.uint8(np.clip(normal * .5 + .5, 0, 1) * 255)
    # A separate warm relief palette is optional; the default retains capture RGB.
    shade = np.clip(.9 - relief * .65, .15, 1)
    warm = np.array([.82, .48, .34])[None, None, :] * shade[..., None]
    warm[~occupied] = [.105, .085, .085]
    output.mkdir(parents=True, exist_ok=True)
    color_image = Image.fromarray(np.uint8(np.clip(colors, 0, 1) * 255))
    normal_image = Image.fromarray(baked_normal)
    color_image.save(output / 'wrinkle-color.png')
    normal_image.save(output / 'wrinkle-normal.png')
    Image.fromarray(np.uint8(np.clip(warm, 0, 1) * 255)).save(output / 'wrinkle-relief.png')
    Image.fromarray(np.uint8(np.clip(relief, 0, 1) * 255)).save(output / 'wrinkle-strength.png')
    Image.fromarray(occupied.astype(np.uint8) * 255).save(output / 'coverage.png')
    x, y = np.meshgrid(np.linspace(-span_x / 2, span_x / 2, cols + 1), np.linspace(span_y / 2, -span_y / 2, rows + 1))
    vertices = np.c_[x.ravel(), y.ravel(), low.ravel()]
    u, v = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(1, 0, rows + 1))
    a = (np.arange(rows)[:, None] * (cols + 1) + np.arange(cols)[None, :]).ravel()
    b, c, d = a + 1, a + cols + 1, a + cols + 2
    faces = np.vstack([np.c_[a, c, b], np.c_[b, c, d]])
    material = trimesh.visual.material.PBRMaterial(name='Baked optical wrinkles',
                baseColorTexture=color_image, normalTexture=normal_image,
                metallicFactor=0, roughnessFactor=.72, doubleSided=True)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False,
                visual=trimesh.visual.TextureVisuals(uv=np.c_[u.ravel(), v.ravel()], material=material))
    mesh.export(output / 'wrinkles-low.glb')
    metadata = {'title': 'Current cell overlap collection', 'cells': cells,
                'cell_count': len(tiles), 'texture_pixels': list(size),
                'vertices': len(vertices), 'triangles': len(faces),
                'dense_equivalent_triangles': 2 * (texture_width - 1) * (out_h - 1),
                'mesh_segments': [cols, rows], 'base_span': [span_x, span_y],
                'default_world_scale': 100, 'relief_amplitude_display_units': amplitude,
                'placement': 'Existing supported poses; unmatched cells retain recorded machine XY',
                'supported_link_count': sum(p.get('status') == 'supported' for p in report['pairs']),
                'blank_flag_count': sum(bool(t.get('blank')) for t in tiles),
                'reference': 'Collection median RGB and normal images, not a measured untouched reference',
                'height_units': 'Arbitrary optical-relief units, not millimetres of skin depth',
                'source_report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
                'normal_bake': 'High-frequency optical relief minus the coarse geometry; tangent-space OpenGL normal',
                'missing_regions': 'Flat dark substrate; no measurements or textures synthesized',
                'source_files': ['report.json', '*-rgb.png', '*-normal.png']}
    (output / 'manifest.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k: metadata[k] for k in ['cell_count', 'texture_pixels', 'vertices', 'triangles', 'dense_equivalent_triangles', 'blank_flag_count']}))
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / 'sites/touch-landscapes/public/inspector/report.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'wrinkle-landscape/assets')
    args = parser.parse_args()
    bake(args.report, args.output)
