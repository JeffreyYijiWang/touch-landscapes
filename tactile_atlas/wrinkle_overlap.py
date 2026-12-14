"""Wrinkle feature ensemble and auditable maximum-evidence overlap forest.

Image-derived candidates only: connectivity never creates or verifies a match.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import threading

import cv2
import numpy as np

from .overlap_study import (SIZE, CORNERS, normalize, match, overlap, transform,
                            coverage_summary, feature_tracks, skeleton_agreement)


def wrinkle_fields(bgr, background, settings):
    from .texture_features import enhance
    enhanced = enhance(bgr, settings, background if settings.background == 'median' else None)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    light = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    residual = light - background
    residual -= cv2.GaussianBlur(residual, (0, 0), 12)
    residual = cv2.createCLAHE(max(1., settings.clahe), (8, 8)).apply(normalize(residual))
    # Dark narrow valleys at several widths, independent of metric depth.
    blackhat = np.zeros_like(gray)
    for width in (5, 11, 21):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
        blackhat = np.maximum(blackhat, cv2.morphologyEx(residual, cv2.MORPH_BLACKHAT, k))
    ridge = np.zeros(gray.shape, np.float32)
    for sigma in (1., 2., 4.):
        z = cv2.GaussianBlur(residual.astype(np.float32), (0, 0), sigma)
        xx = cv2.Sobel(z, cv2.CV_32F, 2, 0) * sigma**2
        yy = cv2.Sobel(z, cv2.CV_32F, 0, 2) * sigma**2
        xy = cv2.Sobel(z, cv2.CV_32F, 1, 1) * sigma**2
        root = np.hypot(xx-yy, 2*xy)
        small, large = (xx+yy-root)/2, (xx+yy+root)/2
        ridge = np.maximum(ridge, np.maximum(large, 0) * np.exp(-(small/(np.abs(large)+1e-6))**2/.5))
    gabor = np.zeros(gray.shape, np.float32)
    for sigma in (1.5, 3.):
        for theta in np.linspace(0, np.pi, 8, endpoint=False):
            kernel = cv2.getGaborKernel((25, 25), sigma, theta, 4*sigma, .5, 0)
            kernel -= kernel.mean()
            kernel /= max(np.abs(kernel).sum(), 1e-6)
            gabor = np.maximum(gabor, np.abs(cv2.filter2D(residual, cv2.CV_32F, kernel)))
    edges = cv2.Canny(cv2.GaussianBlur(residual, (3, 3), 0), settings.canny_low, settings.canny_high)
    # Smooth distance-to-edge field preserves curves and their junction context.
    distance = cv2.distanceTransform(255-edges, cv2.DIST_L2, 5)
    fields = dict(enhanced=gray, residual=residual, blackhat=normalize(blackhat),
                  ridge=normalize(ridge), oriented=normalize(gabor),
                  edge_distance=np.uint8(255*np.exp(-distance/3)))
    return enhanced, fields, edges


def rootsift(descriptors):
    if descriptors is None:
        return None
    return np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def graph_forest(count, pairs):
    """Kruskal maximum-evidence forest; isolated cells remain explicit components."""
    parent = list(range(count))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    eligible = [i for i, e in enumerate(pairs) if e.get('matrix')
                and not e.get('sensor_fixed_warning', False)
                and e.get('overlap', {}).get('a_percent', 0) > 0]
    chosen = []
    for i in sorted(eligible, key=lambda i: pairs[i].get('quality', 0), reverse=True):
        e = pairs[i]
        a, b = root(e['a']), root(e['b'])
        if a != b:
            parent[b] = a
            chosen.append(i)
    groups = {}
    for i in range(count):
        groups.setdefault(root(i), []).append(i)
    components = sorted(groups.values(), key=lambda c: (-len(c), c[0]))
    return dict(components=components, component_count=len(components),
                forest_edges=chosen, candidate_edges=len(eligible),
                target_components=3, target_met=0 < len(components) <= 3,
                connected=count > 0 and len(components) == 1,
                isolated_cells=[c[0] for c in components if len(c) == 1])


def save_graph(report, images, out):
    """Static thumbnail graph for inspection without a browser."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    n = len(images)
    fig, ax = plt.subplots(figsize=(16, 10), facecolor='#181818')
    ax.set_facecolor('#181818')
    cols = 7
    points = {i: (i % cols, -(i // cols)) for i in range(n)}
    forest = set(report['connectivity']['forest_edges'])
    colors = plt.get_cmap('tab20')
    for index in forest:
        e = report['pairs'][index]
        x, y = zip(points[e['a']], points[e['b']])
        ax.plot(x, y, color='#ffcd72', lw=1.3, alpha=.85, zorder=0)
    for c, group in enumerate(report['connectivity']['components']):
        for i in group:
            thumb = cv2.resize(images[i], (100, 71))[:, :, ::-1]
            ab = AnnotationBbox(OffsetImage(thumb, zoom=.65), points[i],
                                bboxprops=dict(edgecolor=colors(c % 20), linewidth=2), frameon=True)
            ax.add_artist(ab)
            ax.text(points[i][0], points[i][1]-.4, f"{i}: {report['tiles'][i]['cell']} C{c+1}",
                    color='white', ha='center', fontsize=8)
    ax.set_xlim(-.7, cols-.3); ax.set_ylim(-(n-1)//cols-.7, .8); ax.axis('off')
    g = report['connectivity']
    ax.set_title(f"Wrinkle candidates: {g['component_count']} components · {g['candidate_edges']} links\n"
                 "Lines = maximum-evidence forest; colored borders = components; layout is an index grid, not alignment",
                 color='white', fontsize=14)
    fig.savefig(out/'wrinkle-graph.png', dpi=140, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)


def run(source, out, settings, progress=print, cancel=None):
    from .texture_features import assemble
    from .overlap_viewer import write_viewer
    settings.validate()
    cancel = cancel or threading.Event()
    out.mkdir(parents=True, exist_ok=False)
    original = json.loads((source/'report.json').read_text())
    images = [cv2.imread(str(source/f'{i}-rgb.png')) for i in range(len(original['tiles']))]
    if not images or any(im is None or im.shape[:2] != (SIZE[1], SIZE[0]) for im in images):
        raise ValueError('Select a complete overlap study with RGB cell images')
    background = np.median([cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0] for im in images], axis=0)
    features, edges, residuals = [], [], []
    detector = cv2.SIFT_create(nfeatures=settings.max_features, contrastThreshold=settings.sift_contrast, edgeThreshold=20)
    border = np.zeros((SIZE[1], SIZE[0]), np.uint8); border[12:-12, 12:-12] = 255
    for i, image in enumerate(images):
        if cancel.is_set(): raise InterruptedError('Wrinkle search canceled')
        enhanced, fields, edge = wrinkle_fields(image, background, settings)
        edges.append(edge > 0)
        residuals.append(fields["residual"])
        desc = {}
        for name, field in fields.items():
            keys, values = detector.detectAndCompute(field, border)
            desc[name] = (np.float32([k.pt for k in keys]).reshape(-1, 2), rootsift(values))
        features.append(desc)
        try: os.link(source/f'{i}-rgb.png', out/f'{i}-rgb.png')
        except OSError:
            if not cv2.imwrite(str(out/f'{i}-rgb.png'), image): raise OSError('Cannot save RGB')
        for name, field in dict(fields, enhanced=enhanced, canny=edge).items():
            if not cv2.imwrite(str(out/f'{i}-{name}.jpg'), field): raise OSError('Cannot save wrinkle preview')
        progress(f'Prepared wrinkle fields for cell {i+1}/{len(images)}')
    targets = [(a, b) for a in range(len(images)) for b in range(a+1, len(images))
               if not settings.radius or np.max(np.abs(np.array(original['tiles'][a]['cell'])-
                   original['tiles'][b]['cell'])) <= settings.radius]
    def compare(pair):
        if cancel.is_set(): return None
        cv2.setRNGSeed(pair[0]*1000+pair[1])
        a, b = pair
        expected = np.linalg.inv(original['tiles'][a]['nominal']) @ original['tiles'][b]['nominal']
        entry = dict(a=a, b=b, status='no match', nominal_overlap=overlap(expected), candidates=[])
        for channel in features[a]:
            result = match(features[a][channel], features[b][channel], ratio_threshold=settings.ratio,
                           reprojection_px=settings.reprojection_px, min_inliers=settings.min_inliers,
                           min_inlier_fraction=settings.min_inlier_fraction,
                           min_displacement_px=8 if settings.exclude_stationary else 0)
            if result is None: continue
            m = np.array(result['matrix'])
            area = overlap(m)
            if area['a_percent'] < 3: continue
            points = np.float32(result['points_a'])
            # Multiple SIFT orientations at one location do not count as independent landmarks.
            unique = np.unique(np.rint(points/3).astype(int), axis=0)
            if len(unique) < max(4, settings.min_inliers-2): continue
            if cv2.contourArea(cv2.convexHull(points)) < 450: continue
            result.update(channel=channel, overlap=area, unique_landmarks=len(unique),
                          sensor_fixed_warning=bool(np.median(np.linalg.norm(points-np.array(result['points_b']), axis=1)) < 8))
            entry['candidates'].append(result)
        from .wrinkle_flow import flow_match
        flow = flow_match(residuals[a], residuals[b], settings)
        if flow: entry['candidates'].append(flow)
        candidates = entry['candidates']
        if not candidates: return entry
        for r in candidates:
            r['support'] = [v['channel'] for v in candidates if np.max(np.linalg.norm(
                transform(CORNERS, np.array(r['matrix']))-transform(CORNERS, np.array(v['matrix'])), axis=1)) < 8]
            r['quality'] = (10*len(r['support']) + min(40, r['unique_landmarks'])
                            - 2*r['median_error_px'] - 50*r['sensor_fixed_warning'])
        best = max(candidates, key=lambda r: r['quality'])
        m = np.array(best['matrix'])
        entry.update(best=best, matrix=best['matrix'], status='candidate', quality=best['quality'],
                     overlap=best['overlap'], sensor_fixed_warning=best['sensor_fixed_warning'],
                     skeleton=skeleton_agreement(edges[a], edges[b], m),
                     rotation_deg=float(np.rad2deg(np.arctan2(m[1, 0], m[0, 0]))),
                     prior_error_mm=float(np.mean(np.linalg.norm(transform(CORNERS, m)-transform(CORNERS, expected), axis=1))/40))
        return entry
    pairs = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, edge in enumerate(pool.map(compare, targets)):
            if cancel.is_set(): raise InterruptedError('Wrinkle search canceled')
            pairs.append(edge)
            if i % 25 == 0: progress(f'Compared {i+1}/{len(targets)} pairs across wrinkle fields and point tracking')
    modalities = dict(rgb='Original RGB', enhanced='Enhanced RGB', residual='Median-subtracted RGB',
                      blackhat='Multiscale dark valleys', ridge='Optical Hessian valleys',
                      oriented='Oriented Gabor response', edge_distance='Curve distance field', canny='Residual Canny')
    report = dict(source=str(source.resolve()), size=list(SIZE), pixels_per_mm=40,
                  method='wrinkle-ensemble', settings=asdict(settings), tiles=original['tiles'], pairs=pairs,
                  available_modalities=modalities, modality_extensions={k:'jpg' for k in modalities if k!='rgb'},
                  coverage=coverage_summary(len(images), pairs), coverage_target=.9,
                  connectivity=graph_forest(len(images), pairs),
                  limitations='All links are candidates. Methods share an exposure and are not independent verification. No metric depth is used. Median subtraction may remove repeated skin features. Connectivity does not prove correctness.')
    return finalize(report, images, out, progress)


def finalize(report, images, out, progress=print):
    from .texture_features import assemble
    from .overlap_viewer import write_viewer
    report['coverage'] = coverage_summary(len(images), report['pairs'])
    report['connectivity'] = graph_forest(len(images), report['pairs'])
    report['tracks'] = feature_tracks(report['tiles'], report['pairs'])
    # Assemble exactly the chosen forest; audit all remaining edges against its poses.
    forest_ids = set(report['connectivity']['forest_edges'])
    all_pairs = report['pairs']
    report['pairs'] = [e for i, e in enumerate(all_pairs) if i in forest_ids]
    assemble(report, images, out)
    report['pairs'] = all_pairs
    for i, e in enumerate(all_pairs):
        e['forest_edge'] = i in forest_ids
        if not e.get('matrix'): continue
        predicted = np.array(report['tiles'][e['a']]['pose']) @ e['matrix']
        actual = np.array(report['tiles'][e['b']]['pose'])
        e['global_residual_px'] = float(np.mean(np.linalg.norm(transform(CORNERS, predicted)-transform(CORNERS, actual), axis=1)))
        e['cycle_warning'] = not e['forest_edge'] and e['global_residual_px'] > 12
    save_graph(report, images, out)
    (out/'report.json').write_text(json.dumps(report, separators=(',', ':')), encoding='utf8')
    write_viewer(out, report)
    g = report['connectivity']
    progress(f"Finished: {g['component_count']} components; {g['candidate_edges']} nonstationary candidate links; target <=3 {'met' if g['target_met'] else 'not met'}")
    return report


def refine_flow(source, out, progress=print):
    """Resume a saved ensemble with tracking, preserving the original result."""
    import shutil
    from .texture_features import FeatureSettings
    from .wrinkle_flow import flow_match
    report = json.loads((source/'report.json').read_text())
    settings = FeatureSettings(**report['settings'])
    out.mkdir(parents=True, exist_ok=False)
    for path in source.iterdir():
        if path.suffix in ('.png', '.jpg') and path.stem.split('-')[0].isdigit():
            try: os.link(path, out/path.name)
            except OSError: shutil.copyfile(path, out/path.name)
    images = [cv2.imread(str(source/f'{i}-rgb.png')) for i in range(len(report['tiles']))]
    bg = np.median([cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0] for im in images], axis=0)
    fields = [wrinkle_fields(im, bg, settings)[1]['residual'] for im in images]
    def compare(edge):
        cv2.setRNGSeed(edge['a']*1000+edge['b'])
        result = flow_match(fields[edge['a']], fields[edge['b']], settings)
        if result:
            edge['candidates'].append(result)
            if result['quality'] > edge.get('quality', -1e9):
                m = np.array(result['matrix'])
                expected = np.linalg.inv(report['tiles'][edge['a']]['nominal']) @ report['tiles'][edge['b']]['nominal']
                edge.update(best=result, matrix=result['matrix'], status='candidate', quality=result['quality'],
                    overlap=result['overlap'], sensor_fixed_warning=result['sensor_fixed_warning'],
                    rotation_deg=float(np.rad2deg(np.arctan2(m[1, 0], m[0, 0]))),
                    prior_error_mm=float(np.mean(np.linalg.norm(transform(CORNERS,m)-transform(CORNERS,expected),axis=1))/40))
                edge.pop('skeleton', None)
        return edge
    pairs = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, edge in enumerate(pool.map(compare, report['pairs'])):
            pairs.append(edge)
            if i % 50 == 0: progress(f"Tracked {i+1}/{len(report['pairs'])} pairs; {sum('matrix' in e for e in pairs)} candidates so far")
    report['pairs'] = pairs
    report['flow_refined_from'] = str(source.resolve())
    return finalize(report, images, out, progress)


def merge_studies(sources, out, progress=print):
    """Keep complementary hypotheses from settings sweeps; never count a rerun as verification."""
    import copy
    import shutil
    reports = [json.loads((folder/'report.json').read_text()) for folder in sources]
    if not reports: raise ValueError('No wrinkle studies to merge')
    identity = [(t['capture'], t['cell']) for t in reports[0]['tiles']]
    for report in reports:
        if [(t['capture'], t['cell']) for t in report['tiles']] != identity:
            raise ValueError('Studies must refer to the same captured cells in the same order')
    result = copy.deepcopy(reports[0])
    pairs = {}
    for folder, report in zip(sources, reports):
        for edge in report['pairs']:
            key = (edge['a'], edge['b'])
            previous = pairs.get(key)
            if previous is None or edge.get('quality', -1e9) > previous.get('quality', -1e9):
                pairs[key] = copy.deepcopy(edge)
                pairs[key]['search_run'] = str(folder.resolve())
                pairs[key]['search_settings'] = report['settings']
    result['pairs'] = list(pairs.values())
    result['merged_from'] = [str(p.resolve()) for p in sources]
    out.mkdir(parents=True, exist_ok=False)
    for path in sources[0].iterdir():
        if path.suffix in ('.png', '.jpg') and path.stem.split('-')[0].isdigit():
            try: os.link(path, out/path.name)
            except OSError: shutil.copyfile(path, out/path.name)
    images = [cv2.imread(str(out/f'{i}-rgb.png')) for i in range(len(result['tiles']))]
    return finalize(result, images, out, progress)


if __name__ == '__main__':
    import argparse
    from .texture_features import FeatureSettings
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--settings', type=Path)
    p.add_argument('--flow-refine', action='store_true')
    args = p.parse_args()
    settings = FeatureSettings(**json.loads(args.settings.read_text())) if args.settings else FeatureSettings(
        method='wrinkle_ensemble', ratio=.88, min_inlier_fraction=.25, max_features=1600, exclude_stationary=True)
    cv2.setNumThreads(1)
    if args.flow_refine:
        refine_flow(args.source, args.output, progress=lambda s: print(s, flush=True))
    else:
        run(args.source, args.output, settings, progress=lambda s: print(s, flush=True))
