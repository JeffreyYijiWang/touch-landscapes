import cv2
import numpy as np

from tactile_atlas.overlap_study import match, transform
from tactile_atlas.texture_features import FeatureSettings
from tactile_atlas.wrinkle_overlap import graph_forest, rootsift, wrinkle_fields


def edge(a, b, quality=10, stationary=False, area=20):
    return dict(a=a, b=b, quality=quality, matrix=np.eye(3).tolist(),
                overlap={'a_percent': area}, sensor_fixed_warning=stationary)


def test_forest_prefers_evidence_and_retains_isolated_cells():
    pairs = [edge(0, 1, 50), edge(1, 2, 40), edge(0, 2, 1),
             edge(2, 3, 100, stationary=True), edge(3, 4, 100, area=0)]
    g = graph_forest(5, pairs)
    assert g['forest_edges'] == [0, 1]
    assert g['components'] == [[0, 1, 2], [3], [4]]
    assert g['target_met'] and not g['connected']
    assert g['isolated_cells'] == [3, 4]
    assert not graph_forest(5, [])['target_met']
    assert not graph_forest(0, [])['connected']


def test_stationary_filter_can_recover_secondary_moving_features():
    rng = np.random.default_rng(21)
    b = rng.uniform([30, 30], [400, 300], (80, 2)).astype(np.float32)
    a = b.copy(); a[50:] += [50, 30]
    desc = rng.random((80, 128)).astype(np.float32)
    r = match((a, desc), (b, desc), min_displacement_px=8)
    assert r is not None and r['inliers'] == 30
    np.testing.assert_allclose(np.array(r['matrix'])[:2, 2], [50, 30], atol=1e-4)
    assert match((b, desc), (b, desc), min_displacement_px=8) is None


def test_rootsift_handles_zero_and_normalizes():
    d = rootsift(np.array([[1, 3, 0], [0, 0, 0]], np.float32))
    np.testing.assert_allclose(d[0]**2, [.25, .75, 0], atol=1e-7)
    assert np.isfinite(d).all() and rootsift(None) is None


def test_flow_recovers_translation_and_rejects_stationary_or_unrelated():
    from tactile_atlas.wrinkle_flow import flow_match
    rng = np.random.default_rng(47)
    a = cv2.GaussianBlur(rng.integers(0, 255, (400, 560), dtype=np.uint8), (5, 5), 0)
    b = cv2.warpAffine(a, np.float32([[1, 0, 24], [0, 1, 15]]), (560, 400))
    settings = FeatureSettings(method='wrinkle_ensemble', exclude_stationary=True)
    r = flow_match(a, b, settings)
    assert r is not None
    np.testing.assert_allclose(np.array(r['matrix'])[:2, 2], [-24, -15], atol=.5)
    assert flow_match(a, a, settings) is None
    other = cv2.GaussianBlur(rng.integers(0, 255, a.shape, dtype=np.uint8), (5, 5), 0)
    assert flow_match(a, other, settings) is None


def test_optical_wrinkle_features_recover_known_translation():
    rng = np.random.default_rng(3)
    gray = np.full((400, 560), 160, np.uint8)
    for _ in range(60):
        points = rng.integers([60, 50], [470, 320], (4, 2))
        cv2.polylines(gray, [points], False, int(rng.integers(30, 100)), 2, cv2.LINE_AA)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    shifted = cv2.warpAffine(bgr, np.float32([[1, 0, 23], [0, 1, 17]]), (560, 400), borderValue=(160,)*3)
    s = FeatureSettings(method='wrinkle_ensemble')
    s.validate()
    bg = np.full(gray.shape, 160, np.float32)
    _, a, _ = wrinkle_fields(bgr, bg, s)
    _, b, _ = wrinkle_fields(shifted, bg, s)
    assert set(a) == {'enhanced', 'residual', 'blackhat', 'ridge', 'oriented', 'edge_distance'}
    sift = cv2.SIFT_create(nfeatures=600)
    def features(field):
        k, d = sift.detectAndCompute(field, None)
        return np.float32([v.pt for v in k]), rootsift(d)
    result = match(features(a['blackhat']), features(b['blackhat']), min_displacement_px=8)
    assert result is not None
    np.testing.assert_allclose(np.array(result['matrix'])[:2, 2], [-23, -17], atol=1)


def test_ensemble_end_to_end_without_depth(tmp_path):
    import json
    from tactile_atlas.texture_features import run
    source = tmp_path/'source'; source.mkdir()
    rng = np.random.default_rng(5)
    image = cv2.GaussianBlur(rng.integers(30, 220, (400, 560, 3), dtype=np.uint8), (3, 3), 0)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 28], [0, 1, 19]]), (560, 400))
    for i, im in enumerate((image, moved)):
        assert cv2.imwrite(str(source/f'{i}-rgb.png'), im)
    tiles = [dict(cell=[i, 0], capture=str(i), nominal=[[1, 0, i*560], [0, 1, 0], [0, 0, 1]]) for i in range(2)]
    (source/'report.json').write_text(json.dumps(dict(tiles=tiles)))
    out = tmp_path/'result'
    report = run(source, out, FeatureSettings(method='wrinkle_ensemble', max_features=300,
                 exclude_stationary=True), progress=lambda s: None)
    assert report['connectivity']['connected']
    assert report['coverage']['supported_percent'] == 0
    assert report['pairs'][0]['status'] == 'candidate'
    np.testing.assert_allclose(np.array(report['pairs'][0]['matrix'])[:2, 2], [-28, -19], atol=1)
    assert (out/'wrinkle-graph.png').exists() and (out/'index.html').exists()
