import csv
import json

import numpy as np
import pytest

from tactile_atlas.wrinkles import analyze, compare


def test_flat_field_has_no_candidates():
    mask,values=analyze(np.ones((240,320)))
    assert not mask.any() and not values.size


def test_groove_is_localized_and_depth_scales():
    _,x=np.indices((240,320))
    trough=-np.exp(-((x-160.)/2)**2)
    mask,depth=analyze(trough)
    assert mask.sum()>150 and np.all(np.where(mask)[1]==160)
    assert not mask[:16].any() and not mask[-16:].any()
    _,smaller=analyze(trough*.5)
    assert np.percentile(smaller,80)==pytest.approx(.5*np.percentile(depth,80))


def test_invalid_geometry_rejected():
    with pytest.raises(ValueError):
        analyze(np.full((240,320),np.nan))


def test_compare_pairs_cells_only_with_matching_settings(tmp_path):
    sessions = []
    for name, depths, settings in [('pre', [3, 2, 4], ['a', 'a', 'a']),
                                   ('post', [1, 4], ['a', 'b'])]:
        folder = tmp_path/name/'wrinkles'
        folder.mkdir(parents=True)
        sessions.append(folder)
        (folder/'analysis.json').write_text(json.dumps({'model_source': 'saved depth'}))
        metadata = folder.parent/'captures'/'metadata'
        metadata.mkdir(parents=True)
        with (folder/'per-capture.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['capture', 'x_index', 'y_index', 'panorama_member', 'p80_relative'])
            for i, (depth, setting) in enumerate(zip(depths, settings)):
                writer.writerow([name+str(i), i, 0, 1, depth])
                (metadata/f'{name}{i}.json').write_text(json.dumps({'calibration': setting}))
    output = tmp_path/'paired.csv'
    compare(*sessions, output)
    with output.open() as f:
        paired, changed, missing = list(csv.DictReader(f))
    assert float(paired['post_minus_pre']) == -2
    assert changed['post_minus_pre'] == '' and 'settings' in changed['status']
    assert missing['post_minus_pre'] == '' and 'missing' in missing['status']

