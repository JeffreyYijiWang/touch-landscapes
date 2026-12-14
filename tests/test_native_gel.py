from pathlib import Path
import csv
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tactile_atlas.native_gel import BlankAverage, cell_roi, contact_mask, native_fields, save_native, write_blank_reference
from tactile_atlas.reconstruct import TW, register, stitch_features, read_tiles
from tactile_atlas.wrinkles import later_blank_mask, process


WEIGHTS = Path(__file__).resolve().parents[1]/'vendor/gelsight/gelsight_p5/models/nnmini_mlp_weights.bin'


def test_failed_blank_write_leaves_no_partial_reference(tmp_path, monkeypatch):
    folder = tmp_path/'calibrations'/'first'
    rgb = np.zeros((5,7,3),np.uint8)
    monkeypatch.setattr(cv2,'imwrite',lambda *args: False)
    with pytest.raises(OSError,match='untouched GelSight PNG'):
        write_blank_reference(folder,rgb,{})
    assert list(folder.parent.iterdir()) == []


def test_native_normals_respond_to_single_pixel_and_retain_odd_shape():
    blank = np.full((61,83,3),110,np.uint8)
    rgb = blank.copy()
    rgb[32,40,0] = 200
    depth, normals = native_fields(rgb,blank,WEIGHTS,.0005)
    assert depth.shape == rgb.shape[:2] and normals.shape == rgb.shape
    assert np.allclose(np.linalg.norm(normals,axis=2),1)
    assert np.count_nonzero(normals[:,:,0]) == 1 and normals[32,40,0] != 0
    assert np.ptp(depth)>0 and np.isfinite(depth).all()
    assert cell_roi((2464,3280)) == [328,246,2624,1971]


def test_no_change_suppresses_stationary_gel_marks():
    rng = np.random.default_rng(16)
    blank = rng.integers(65,200,(120,160,3),dtype=np.uint8)
    average = BlankAverage()
    for i in range(average.target):
        average.add(blank)
    assert np.array_equal(average.rgb,blank)
    assert not contact_mask(blank,average.rgb,average.noise).any()
    align_mask,response = later_blank_mask(blank,blank)
    assert response > .35 and not align_mask.any()
    changed = blank.copy()
    changed[50:70,40:70] += 25
    assert contact_mask(changed,blank,average.noise)[60,50]


def test_native_capture_round_trip_preserves_full_images_and_analyzes_crop(tmp_path):
    blank = np.full((101,141,3),120,np.uint8)
    frame = SimpleNamespace(native_rgb=blank, native_blank=blank, blank_noise=3.,
                            sequence=7, stamp=1., signature=json.dumps({'lambda':.0005}))
    source = tmp_path/'artframe'
    folder = save_native(source/'first',(0,0),(5,7,60),frame,WEIGHTS,acquisition_mode='manual')
    metadata = json.loads((folder/'capture.json').read_text())
    assert metadata['acquisition_mode']=='manual' and metadata['position_measured'] is False
    for name in ('rgb','normals','depth','untouched'):
        assert cv2.imread(str(folder/(name+'.png'))).shape == blank.shape
    out = tmp_path/'products'
    tiles,count = read_tiles(source,out,1)
    assert count == 1
    report = {'pixels_per_mm':12,'placement':[{'capture':tiles[0]['id'],'top_left_px':[0,0]}]}
    summary = process(out,report)
    assert summary['background_subtracted'] == 1
    with (out/'wrinkles/per-capture.csv').open() as f:
        row = next(csv.DictReader(f))
    assert int(row['valley_pixels']) == 0
    assert [int(row['analysis_width']),int(row['analysis_height'])] == cell_roi(blank.shape)[2:]


def test_stitch_geometry_recovers_shift_when_rgb_is_flat():
    rng = np.random.default_rng(6)
    field = cv2.GaussianBlur(rng.normal(size=(240,580)).astype(np.float32),(0,0),1)
    gy,gx = np.gradient(field)
    normals = np.dstack((-gx,-gy,np.ones_like(field)))
    normals /= np.linalg.norm(normals,axis=2)[:,:,None]
    rgb = np.zeros((240,320,3),np.uint8)
    sift = cv2.SIFT_create(nfeatures=900,contrastThreshold=.01)
    tiles = []
    for i, offset in enumerate((0,260)):
        cols = slice(offset,offset+320)
        channels = stitch_features(rgb,field[:,cols],normals[:,cols],sift)
        tiles.append(dict(cell=(0,i),origin=np.array([i*TW,0]),channels=channels))
    edge, = register(tiles)
    assert edge['method'] == 'feature translation'
    assert 'depth' in edge['used_channels'] and 'normal' in edge['used_channels']
    assert edge['channel_inliers']['rgb'] == 0
    assert np.allclose(edge['vector_px'],[260*TW/320,0],atol=.5)
