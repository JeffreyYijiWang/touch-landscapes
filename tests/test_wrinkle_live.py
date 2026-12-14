import json
from types import SimpleNamespace
import cv2
import numpy as np
from tactile_atlas.wrinkle_live import preview_fields, export_capture_bundle
from tactile_atlas.wrinkle_edges import Thresholds


def test_preview_is_bounded_and_does_not_mutate_source():
    rgb = np.full((480,640,3),110,np.uint8)
    depth = np.zeros((480,640),np.float32)
    normals = np.zeros_like(rgb,dtype=np.float32)
    normals[:,:,2] = 1
    f = SimpleNamespace(rgb=rgb,depth=depth,normals=normals,untouched_rgb=rgb.copy())
    images,count,size = preview_fields(f,Thresholds())
    assert size == (320,240) and count == 0
    assert all(im.shape==(240,320,3) for im in images)
    assert (rgb==110).all() and not depth.any()


def test_export_preserves_original_pixel_files(tmp_path):
    source=tmp_path/'capture'
    source.mkdir()
    image = np.random.default_rng(42).integers(0,256,(500,700,3),dtype=np.uint8)
    for name in ('rgb','depth','normals','untouched'):
        cv2.imwrite(str(source/f'{name}.png'),image)
    np.savez_compressed(source/'geometry.npz',depth=np.zeros((500,700),np.float32))
    (source/'capture.json').write_text(json.dumps({'saved_wh':[700,500]}))
    result = export_capture_bundle(source,tmp_path/'exports')
    for file in source.iterdir():
        assert file.read_bytes() == (result/file.name).read_bytes()
