import json
import cv2
import numpy as np

from tactile_atlas.texture_features import FeatureSettings,run
from tactile_atlas.texture_waves import encode_waves,decode_waves,bean_mesh


def test_full_fourier_roundtrip_preserves_pixels():
    image=np.random.default_rng(12).integers(0,256,(20,32,3),dtype=np.uint8)
    payload,restored,fraction=encode_waves(image,1.)
    assert np.array_equal(image,restored)
    assert np.array_equal(restored,decode_waves(payload))
    assert fraction==1


def test_partial_fourier_retains_dimensions():
    image=np.random.default_rng(12).integers(0,256,(20,32,3),dtype=np.uint8)
    payload,restored,fraction=encode_waves(image,.1)
    assert restored.shape==image.shape
    assert .1<=fraction<.2
    assert np.array_equal(restored,decode_waves(payload))


def test_bean_geometry_is_independent_of_texture():
    a,_=bean_mesh(np.zeros((20,32,3),np.uint8))
    b,_=bean_mesh(np.full((20,32,3),255,np.uint8))
    assert np.array_equal(a.vertices,b.vertices)
    assert np.array_equal(a.faces,b.faces)
    assert np.isfinite(a.vertices).all()


def test_rgb_run_needs_no_depth_files(tmp_path):
    source=tmp_path/'source';source.mkdir()
    rng=np.random.default_rng(7)
    image=rng.integers(0,256,(400,560,3),dtype=np.uint8)
    image=cv2.GaussianBlur(image,(3,3),0)
    shifted=cv2.warpAffine(image,np.float32([[1,0,24],[0,1,10]]),(560,400))
    for i,im in enumerate((image,shifted)):
        assert cv2.imwrite(str(source/f'{i}-rgb.png'),im)
    tiles=[dict(cell=[i,0],nominal=[[1,0,i*560],[0,1,0],[0,0,1]],capture=str(i)) for i in range(2)]
    (source/'report.json').write_text(json.dumps(dict(tiles=tiles)))
    result=run(source,tmp_path/'output',FeatureSettings(max_features=300),progress=lambda s:None)
    assert result['method']=='rgb-only'
    assert result['coverage']['candidate_percent']==100
    assert result['pairs'][0]['best']['inliers']>6
    assert 'skeleton' not in result['pairs'][0]
