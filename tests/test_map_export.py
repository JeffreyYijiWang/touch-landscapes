import json
import numpy as np
import pytest
from PIL import Image
from tactile_atlas.map_export import export_maps, resample_height, height_normals


def test_export_dimensions_precision_and_signed_range(tmp_path):
    y,x = np.mgrid[:9,:12]
    field = (x*.125-y*.25-3).astype(np.float32)
    meta = export_maps(field,tmp_path,span=(11,8),units='test',source='plane')
    with Image.open(tmp_path/'heightmap.png') as image:
        assert image.size == (3000,2000)
        decoded = np.asarray(image).astype(float)*meta['scale']+meta['offset']
    expected = resample_height(field)
    assert np.max(abs(decoded-expected)) <= meta['scale']/2+1e-6
    with Image.open(tmp_path/'normal.png') as image:
        assert image.size == (3000,2000)
        normal = np.asarray(image)[1000,1500]/127.5-1
    reference = np.array([-.125,-.25,1]); reference /= np.linalg.norm(reference)
    assert np.allclose(normal,reference,atol=.005)
    assert json.loads((tmp_path/'maps.json').read_text())['source_size'] == [12,9]


def test_triangle_not_bilinear_or_added_curvature():
    field = np.array([[0,0],[0,1]],np.float32)
    actual = resample_height(field,(5,5))
    assert actual[2,2] == 0  # shared diagonal, bilinear would invent a hump here
    assert actual[3,3] == .5
    assert np.array_equal(actual[::4,::4],field)


def test_flat_and_resolution_independent_slope(tmp_path):
    export_maps(np.full((2,2),-7.),tmp_path,span=(1,1),units='test',source='flat',size=(9,7))
    meta = json.loads((tmp_path/'maps.json').read_text())
    assert meta['scale'] == 0 and meta['offset'] == -7
    for size in ((11,7),(301,201)):
        plane = resample_height(np.array([[0,2],[3,5]]),size)
        n = height_normals(plane,(10,20))
        reference = np.array([-.2,.15,1]); reference /= np.linalg.norm(reference)
        assert np.allclose(n,reference,atol=2e-5)


@pytest.mark.parametrize('field',[np.ones((1,3)),np.array([[0,1],[2,np.nan]])])
def test_invalid_height_rejected(field):
    with pytest.raises(ValueError): resample_height(field)
