from tools.demo_surface import generate
import json
import numpy as np
import trimesh
from PIL import Image


def test_synthetic_pipeline(tmp_path):
    generate(tmp_path)
    for name in ("normals.png", "depth.png"):
        with Image.open(tmp_path/"cells"/"0001"/name) as image:
            assert image.size == (240, 180)
    root=tmp_path/'native'
    info=json.loads((root/'mesh.json').read_text())
    assert info['grid_size']==[240,180]
    mesh=trimesh.load(root/'mesh-native.ply',process=False)
    with np.load(tmp_path/'cells/0001/geometry.npz') as data:
        assert np.array_equal(mesh.vertices[:,2],data['depth'].ravel())
    assert len(mesh.faces)==2*239*179
    for name in ['heightmap.png','normal.png']:
        with Image.open(root/'maps-3000x2000'/name) as im:
            assert im.size==(3000,2000)
    scene=trimesh.load(tmp_path/'scene/surface-upload.glb',force='scene')
    assert scene.geometry and all(np.isfinite(g.vertices).all() for g in scene.geometry.values())
