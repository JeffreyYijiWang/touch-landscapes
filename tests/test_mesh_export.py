import json
import struct
import cv2
import numpy as np
import pytest
from tactile_atlas.mesh_export import write_height_ply,export_capture,VERTEX,FACE


def read_ply(path):
    with path.open('rb') as stream:
        header = b''
        while not header.endswith(b'end_header\n'): header += stream.readline()
        lines = header.decode().splitlines()
        count = lambda kind: int(next(s for s in lines if s.startswith('element '+kind)).split()[-1])
        vertices = np.fromfile(stream,VERTEX,count('vertex'))
        faces = np.fromfile(stream,FACE,count('face'))
        assert stream.read() == b''
    return vertices,faces


def test_streamed_mesh_preserves_native_samples_uv_colors_and_winding(tmp_path):
    rng = np.random.default_rng(2)
    depth = rng.normal(size=(19,23)).astype(np.float32)
    rgb = rng.integers(0,256,(*depth.shape,3),dtype=np.uint8)
    report = write_height_ply(tmp_path/'a.ply',depth,span=(32,24),rgb=rgb,chunk_rows=3)
    vertices,faces = read_ply(tmp_path/'a.ply')
    assert np.array_equal(vertices['xyz'][:,2],depth.ravel())
    assert np.array_equal(vertices['rgb'],rgb.reshape(-1,3))
    assert np.allclose(vertices['xyz'][[0,-1],:2],[[0,0],[32,-24]])
    assert np.allclose(vertices['uv'][[0,-1]],[[0,1],[1,0]])
    assert report['vertices']==19*23 and report['triangles']==18*22*2
    assert (faces['count']==3).all() and faces['indices'].min()==0 and faces['indices'].max()==19*23-1
    triangles = vertices['xyz'][faces['indices']]
    assert (np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])[:,2]>0).all()
    write_height_ply(tmp_path/'b.ply',depth,span=(32,24),rgb=rgb,chunk_rows=16)
    assert (tmp_path/'a.ply').read_bytes()==(tmp_path/'b.ply').read_bytes()


def capture(tmp_path,shape=(12,16)):
    folder = tmp_path/'source'; folder.mkdir()
    cv2.imwrite(str(folder/'rgb.png'),np.full((*shape,3),120,np.uint8))
    cv2.imwrite(str(folder/'untouched.png'),np.full((*shape,3),120,np.uint8))
    field = np.arange(np.prod(shape),dtype=np.float32).reshape(shape)/10
    np.savez(folder/'geometry.npz',depth=field)
    (folder/'capture.json').write_text(json.dumps(dict(cell_roi_xywh=[2,2,12,8],depth_units='solver units',calibration='{"lambda":0.0005}')))
    return folder,field


def test_capture_full_and_roi_keep_true_resolution(tmp_path):
    folder,field = capture(tmp_path)
    full = export_capture(folder,tmp_path/'full',full_sensor=True,maps=False)
    roi = export_capture(folder,tmp_path/'roi',maps=False)
    assert full['grid_size']==[16,12] and roi['grid_size']==[12,8]
    assert np.array_equal(read_ply(tmp_path/'full/mesh-native.ply')[0]['xyz'][:,2],field.ravel())
    assert np.array_equal(read_ply(tmp_path/'roi/mesh-native.ply')[0]['xyz'][:,2],field[2:10,2:14].ravel())
    with pytest.raises(FileExistsError): export_capture(folder,tmp_path/'full')


def test_native_reconstruction_uses_rgb_not_old_preview(tmp_path):
    folder,field = capture(tmp_path)
    np.savez(folder/'geometry.npz',depth=np.ones((2,2),np.float32))
    with pytest.raises(ValueError,match='lower resolution'):
        export_capture(folder,tmp_path/'bad',maps=False)
    result = export_capture(folder,tmp_path/'new',reconstruct_rgb=True,full_sensor=True,maps=False)
    assert result['grid_size']==[16,12]
    assert np.allclose(read_ply(tmp_path/'new/mesh-native.ply')[0]['xyz'][:,2],0)
    assert (tmp_path/'new/geometry-native.npz').exists()


def test_invalid_data_never_publishes_mesh(tmp_path):
    for field in (np.array([[0,np.nan],[1,2]]),np.ones((1,5))):
        with pytest.raises(ValueError): write_height_ply(tmp_path/'bad.ply',field,span=(1,1))
    assert not list(tmp_path.iterdir())
