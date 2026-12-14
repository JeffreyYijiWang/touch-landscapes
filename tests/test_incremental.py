import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh

from tactile_atlas import incremental as inc


def capture(source,name,cell,phase=0):
    folder = source/name
    folder.mkdir(parents=True)
    y,x = np.indices((48,64),dtype=np.float32)
    depth = .3*np.sin(x/4+phase)+.1*np.cos(y/5)
    gy,gx = np.gradient(depth)
    normals = inc.unit(np.stack((-gx,-gy,np.ones_like(x)),axis=-1))
    rgb = np.stack((110+30*np.sin(x/4+phase),120+20*np.cos(y/5),100+10*np.sin((x+y)/4)),axis=-1).astype(np.uint8)
    assert cv2.imwrite(str(folder/'rgb.png'),rgb)
    np.savez_compressed(folder/'geometry.npz',depth=depth,normals=normals,untouched_rgb=np.full_like(rgb,110))
    (folder/'capture.json').write_text(json.dumps(dict(cell=cell,position=[5+10*cell[0],7+14*cell[1],60])))
    return folder


def snapshot(output):
    return {str(p.relative_to(output)):(p.stat().st_mtime_ns,p.read_bytes())
            for p in output.rglob('*') if p.is_file() and p.suffix in ('.bin','.npz')}


def test_incremental_reuses_unchanged_cells_buffers_and_matches(tmp_path):
    source,out = tmp_path/'captures',tmp_path/'mesh'
    capture(source,'001',(0,0))
    capture(source,'002',(8,12))
    first = inc.update(source,out)
    assert len(first['processed_cells']) == 2
    before = snapshot(out)
    upload = out/'surface-upload.glb'
    assert first['upload_updated']
    upload_time = upload.stat().st_mtime_ns
    scene_time = (out/'surface.gltf').stat().st_mtime_ns
    repeat = inc.update(source,out)
    assert repeat['processed_cells'] == repeat['mesh_chunks_rebuilt'] == []
    assert repeat['neighbor_pairs_processed'] == 0
    assert snapshot(out) == before
    assert (out/'surface.gltf').stat().st_mtime_ns == scene_time
    assert not repeat['upload_updated']
    assert upload.stat().st_mtime_ns == upload_time
    capture(source,'003',(0,1))
    result = inc.update(source,out)
    assert result['processed_cells'] == ['x00_y01']
    assert result['neighbor_pairs_processed'] == 1
    assert set(result['reused_cells']) == {'x00_y00','x08_y12'}
    assert all(snapshot(out)[key] == value for key,value in before.items())
    scene = trimesh.load(out/'surface.gltf',force='scene')
    bundled = trimesh.load(upload,force='scene')
    assert result['upload_updated']
    assert len(bundled.geometry) == len(scene.geometry)
    for original, packaged in zip(scene.geometry.values(), bundled.geometry.values()):
        assert np.array_equal(original.vertices, packaged.vertices)
        assert np.array_equal(original.faces, packaged.faces)
        assert np.array_equal(original.visual.uv, packaged.visual.uv)
        assert np.array_equal(np.asarray(original.visual.material.baseColorTexture),
                              np.asarray(packaged.visual.material.baseColorTexture))
    assert len(scene.geometry) == result['total_chunks']
    assert all(np.isfinite(g.vertices).all() for g in scene.geometry.values())
    meta = json.loads((out/'incremental.json').read_text())
    assert meta['cells']['x00_y00']['placed'] == [inc.WIDTH-inc.TW,inc.HEIGHT-inc.TH]
    upload.unlink()
    repaired = inc.update(source,out)
    assert repaired['processed_cells'] == repaired['mesh_chunks_rebuilt'] == []
    assert repaired['upload_updated'] and upload.is_file()


def test_failed_bundle_keeps_previous_upload_and_retries(tmp_path, monkeypatch):
    source,out = tmp_path/'captures',tmp_path/'mesh'
    capture(source,'001',(0,0))
    inc.update(source,out)
    upload = out/'surface-upload.glb'
    before = upload.read_bytes()
    capture(source,'002',(0,1))
    original = inc.export_glb
    def fail(*args):
        raise OSError('Disk full')
    monkeypatch.setattr(inc,'export_glb',fail)
    with pytest.raises(OSError,match='Disk full'):
        inc.update(source,out)
    assert upload.read_bytes() == before
    monkeypatch.setattr(inc,'export_glb',original)
    result = inc.update(source,out)
    assert result['upload_updated'] and upload.read_bytes() != before


def test_recapture_invalidates_only_changed_cell_and_adjacent_pairs(tmp_path):
    source,out = tmp_path/'captures',tmp_path/'mesh'
    capture(source,'001',(0,0))
    capture(source,'002',(0,1))
    inc.update(source,out)
    capture(source,'003',(0,0),phase=1)
    result = inc.update(source,out)
    assert result['processed_cells'] == ['x00_y00']
    assert result['reused_cells'] == ['x00_y01']
    assert result['neighbor_pairs_processed'] == 1
    other = tmp_path/'other'
    other.mkdir()
    with pytest.raises(ValueError,match='different capture folder'):
        inc.update(other,out)


def test_neighbor_mesh_sections_have_identical_boundary_samples(tmp_path):
    source,out = tmp_path/'captures',tmp_path/'mesh'
    capture(source,'001',(4,5))
    inc.update(source,out)
    records = json.loads((out/'incremental.json').read_text())['cells']
    record = next(iter(records.values()))
    x,y = map(int,record['placed'])
    left = (x-10,y-10,x+80,y+80)
    right = (x+80,y-10,x+180,y+80)
    a = inc.patch_fields(left,records,out,{})
    b = inc.patch_fields(right,records,out,{})
    assert np.allclose(a[0][:,-1],b[0][:,0],atol=1e-6)
    assert np.allclose(a[4][:,-1],b[4][:,0],atol=1e-5)


def test_update_lock_prevents_concurrent_writers(tmp_path):
    source,out = tmp_path/'captures',tmp_path/'mesh'
    capture(source,'001',(0,0))
    out.mkdir()
    with inc.locked(out):
        with pytest.raises(RuntimeError,match='already running'):
            inc.update(source,out)
