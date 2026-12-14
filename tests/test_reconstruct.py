import numpy as np

from tactile_atlas.reconstruct import match_neighbors, fuse_depth, TW, TH
from tactile_atlas.relief_mesh import height_mesh


def test_fusion_preserves_sloped_depth_plane():
    y,x = np.indices((24,32),dtype=np.float32)
    depth = .7*x-.3*y+8
    normals = np.empty((*depth.shape,3),np.float32)
    normals[:] = [-.7,.3,1]
    normals /= np.linalg.norm(normals,axis=2,keepdims=True)
    assert np.allclose(fuse_depth(depth,normals),depth,atol=2e-5)


def test_neighbor_consensus_needs_edge_overlap():
    rng = np.random.default_rng(17)
    desc = rng.normal(size=(12,128)).astype(np.float32)
    points = np.column_stack((rng.uniform(TW-14,TW-2,12),np.linspace(10,TH-10,12)))
    a = dict(desc=desc,points=points,origin=np.array([0,0]))
    b = dict(desc=desc,points=points-[TW-15,1],origin=np.array([TW,0]))
    shift,n = match_neighbors(a,b)
    assert n==12 and np.allclose(shift,[TW-15,1])
    b['points'] = points
    assert match_neighbors(a,b) is None
    # Video frames lack machine positions and can revisit the same footprint.
    del a['origin'], b['origin']
    shift,n = match_neighbors(a,b,use_position=False)
    assert n==12 and np.allclose(shift,[0,0])


def test_cell_stl_winding_and_machine_dimensions():
    m = height_mesh(np.zeros((4,6)),30,42,10,14,True)
    assert m.is_volume
    assert np.allclose(m.bounds,[[20,28,-1],[30,42,0]])

