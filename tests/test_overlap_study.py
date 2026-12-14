from pathlib import Path
from tactile_atlas.overlap_study import overlap, rigid_fit, transform, CORNERS, match
from tactile_atlas.overlap_study import coverage_summary, feature_tracks
import numpy as np

def test_overlap_area_is_not_iou():
    m=np.eye(3)
    m[0,2]=56
    result=overlap(m)
    assert np.isclose(result['a_percent'],90)
    assert np.isclose(result['iou_percent'],100*9/11)
    m[1,2]=40
    assert np.isclose(overlap(m)['a_percent'],81)
    m[0,2]=560
    assert overlap(m)['a_percent']==0

def test_rotated_correspondences_recover_rigid_transform():
    rng=np.random.default_rng(3)
    points=rng.uniform([20,20],[400,300],(30,2)).astype(np.float32)
    angle=.13
    m=np.array([[np.cos(angle),-np.sin(angle),80],[np.sin(angle),np.cos(angle),20],[0,0,1]])
    moved=transform(points,m).astype(np.float32)
    desc=rng.normal(size=(30,128)).astype(np.float32)
    result=match((moved,desc),(points,desc))
    assert result['inliers']==30
    assert np.max(np.abs(np.array(result['matrix'])-m))<1e-4
    assert np.max(np.abs(transform(points,rigid_fit(points,moved))-moved))<1e-4

def test_unrelated_descriptors_do_not_make_a_transform():
    rng=np.random.default_rng(4)
    points=rng.uniform([0,0],[560,400],(30,2)).astype(np.float32)
    a=rng.normal(size=(30,128)).astype(np.float32)
    b=rng.normal(size=(30,128)).astype(np.float32)
    assert match((points,a),(points,b)) is None


def test_graph_coverage_counts_cells_once_and_requires_overlap():
    pairs=[
        dict(a=0,b=1,status='supported',overlap={'a_percent':12}),
        dict(a=1,b=2,status='candidate',overlap={'a_percent':2}),
        dict(a=0,b=2,status='candidate',overlap={'a_percent':4}),
        dict(a=3,b=4,status='candidate',overlap={'a_percent':0}),
    ]
    report=coverage_summary(5,pairs)
    assert report['supported_percent']==40
    assert report['candidate_percent']==60
    assert report['target_cells']==5


def test_track_requires_two_distinct_neighbors():
    best=dict(points_a=[[10,10],[11,11]],points_b=[[10,10],[11,11]])
    edge=dict(a=0,b=1,status='candidate',best=best)
    assert feature_tracks([{}, {}, {}],[edge])==[]
    tracks=feature_tracks([{}, {}, {}],[edge,dict(edge,b=2)])
    assert tracks[0]['center']==0 and len(tracks[0]['neighbors'])==2
    assert tracks[0]['sensor_fixed_warning']
