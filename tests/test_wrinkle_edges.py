import csv
import json

import numpy as np
from PIL import Image

from tactile_atlas.reconstruct import neighbor_pairs
from tactile_atlas.wrinkle_edges import crease_edges, connect_traces, recurrent_votes, sensor_pattern
from tactile_atlas.wrinkle_matrix import group_traces, write_matrix


def test_edges_use_signed_normals_and_depth_even_with_no_rgb_difference():
    yy, xx = np.indices((160, 224), dtype=np.float32)
    groove = -np.exp(-((xx - 112) / 2) ** 2)
    gy, gx = np.gradient(groove)
    upright = np.dstack((gx * 0, gy * 0, np.ones_like(groove)))
    normals = np.dstack((-gx, -gy, np.ones_like(groove)))
    rgb = np.full((*groove.shape, 3), 128, np.uint8)
    mask, _, evidence = crease_edges(rgb, groove, normals, rgb, 7, 5)
    assert mask[:, 112].sum() > 130
    assert evidence['normal'].any() and evidence['depth'].any() and not evidence['rgb'].any()
    assert not crease_edges(rgb, groove, upright, rgb, 7, 5)[0].any()
    stripe = rgb.copy()
    stripe[:, 110:115] = 220
    flat = np.zeros_like(groove)
    mask, _, edges = crease_edges(stripe, flat, upright, rgb, 7, 5)
    assert edges['rgb'].any() and not mask.any()


def trace(i, cell, p, q):
    return dict(id=i, cell=cell, closed=False, xy_mm=np.linspace(p, q, 24))


def test_continuations_link_transitively_including_diagonal_neighbors():
    lines = [trace(1,(1,1),(0,0),(1,1)), trace(2,(1,1),(1.2,1.2),(2,2)),
             trace(3,(2,2),(2.45,2.45),(3,3)), trace(4,(4,4),(3.1,3.1),(4,4))]
    links = connect_traces(lines)
    assert {(l['a'],l['b']) for l in links} == {(1,2),(2,3)}
    group_traces(lines,links)
    assert [l['group'] for l in lines] == [1,1,1,4]


def test_parallel_competitors_and_perpendicular_ends_do_not_bridge():
    lines = [trace(1,(0,0),(0,0),(1,0)),trace(2,(0,0),(1.2,.02),(2,.02)),
             trace(3,(0,0),(1.2,-.02),(2,-.02)),trace(4,(0,0),(1.15,.08),(1.15,1))]
    assert not connect_traces(lines)


def test_recurrence_is_in_sensor_coordinates_and_respects_orientation():
    mask = np.zeros((15,15),bool)
    mask[4:10,6] = True
    theta = np.zeros(mask.shape,np.float32)
    first = sensor_pattern(mask,theta,.05)
    aligned = sensor_pattern(np.roll(mask,1,axis=1),theta,.05)
    rotated = sensor_pattern(mask,theta+np.pi/2,.05)
    assert np.array_equal(recurrent_votes(mask,first,aligned),mask)
    assert not recurrent_votes(mask,first,rotated).any()


def test_neighborhood_pairs_include_diagonals_once_and_skip_missing_cells():
    cells = {(x,y) for x in range(3) for y in range(3)}
    edges = list(neighbor_pairs(cells))
    assert len(edges) == len(set(edges)) == 20
    assert sum((1,1) in edge for edge in edges) == 8
    assert not any((1,1) in edge for edge in neighbor_pairs(cells-{(1,1)}))


def test_matrix_exports_diagonal_pair_and_missing_reference_from_legacy_archive(tmp_path):
    archive = tmp_path/'captures'
    for name in ('gelsight','geometry','metadata'):
        (archive/name).mkdir(parents=True)
    _,xx = np.indices((120,160), dtype=np.float32)
    groove = -np.exp(-((xx-80.)/1.4)**2)
    gy,gx = np.gradient(groove)
    rgb = np.full((120,160,3),128,np.uint8)
    placement = []
    for x,y in ((0,0),(1,1)):
        stem = f'capture-{x}'
        Image.fromarray(rgb).save(archive/'gelsight'/f'{stem}.png')
        np.savez(archive/'geometry'/f'{stem}.npz',depth=groove,
                 normals=np.dstack((-gx,-gy,np.ones_like(groove))),
                 **({'untouched_rgb':rgb} if x==0 else {}))
        (archive/'metadata'/f'{stem}.json').write_text(json.dumps({'position':[5+10*x,7+14*y,60]}))
        placement.append(dict(cell=[x,y],capture=stem,top_left_px=[(1-y)*168,(1-x)*120]))
    report=dict(grid=[2,2],pixels_per_mm=12,depth_color_range=[-1,0],placement=placement,neighbors=[])
    folder,result=write_matrix(tmp_path, report)
    assert [c['paired_blank'] for c in result['cells']]==[True,False]
    assert len(result['pairs'])==1 and result['pairs'][0]['closest_endpoint_gap_mm'] is not None
    with (folder/'neighbor-pairs.csv').open() as f:
        pair,=csv.DictReader(f)
    assert [pair[k] for k in ('a_x','a_y','b_x','b_y')] == ['0','0','1','1']
    assert float(pair['closest_endpoint_gap_mm'])>0
    assert '/*DATA*/' not in (folder/'index.html').read_text(encoding='utf8')
    for name in ('matrix-rgb.png','matrix-depth.png','matrix-normal.png','neighborhood.png'):
        with Image.open(folder/name) as im:
            im.verify()
