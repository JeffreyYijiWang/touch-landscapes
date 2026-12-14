import csv
import json

import numpy as np
from PIL import Image

from tactile_atlas.gsmini_comparison import build, crop_box, nearby_valleys, sample_line


def test_physical_radius_and_sampling_follow_trace_length():
    valley = np.zeros((240,320),bool)
    valley[100,200] = True
    near = nearby_valleys(valley,[14,10])
    assert near[100,202] and near[102,200] and not near[102,202]
    pts,length = sample_line([[0,0],[.001,0],[1,0]],False)
    assert length==1 and np.allclose(np.diff(pts[:,0]),.02)
    _,loop = sample_line([[0,0],[1,0],[1,1]],True)
    assert np.isclose(loop,2+np.sqrt(2))
    positions = np.array([[13.3,9.6],[13.99,9.99]])
    box = crop_box(positions,np.array([14.,10.]))
    assert np.all(box[:2]<=positions.min(axis=0)) and np.all(box[2:]>=positions.max(axis=0))
    assert np.allclose(box[2:],[14,10])


def test_aligned_valley_compared_once_and_absent_blank_stays_unscored(tmp_path):
    cnn = tmp_path/'wrinkles-touchnet'
    (cnn/'fields').mkdir(parents=True)
    matrix = tmp_path/'matrix'
    (matrix/'tiles').mkdir(parents=True)
    out = tmp_path/'output'
    out.mkdir()
    valley = np.zeros((240,320),bool)
    valley[120,70:130] = True
    contact = np.zeros_like(valley)
    contact[120,100:] = True
    np.savez(cnn/'fields'/'one.npz',height=np.ones(valley.shape,np.float32),contact=contact,valley=valley)
    (cnn/'analysis.json').write_text('{"model_sha256":"fixture"}')
    (cnn/'per-capture.csv').write_text('capture,status,valley_pixels\none,processed,60\ntwo,missing matched untouched RGB,0\n')
    tiles,lines = [],[]
    for x,stem in enumerate(('one','two')):
        origin=np.array([14.*x,8.])
        tiles.append(dict(capture=stem,tag=stem,cell=[x,0],origin_mm=origin.tolist()))
        Image.new('RGB',(640,480),'#333333').save(matrix/'tiles'/f'{stem}-rgb.png')
        points=np.array([[80.,120.5],[120.,120.5]])*[14/320,10/240]+origin
        lines.append(dict(id=x+1,group=1,cell=[x,0],closed=False,xy_mm=points.tolist()))
    (matrix/'network.json').write_text(json.dumps(dict(cells=tiles,traces=lines,cell_mm=[14.,10.])))
    rows=build(matrix,out)
    assert np.isclose(rows[0]['contact_fraction'],.5,atol=.02)
    assert rows[0]['near_valley_fraction']==1 and rows[0]['height_median_relative']==1
    assert rows[1]['near_valley_fraction'] is None and rows[1]['contact_fraction'] is None
    with (out/'per-trace.csv').open() as f:
        assert [r['trace'] for r in csv.DictReader(f)]==['1','2']
    assert len(list((out/'pairs').glob('*.png')))==2
