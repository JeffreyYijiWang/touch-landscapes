import json
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pytest
from PIL import Image
from tactile_atlas.touch_library import TouchLibrary, strength_field, ContourSettings, export_contours


def sample(seed=4):
    rng=np.random.default_rng(seed)
    a=np.full((160,224,3),150,np.uint8)
    for _ in range(20):
        points=rng.integers([10,10],[210,150],(4,2))
        cv2.polylines(a,[points],False,(50,50,50),2)
    return a


def test_library_persists_deduplicates_and_ranks_near_copy(tmp_path):
    lib=TouchLibrary(tmp_path/'library')
    a=sample();query=lib.add_rgb(a,label='knuckle')
    assert lib.add_rgb(a,label='duplicate')==query
    close=lib.add_rgb(cv2.GaussianBlur(a,(3,3),.4),label='near copy')
    lib.add_rgb(sample(28),label='other pattern')
    lib=TouchLibrary(lib.root)
    assert len(lib.rows())==3
    assert lib.nearest(query)[0]['id']==close
    assert Image.open(lib.folder(query)/'image.png').size==(224,160)
    assert len(lib.embedding())==3
    assert (lib.root/'embedding.json').exists()


def test_blank_has_no_wrinkles_and_mismatched_reference_fails(tmp_path):
    a=np.full((80,100,3),150,np.uint8)
    assert not strength_field(a).any()
    assert not strength_field(a,a).any()
    lib=TouchLibrary(tmp_path/'lib');item=lib.add_rgb(a)
    assert lib.nearest(item)==[]
    with pytest.raises(ValueError):strength_field(a,a[:40])


def test_svg_physical_units_and_shapely_clipping(tmp_path):
    yy,xx=np.indices((120,160));field=np.exp(-((xx-80)**2+(yy-60)**2)/600)
    p=tmp_path/'contours.svg'
    info=export_contours(field,p,ContourSettings(width_mm=80,levels=4,minimum_length_mm=1))
    root=ET.parse(p).getroot()
    assert root.attrib['width']=='80mm' and root.attrib['height']=='60mm'
    paths=root.findall('.//{http://www.w3.org/2000/svg}path')
    assert len(paths)==info['paths']==4
    for path in paths:
        points=np.array([[float(v) for v in pair.split(',')] for pair in path.attrib['d'][2:].split(' L ')])
        assert np.all(points>=0) and np.all(points<=np.array([80,60]))
    assert p.with_suffix('.png').exists()
    assert json.loads(p.with_suffix('.json').read_text())['input']=={}


def test_svg_rejects_invalid_settings_and_nan(tmp_path):
    with pytest.raises(ValueError):export_contours(np.ones((20,20)),tmp_path/'bad.svg',ContourSettings(low=.9,high=.2))
    with pytest.raises(ValueError):export_contours(np.full((20,20),np.nan),tmp_path/'bad.svg')


def test_embedding_small_collections(tmp_path):
    lib=TouchLibrary(tmp_path/'lib')
    assert lib.embedding()=={}
    lib.add_rgb(sample());assert len(lib.embedding())==1
    lib.add_rgb(sample(6));assert len(lib.embedding())==2
