import json
import numpy as np
import pytest
from tactile_atlas.calibrate import fit
from tactile_atlas.vision import ForceModel, features


def dataset(root, n=30, simulated=False):
    for i, load in enumerate(np.linspace(0, 3, n)):
        p = root / str(i)
        p.mkdir(parents=True)
        (p/'metadata.json').write_text(json.dumps(dict(measured_load_n=float(load),
            processing_signature='same camera and crop', simulated=simulated)))
        np.savez(p/'measurement.npz', features=np.arange(1,11)*load/100)


def test_calibration_roundtrip(tmp_path):
    train, validation = tmp_path/'train', tmp_path/'validation'
    dataset(train)
    dataset(validation, 15)
    output = tmp_path/'model.json'
    result = fit(train, validation, output)
    assert result['validation_max_error_n'] < .01
    model = ForceModel(output)
    prediction, error = model.predict(np.arange(1,11)*.015)
    assert abs(prediction-1.5) < .01
    assert not result['simulated']
    with pytest.raises(ValueError, match='domain'):
        model.predict(np.full(10, 100))


def test_split_leakage_rejected(tmp_path):
    with pytest.raises(ValueError, match='disjoint'):
        fit(tmp_path, tmp_path/'nested', tmp_path/'out')


def test_capture_features_are_reference_relative():
    image = np.full((12,12,3), 100, np.uint8)
    assert np.all(features(image,image) == 0)
    with pytest.raises(ValueError, match='dimensions'):
        features(image, image[:5])
