"""Fit a modest image-to-force baseline; explicitly separate held-out contact trials."""
import argparse
import json
from pathlib import Path
import numpy as np


def samples(root):
    x, y, signatures, simulated = [], [], set(), []
    paths = list(Path(root).rglob('metadata.json'))
    for path in paths:
        meta = json.loads(path.read_text())
        label = meta.get('measured_load_n')
        if label is None:
            continue
        if not np.isfinite(label) or label < 0:
            raise ValueError('Loads must be nonnegative finite Newtons')
        with np.load(path.parent/'measurement.npz', allow_pickle=False) as arrays:
            vector = arrays['features']
        if vector.shape != (10,) or not np.isfinite(vector).all():
            raise ValueError('Invalid feature vector')
        x.append(vector)
        y.append(label)
        signatures.add(meta['processing_signature'])
        simulated.append(meta['simulated'])
    if len(signatures) != 1 or len(x) < 10:
        raise ValueError('Need at least 10 labeled captures with identical processing settings per split')
    return np.asarray(x), np.asarray(y), signatures.pop(), any(simulated)


def fit(train, validation, output):
    train, validation = Path(train).resolve(), Path(validation).resolve()
    if train == validation or train in validation.parents or validation in train.parents:
        raise ValueError('Use disjoint training and held-out validation directories')
    x, y, signature, sim = samples(train)
    vx, vy, vsignature, vsim = samples(validation)
    if signature != vsignature or sim != vsim:
        raise ValueError('Training and validation source/settings must match')
    if len(np.unique(y)) < 5 or y.min() > .05 or y.max() <= 0:
        raise ValueError('Include unloaded samples and at least five distinct force levels')
    if vy.max() > y.max() or vy.min() < y.min():
        raise ValueError('Validation loads must be within training range')
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    a = np.c_[(x-mean)/scale, np.ones(len(x))]
    regularizer = np.eye(11)*.1
    regularizer[-1,-1] = 0
    weights = np.linalg.solve(a.T@a+regularizer, a.T@y)
    predicted = np.maximum(0, ((vx-mean)/scale) @ weights[:-1] + weights[-1])
    errors = np.abs(predicted-vy)
    data = dict(schema='atlas-force-v1', mean=mean.tolist(), scale=scale.tolist(),
                weights=weights[:-1].tolist(), bias=float(weights[-1]),
                feature_min=x.min(0).tolist(), feature_max=x.max(0).tolist(),
                max_force_n=float(min(y.max(), vy.max())), validation_max_error_n=float(errors.max()),
                validation_mae_n=float(errors.mean()), training_samples=len(x), validation_samples=len(vx),
                processing_signature=signature, simulated=sim,
                method='ridge image statistics; experimental, object-dependent',
                training_root=str(train), validation_root=str(validation))
    Path(output).write_text(json.dumps(data, indent=2, allow_nan=False))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--validation', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    data = fit(args.train, args.validation, args.output)
    print(f"Held-out MAE {data['validation_mae_n']:.3f} N; maximum error {data['validation_max_error_n']:.3f} N")
    print('These empirical errors are not guaranteed force bounds. Validate on the actual gel and objects.')


if __name__ == '__main__':
    main()
