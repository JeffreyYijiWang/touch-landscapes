from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np


@dataclass
class Observation:
    rgb: np.ndarray
    mask: np.ndarray
    depth: np.ndarray
    normals: np.ndarray
    features: np.ndarray
    stamp: float
    sequence: int
    force: float | None = None
    uncertainty: float = 0.0
    geometry: str = "Uncalibrated appearance proxy"
    pressure: np.ndarray | None = None
    pressure_stamp: float | None = None


def features(rgb, reference):
    """Fixed RGB-order, reference-relative features; no arbitrary Newton scaling."""
    if rgb.shape != reference.shape:
        raise ValueError("Camera dimensions changed; acquire a new reference")
    diff = (rgb.astype(np.float32) - reference.astype(np.float32)) / 255
    magnitude = np.linalg.norm(diff, axis=2)
    return np.r_[np.mean(np.abs(diff), axis=(0, 1)), np.std(diff, axis=(0, 1)),
                 np.percentile(magnitude, [50, 90, 99]), np.mean(magnitude > .06)]


class ForceModel:
    def __init__(self, path):
        self.path = str(path)
        self.data = json.loads(Path(path).read_text())
        d = self.data
        if d.get("schema") != "atlas-force-v1":
            raise ValueError("Unsupported force model schema")
        for key in ("mean", "scale", "weights", "feature_min", "feature_max"):
            value = np.asarray(d[key], float)
            if value.shape != (10,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid model {key}")
        if np.any(np.asarray(d["scale"]) <= 0):
            raise ValueError("Invalid model scale")
        for key in ("bias", "validation_max_error_n", "max_force_n"):
            if not np.isfinite(d[key]) or (key != 'bias' and d[key] < 0):
                raise ValueError(f"Invalid model {key}")
        self.digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def predict(self, vector):
        d = self.data
        # A rough domain check, not proof of generalization to a new material/shape.
        lo, hi = np.array(d["feature_min"]), np.array(d["feature_max"])
        pad = np.maximum((hi - lo) * .15, .005)
        if np.any(vector < lo - pad) or np.any(vector > hi + pad):
            raise ValueError("Image outside force calibration domain")
        value = float(((vector - d["mean"]) / d["scale"]) @ d["weights"] + d["bias"])
        if not np.isfinite(value) or value > d["max_force_n"]:
            raise ValueError("Force outside calibrated range")
        return max(0., value), float(d["validation_max_error_n"])


def views(obs):
    depth = cv2.normalize(obs.depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return [obs.rgb, cv2.cvtColor(obs.mask, cv2.COLOR_GRAY2RGB),
            cv2.cvtColor(cv2.applyColorMap(depth, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB),
            np.clip((obs.normals + 1)*127.5, 0, 255).astype(np.uint8)]


def save_capture(root, obs, metadata, reference):
    folder = Path(root) / (time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1000000000:09d}")
    folder.mkdir(parents=True, exist_ok=False)
    for name, rgb in zip(("rgb", "mask", "depth_preview", "normal_map"), views(obs)):
        if not cv2.imwrite(str(folder / f"{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError("Image could not be saved")
    np.savez_compressed(folder / "measurement.npz", depth=obs.depth, normals=obs.normals,
                        features=obs.features, reference=reference, rgb=obs.rgb)
    if obs.pressure is not None:
        np.save(folder / 'morph_pressure_grams.npy', obs.pressure)
    metadata.update(force_n=obs.force, empirical_error_n=obs.uncertainty,
                    geometry=obs.geometry, frame_sequence=obs.sequence,
                    frame_age_s=time.monotonic()-obs.stamp)
    # Full-resolution unscaled mesh, same solver-unit Z as the upstream viewer.
    h, w = obs.depth.shape
    with (folder / 'mesh.obj').open('w') as mesh:
        mesh.write('# XY pixel coordinates; Z solver units, not millimeters\n')
        for y in range(h):
            for x in range(w):
                mesh.write(f'v {x} {-y} {obs.depth[y,x]:.7f}\n')
        for y in range(h-1):
            for x in range(w-1):
                a = y*w+x+1
                mesh.write(f'f {a} {a+w} {a+1}\nf {a+1} {a+w} {a+w+1}\n')
    # Write the manifest last: calibration discovery ignores incomplete captures.
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return folder
