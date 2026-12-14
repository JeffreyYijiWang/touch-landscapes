"""Local atomic autosave. Encoder values are ticks, not Cartesian millimeters."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Recording:
    def __init__(self, directory, simulated=False, include_rail=False):
        self.directory = Path(directory)
        self.simulated = simulated
        self.include_rail = include_rail
        self.created_at = utc_now()
        self.points = []
        self.path = self.directory / (datetime.now().strftime("teach-%Y%m%d-%H%M%S-%f") + ".json")

    def document(self, points=None):
        return {"schema_version": 2, "device": "Rotrics DexArm", "simulated": self.simulated,
                "created_at": self.created_at, "units": "encoder_ticks",
                "cartesian_units": "mm", "include_rail": self.include_rail,
                "rail_reference": "homed_zero_mm" if self.include_rail else None,
                "playback_order": "arm_then_rail",
                "points": self.points if points is None else points}

    @staticmethod
    def write(path, document):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as f:
            json.dump(document, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)

    def append(self, position, port, cartesian=None, rail_mm=None):
        if self.include_rail and rail_mm is None:
            raise ValueError("A combined recording requires a known rail position.")
        point = {"index": len(self.points) + 1, "captured_at": utc_now(), "port": port,
                 "encoders": {"x": position.x, "y": position.y, "z": position.z},
                 "command": position.command}
        if cartesian is not None:
            point["cartesian"] = dict(cartesian)
        point["rail_mm"] = rail_mm
        points = [*self.points, point]
        self.write(self.path, self.document(points))
        self.points = points
        return point

    def export(self, path):
        self.write(path, self.document())
