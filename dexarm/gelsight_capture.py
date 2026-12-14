"""Explicit camera selection, fresh-frame snapshots, and local robot pose metadata."""
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import uuid


class CaptureError(RuntimeError):
    pass


def camera_devices():
    import cv2
    from cv2_enumerate_cameras import enumerate_cameras
    return [(camera.index, camera.name) for camera in enumerate_cameras(cv2.CAP_DSHOW)]


class GelsightCamera:
    def __init__(self):
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.thread = None
        self.frame = None
        self.frame_stamp = 0.
        self.frame_utc = None
        self.error = "Camera not connected."
        self.name = ""

    @property
    def connected(self):
        return self.thread is not None and self.thread.is_alive() and not self.stop_event.is_set() and not self.error

    def connect(self, index, name):
        self.close()
        self.stop_event = threading.Event()
        self.frame, self.error, self.name = None, "", name
        self.thread = threading.Thread(target=self._read, args=(index, self.stop_event), daemon=True)
        self.thread.start()
        deadline = time.monotonic()+8
        with self.condition:
            while self.frame is None and not self.error and time.monotonic() < deadline:
                self.condition.wait(.1)
            if self.error or self.frame is None:
                error = self.error or "No camera frame received. Close other apps using this camera, then reconnect."
                self.stop_event.set()
                raise CaptureError(error)
        return name

    def _read(self, index, stop):
        import cv2
        cap = None
        try:
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                raise CaptureError("Could not open the selected camera. Close other apps using it and reconnect.")
            while not stop.is_set():
                stamp = time.monotonic()
                utc = datetime.now(timezone.utc).isoformat()
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise CaptureError("Camera stopped returning images. Reconnect it before capturing.")
                with self.condition:
                    self.frame, self.frame_stamp, self.frame_utc = frame, stamp, utc
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = str(error)
                self.condition.notify_all()
        finally:
            if cap is not None:
                cap.release()

    def close(self):
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1)
            if self.thread.is_alive():
                raise CaptureError("Camera is still closing. Wait before reconnecting.")
        self.thread = None

    def capture(self, directory, metadata, not_before=0., timeout=3., cancelled=lambda: False):
        import cv2
        requested = time.monotonic()
        requested_utc = datetime.now(timezone.utc).isoformat()
        cutoff = max(requested, not_before)
        deadline = requested + timeout
        with self.condition:
            while self.connected and (self.frame is None or self.frame_stamp <= cutoff):
                if cancelled():
                    raise CaptureError("Capture cancelled. No image was saved.")
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise CaptureError("No fresh GelSight frame after Enter. No image was saved.")
                self.condition.wait(min(.1, remaining))
            if not self.connected or self.frame is None or self.frame_stamp <= cutoff:
                raise CaptureError(self.error or "Camera is disconnected. No image was saved.")
            frame, stamp = self.frame.copy(), self.frame_utc
        try:
            if cancelled():
                raise CaptureError("Capture cancelled. No image was saved.")
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            stem = datetime.now(timezone.utc).strftime("gelsight-%Y%m%dT%H%M%S.%fZ-") + uuid.uuid4().hex[:8]
            image = directory / (stem + ".png")
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise CaptureError("Could not encode the camera image.")
            if cancelled():
                raise CaptureError("Capture cancelled. No image was saved.")
            image.write_bytes(encoded.tobytes())
            manifest = {**metadata, "camera": self.name, "requested_at": requested_utc,
                        "frame_acquired_at": stamp, "image": image.name,
                        "width": frame.shape[1], "height": frame.shape[0],
                        "image_type": "raw camera RGB; no depth reconstruction"}
            image.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return image
        except (OSError, ValueError) as error:
            raise CaptureError(f"Could not save GelSight capture: {error}") from error
