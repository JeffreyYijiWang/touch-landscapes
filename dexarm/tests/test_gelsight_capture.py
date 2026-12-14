from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from gelsight_capture import GelsightCamera, CaptureError


class CaptureTests(unittest.TestCase):
    def camera_with_stale_frame(self):
        camera = GelsightCamera()
        camera.thread = Mock(is_alive=lambda: True)
        camera.error = ""
        camera.name = "Synthetic GelSight test"
        camera.frame = np.zeros((3, 4, 3), dtype=np.uint8)
        camera.frame_stamp = time.monotonic()-10
        return camera

    def test_enter_capture_waits_for_fresh_frame_and_pairs_pose_metadata(self):
        camera = self.camera_with_stale_frame()
        def publish():
            time.sleep(.05)
            with camera.condition:
                camera.frame = np.full((3, 4, 3), 75, dtype=np.uint8)
                camera.frame_stamp = time.monotonic()
                camera.frame_utc = datetime.now(timezone.utc).isoformat()
                camera.condition.notify_all()
        worker = threading.Thread(target=publish)
        worker.start()
        with tempfile.TemporaryDirectory() as directory:
            image = camera.capture(directory, {"completed_recorded_position": 2, "estimated_rail_mm": 35})
            worker.join()
            self.assertTrue(np.all(cv2.imread(str(image)) == 75))
            metadata = json.loads(image.with_suffix(".json").read_text())
            self.assertEqual(metadata["completed_recorded_position"], 2)
            self.assertEqual(metadata["estimated_rail_mm"], 35)
            self.assertEqual(metadata["width"], 4)
            self.assertGreater(metadata["frame_acquired_at"], metadata["requested_at"])

    def test_stale_and_disconnected_cameras_save_nothing(self):
        camera = self.camera_with_stale_frame()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(CaptureError, "fresh"):
                camera.capture(directory, {}, timeout=.02)
            camera.error = "Disconnected"
            with self.assertRaises(CaptureError):
                camera.capture(directory, {})
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_cancelled_capture_does_not_save_a_stale_frame(self):
        camera = self.camera_with_stale_frame()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(CaptureError, "cancelled"):
                camera.capture(directory, {}, cancelled=lambda: True)
            self.assertEqual(list(Path(directory).iterdir()), [])
