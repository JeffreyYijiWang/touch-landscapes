import json
import os
from concurrent.futures import Future
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication, QComboBox

from tactile_atlas import row_video


def test_extraction_requests_24_fps(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(row_video.shutil, 'which', lambda _: 'ffmpeg')
    def run(args, **kwargs):
        calls.append(args)
        (tmp_path/'frames'/'00000001.png').write_bytes(b'fake image')
    monkeypatch.setattr(row_video.subprocess, 'run', run)
    assert row_video.extract_frames(tmp_path) == tmp_path/'frames'
    assert calls[0][calls[0].index('-vf')+1] == 'fps=24'


def test_confirm_and_processing_are_separate(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    sizes = QComboBox()
    sizes.addItem('small')
    sizes.addItem('large')
    sensors = SimpleNamespace(size_select=sizes, latest=None, record_sink=None, close=lambda: None)
    window = row_video.RowRecorderWindow(sensors)
    window.timer.stop()
    window.folder = tmp_path
    calls = []
    class Pool:
        def submit(self, function, *args):
            calls.append((function, args))
            return Future()
        def shutdown(self, **kwargs):
            pass
    window.pool.shutdown(wait=False)
    window.pool = Pool()
    take = tmp_path/'take-1'
    take.mkdir()
    (take/'recording.json').write_text(json.dumps({'source_wh': [3280, 2464]}))
    window.pending = take
    window.start_processing()
    assert not calls  # Unconfirmed rows cannot be processed.
    window.confirm_row()
    assert not calls  # Confirmation does not start the pipeline.
    assert json.loads((tmp_path/'rows.json').read_text())['rows'][0]['row'] == 1
    assert window.pending is None
    window.start_processing()
    assert calls[0][0] is row_video.post_process
    assert len(calls[0][1][1]) == 1
    window.job = None
    window.close()


def test_pipeline_uses_only_confirmed_rows(monkeypatch, tmp_path):
    from tactile_atlas import all_photo_pairs
    calls = []
    monkeypatch.setattr(row_video, 'extract_frames', lambda folder: folder/'frames')
    monkeypatch.setattr(row_video, 'process', lambda folder, frames: calls.append((folder,frames)) or 'done')
    monkeypatch.setattr(all_photo_pairs, 'compare', lambda root, out, row_folders: calls.append(row_folders))
    row_video.post_process(tmp_path, [{'folder': 'take-2'}, {'folder': 'take-4'}])
    assert calls[:2] == [(tmp_path/'take-2',tmp_path/'take-2/frames'),
                         (tmp_path/'take-4',tmp_path/'take-4/frames')]
    assert calls[2] == [tmp_path/'take-2', tmp_path/'take-4']

def test_row_recording_preserves_full_camera_frame(monkeypatch, tmp_path):
    import numpy as np
    from tactile_atlas import video_recorder
    monkeypatch.setattr(video_recorder.shutil, 'which', lambda _: 'ffmpeg')
    monkeypatch.setattr(video_recorder, 'png', lambda *args: None)
    pixels = np.zeros((2464, 3280, 3), dtype=np.uint8)
    frame = SimpleNamespace(native_rgb=pixels, native_blank=pixels, signature='test',
                            blank_reference_id='blank', blank_noise=3.)
    recording = video_recorder.Recording(tmp_path/'take', frame, .0005, 'config.yaml', full_frame=True)
    assert recording.meta['crop_xywh'] == [0, 0, 3280, 2464]
    recording.stop()
