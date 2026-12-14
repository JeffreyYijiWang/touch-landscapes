"""Manual row-video acquisition; offline work starts only on explicit request."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QLabel, QListWidget, QPushButton, QVBoxLayout, QWidget

from .video_recorder import Recording, ROOT, CONFIG, FLAGS, process


def save_manifest(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'rows.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(extraction_fps=24, row_order='top to bottom',
                                        rows=rows), indent=2), encoding='utf8')
    temporary.replace(target)


def extract_frames(folder):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('FFmpeg is required on PATH.')
    frames = folder/'frames'
    frames.mkdir(exist_ok=True)
    with (folder/'extraction.log').open('wb') as log:
        subprocess.run([ffmpeg, '-nostdin', '-y', '-v', 'error', '-i',
                        str(folder/'recording.mkv'), '-map', '0:v:0', '-vf', 'fps=24',
                        str(frames/'%08d.png')], check=True, stderr=log, creationflags=FLAGS)
    if not any(frames.glob('*.png')):
        raise RuntimeError('No frames extracted; record a longer row.')
    return frames


def post_process(folder, rows):
    from .all_photo_pairs import compare
    folders = [folder/row['folder'] for row in rows]
    messages = []
    for row in folders:
        messages.append(process(row, frames=extract_frames(row)))
    output = folder/('comparison-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    compare(folder, output, row_folders=folders)
    return output, messages


class RowRecorderWindow(QWidget):
    def __init__(self, sensors):
        super().__init__()
        self.setWindowTitle('GelSight ArtFrame • Row video capture')
        self.resize(620, 430)
        self.sensors = sensors
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = self.rec = self.pending = None
        self.rows = []
        self.folder = ROOT/'captures/row-videos'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.result = None
        self.phase = ''
        sensors.size_select.setCurrentIndex(sensors.size_select.count()-1)
        sensors.size_select.setEnabled(False)
        layout = QVBoxLayout(self)
        instructions = QLabel('Record each row in the same direction. Stop, then confirm the row. '
                              'The next confirmed row goes below it. Frames are sampled at 24 fps; '
                              'frame columns describe time order, not measured physical positions.')
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.status = QLabel('Calibrate the untouched gel in Live sensors before recording.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.list = QListWidget()
        layout.addWidget(self.list)
        self.buttons = {}
        for key, title, callback in [
            ('start', 'Start row recording', self.start_recording),
            ('stop', 'Stop recording', self.stop_recording),
            ('confirm', 'Confirm row — next row below', self.confirm_row),
            ('discard', 'Discard pending take / record again', self.discard_row),
            ('process', 'Post-process confirmed rows', self.start_processing),
            ('open', 'Open comparison results', self.open_results),
        ]:
            button = QPushButton(title)
            button.clicked.connect(callback)
            layout.addWidget(button)
            self.buttons[key] = button
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(150)
        self.tick()

    def ready(self):
        frame = self.sensors.latest
        return (frame is not None and frame.calibrated and frame.native_rgb is not None
                and frame.native_blank is not None and time.monotonic()-frame.stamp < 2)

    def start_recording(self):
        if self.job or self.pending or not self.ready():
            return
        try:
            take = self.folder/('take-'+datetime.now().strftime('%H%M%S-%f'))
            self.rec = Recording(take, self.sensors.latest,
                                 self.sensors.regularization.value()*.0005, CONFIG, full_frame=True)
            self.revision = self.sensors.revision
            self.phase = 'record'
            self.sensors.record_sink = self.rec.receive
            self.job = self.pool.submit(self.rec.encode)
            self.status.setText(f'Recording row {len(self.rows)+1} at {self.rec.w} × {self.rec.h}.')
        except Exception as exc:
            self.status.setText(str(exc))
        self.tick()

    def stop_recording(self):
        if self.rec:
            self.sensors.record_sink = None
            self.rec.stop()
            self.status.setText('Finalizing video. No post-processing has started.')

    def confirm_row(self):
        if not self.pending or self.job:
            return
        row = dict(row=len(self.rows)+1, folder=self.pending.name,
                   source_wh=json.loads((self.pending/'recording.json').read_text())['source_wh'])
        try:
            save_manifest(self.folder, self.rows+[row])
        except OSError as exc:
            self.status.setText(str(exc))
            return
        self.rows.append(row)
        self.list.addItem(f"Row {row['row']} confirmed • {row['source_wh']} • {row['folder']}")
        self.pending = None
        self.status.setText(f'Row {len(self.rows)} confirmed. Record the row below or start post-processing.')
        self.tick()

    def discard_row(self):
        if self.job or not self.pending:
            return
        self.pending = None  # Retain original video on disk, but exclude it from the manifest.
        self.status.setText('Take excluded. Ready to record this row again.')
        self.tick()

    def start_processing(self):
        if self.job or self.pending or not self.rows:
            return
        self.phase = 'process'
        self.job = self.pool.submit(post_process, self.folder, list(self.rows))
        self.status.setText('Post-processing: 24 fps PNG extraction, maps, mesh, and all cell comparisons. '
                            'Long recordings can take substantial time and disk space.')
        self.tick()

    def open_results(self):
        if self.result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result/'index.html')))

    def tick(self):
        if self.rec and self.rec.end is None and (
                self.sensors.revision != self.revision or not self.ready() or
                self.sensors.blank_folder is None or
                self.sensors.blank_folder.name != self.rec.meta['blank_reference_id']):
            self.stop_recording()
        if self.job and self.job.done():
            try:
                result = self.job.result()
                if self.phase == 'record':
                    self.pending = self.rec.folder
                    self.status.setText('Video saved. Confirm this row or discard the take.')
                else:
                    self.result, messages = result
                    self.status.setText(f'Comparison saved to {self.result}. ' + ' '.join(messages))
            except Exception as exc:
                self.status.setText(f'{self.phase} failed: {exc}. Originals remain in {self.folder}')
            finally:
                self.sensors.record_sink = None
                self.rec = self.job = None
        idle = self.job is None
        for key, enabled in dict(start=idle and not self.pending and self.ready(),
                                 stop=self.rec is not None and self.rec.end is None,
                                 confirm=idle and bool(self.pending), discard=idle and bool(self.pending),
                                 process=idle and not self.pending and bool(self.rows),
                                 open=self.result is not None).items():
            self.buttons[key].setEnabled(bool(enabled))

    def closeEvent(self, event):
        if self.job:
            if self.rec:
                self.stop_recording()
            self.status.setText('Wait for the current job to finish before closing; videos are being preserved.')
            event.ignore()
            return
        self.pool.shutdown(wait=False)
        self.sensors.close()
        event.accept()


def main():
    from .grid_views import SensorWindow
    app = QApplication(sys.argv)
    sensors = SensorWindow()
    window = RowRecorderWindow(sensors)
    sensors.set_machine(None)
    sensors.show()
    window.show()
    app.aboutToQuit.connect(window.stop_recording)
    app.aboutToQuit.connect(sensors.shutdown)
    app.exec()


if __name__ == '__main__':
    main()
