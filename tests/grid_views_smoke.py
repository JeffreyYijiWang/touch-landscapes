"""Run with the desktop venv to verify real Qt/WASM processing using simulated input."""
import json
import tempfile
import time
import traceback
from pathlib import Path
import cv2
import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from tactile_atlas.grid_remote import Remote


app = QApplication([])
w = Remote()
temp = tempfile.TemporaryDirectory()
w.gallery.root = Path(temp.name)
w.sensors.blank_archive.root = Path(temp.name)/'calibrations'/'gelsight'
w.show()
w.sensors.show()
w.gallery.show()
w.port.setCurrentIndex(0)
w.connect_port()
deadline = time.monotonic()+120
stage = 0
saved_blanks = []


def tick():
    global stage
    try:
        frame = w.sensors.latest
        if stage == 0 and frame:
            assert json.loads(frame.signature)['alpha'] == .6
            w.sensors.alpha.setValue(72)
            w.sensors.regularization.setValue(4)
            w.sensors.quality.setCurrentIndex(1)
            stage = 4
        elif stage == 4 and frame:
            settings = json.loads(frame.signature)
            assert (settings['alpha'],settings['lambda'],settings['quality']) == (.72,.002,'full')
            assert not frame.calibrated
            w.sensors.calibrate()
            stage = 1
        elif stage in (1,7) and frame and frame.calibrated and w.sensors.last_saved_blank == w.sensors.blank_folder/'untouched.png':
            path = w.sensors.last_saved_blank
            assert not list(w.gallery.root.rglob('capture.json'))
            assert w.sensors.open_blank.isEnabled()
            meta = json.loads((path.parent/'reference.json').read_text())
            assert meta['reference_id'] == frame.blank_reference_id
            assert meta['frames'] == 8 and meta['simulated'] and meta['noise_dn'] == frame.blank_noise
            assert np.array_equal(cv2.imread(str(path))[:,:,::-1],frame.native_blank)
            assert path not in saved_blanks
            saved_blanks.append(path)
            if stage == 1:
                stage = 7
                w.sensors.calibrate()
                return
            w.speed.setValue(20)
            w.action('5')
            stage = 2
        elif stage == 2 and not w.busy and frame and frame.stamp > w.settled_at:
            w.sensors.activateWindow()
            stage = 3
        elif stage == 3 and w.sensors.isActiveWindow():
            QTest.keyClick(w.sensors, Qt.Key_3)
            stage = 6
        elif stage == 6 and not w.busy and frame and frame.stamp > w.settled_at:
            assert '55.0) mm at 1200 mm/min' in w.terminal.toPlainText()
            QTest.keyClick(w.sensors, Qt.Key_Return)
            assert w.pending_capture is not None
            stage = 5
        elif stage == 5 and w.pending_capture is None and not w.saving_capture:
            files = list(w.gallery.root.rglob('capture.json'))
            assert len(files) == 1, w.status.text()
            metadata = json.loads(files[0].read_text())
            assert metadata['blank_reference_id'] == saved_blanks[-1].parent.name
            assert all(path.is_file() for path in saved_blanks)
            assert len(list(w.sensors.blank_archive.root.rglob('untouched.png'))) == 2
            assert np.array_equal(cv2.imread(str(files[0].parent/'untouched.png')),cv2.imread(str(saved_blanks[-1])))
            assert json.loads(metadata['calibration'])['crop'] == dict(x=.1,y=.1,w=.8,h=.8)
            x,y = metadata['cell']
            for table in w.gallery.tables:
                assert not table.item(10-x,15-y).icon().isNull()
            for index, preview in enumerate(w.gallery.previews):
                w.gallery.setCurrentIndex(index)
                assert not preview.pixmap().isNull()
            assert w.gallery.selected_folder == files[0].parent
            assert '7000 mm/min' in w.terminal.toPlainText()
            assert 'Move target XYZ' in w.terminal.toPlainText()
            assert 'Saved X' in w.terminal.toPlainText()
            assert w.z_slider.value() == 5500
            w.gallery.set_source(True)
            assert w.gallery.tables[0].item(10-x,15-y)
            print('PASS: cropped live reconstruction, calibration, gallery Enter, persistent cell maps, Z indicator',flush=True)
            timer.stop()
            w.close()
            app.exit(0)
        if time.monotonic()>deadline:
            raise RuntimeError(f'Stage {stage}: {w.sensors.info.text()}')
    except Exception as error:
        traceback.print_exc()
        timer.stop()
        w.close()
        app.exit(1)


timer = QTimer()
timer.timeout.connect(tick)
timer.start(200)
raise SystemExit(app.exec())
