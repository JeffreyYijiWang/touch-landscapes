"""Run directly on Windows; exercises the real Qt/WebEngine/WASM pipeline in simulation."""
import json
from pathlib import Path
import time
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from tactile_atlas.app import Window

app = QApplication([])
w = Window()
w.show()
started = time.monotonic()
stage = 0
output = Path('research/smoke-captures') / str(time.time_ns())
output.parent.mkdir(parents=True, exist_ok=True)
w.blank_archive.root = output/'calibrations'/'gelsight'

def tick():
    global stage
    e = w.engine
    if e and e.snapshot() and stage == 0:
        print('Camera bridge ready', flush=True)
        w.zero()
        stage = 1
    if e and e.reference is not None and stage == 1 and list(w.blank_archive.root.rglob('reference.json')):
        reference, = w.blank_archive.root.rglob('reference.json')
        record = json.loads(reference.read_text())
        assert record['image_space'] == 'processed crop' and record['size_wh'] == [320,240]
        assert (reference.parent/'untouched.png').is_file()
        print('50-frame zero completed, frame age:', time.monotonic()-e.snapshot().stamp, flush=True)
        assert e.machine.simulated
        e.machine.position = (50,50,48.5)
        e.machine.ready = True
        e.output = output
        # Place the simulated surface close to clearance to exercise Z60 retractions quickly.
        e.machine.position = (50,50,60)
        original_fresh = e.fresh
        def near_clearance(after):
            result = original_fresh(after)
            # Synthetic force only; no hardware is involved in this desktop test.
            result.force = max(0., (59.8-e.machine.position[2])*5)
            return result
        e.fresh = near_clearance
        for k,v in dict(clearance=60, floor=59, rows=1, columns=2, step=.05, tolerance=.15, settle=.1).items():
            w.inputs[k].setValue(v)
        w.command('scan')
        stage = 2
    if e and stage == 2 and not e.busy and e.commands.empty():
        captures = list(output.glob('*/metadata.json'))
        success = len(captures) == 2 and not e.faulted
        w.grab().save('research/desktop-smoke.png')
        print('SCAN_RESULT', success, len(captures), 'error:', e.last_error, w.events.toPlainText(), flush=True)
        w.close()
        app.exit(0 if success else 1)
    if time.monotonic()-started > 100:
        w.grab().save('research/desktop-smoke.png')
        print('TIMEOUT', w.events.toPlainText(), flush=True)
        w.close()
        app.exit(2)

timer = QTimer()
timer.timeout.connect(tick)
timer.start(250)
diagnostics = QTimer()
diagnostics.timeout.connect(lambda: w.web.page().runJavaScript(
    'JSON.stringify({status:typeof state === "undefined" ? "missing script" : state.status})',
    lambda value: print(value, flush=True)))
diagnostics.start(10000)
raise SystemExit(app.exec())
