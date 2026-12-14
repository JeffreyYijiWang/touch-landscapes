"""Explicitly authorized, supervised air test. No homing, pressing, or capture."""
import argparse
import json
from pathlib import Path
import threading
import time

from PySide6.QtCore import QObject, Signal, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QPushButton

from .motion import SerialMachine, Settings, Stopped


class Events(QObject):
    message = Signal(str)
    done = Signal(bool)


class AirTest(QWidget):
    def __init__(self, port, log_path, feed=120, resume_last_edge=False):
        super().__init__()
        self.setWindowTitle('ArtFrame perimeter test — REAL MOTION — Escape to STOP')
        self.setWindowFlag(Qt.WindowStaysOnTopHint)
        self.resize(650, 270)
        self.stop = threading.Event()
        self.machine = None
        self.finished = False
        self.port, self.log_path = port, log_path
        self.feed, self.resume_last_edge = feed, resume_last_edge
        self.events = Events()
        self.events.message.connect(self.show_status)
        self.events.done.connect(self.complete)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('AIR TEST • hand removed • user confirmed homed and clear\n'
                                f'Z60 • X5–105 / Y7–217 perimeter • new moves at {feed} mm/min'))
        self.status = QLabel('Starting controller check…')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        stop = QPushButton('STOP NOW — Escape')
        stop.setStyleSheet('background:#a01820;color:white;font-size:24px;padding:18px;')
        stop.clicked.connect(self.halt)
        layout.addWidget(stop)
        QShortcut(QKeySequence('Esc'), self, activated=self.halt)
        self.worker = threading.Thread(target=self.run, daemon=True)
        QTimer.singleShot(1000, self.worker.start)

    def show_status(self, message):
        self.status.setText(message)

    def record(self, event, **values):
        entry = dict(event=event, monotonic=time.monotonic(), **values)
        with self.log_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(entry)+'\n')
        print(json.dumps(entry), flush=True)

    def guard(self):
        if self.stop.is_set():
            raise Stopped('Operator stopped air test')
        if self.machine and self.machine.position:
            Settings().check(self.machine.position)

    def halt(self):
        self.stop.set()
        if not self.finished and self.machine:
            try:
                self.machine.hold()
            except Exception as error:
                self.status.setText(f'Hold could not be sent: {error}. Use the machine physical stop.')
                return
        self.status.setText('STOP requested. No further moves will be sent.')

    def run(self):
        success = False
        try:
            self.machine = SerialMachine(self.port)
            state, start = self.machine.query_status(self.guard)
            self.record('initial_status', state=state, position=start)
            if self.resume_last_edge:
                if state != 'Hold:0' or abs(start[1]-217)>.005 or abs(start[2]-60)>.005 or not 5 <= start[0] <= 105:
                    raise RuntimeError('Held position does not match the interrupted perimeter edge')
                # Resume only the known single queued block from this test, after verifying
                # the real-time override. Do not reset/unlock or queue replacement motion.
                self.machine.write(bytes([0x90]))
                self.wait_override(100)
                for _ in range(10):
                    self.machine.write(bytes([0x91]))
                    time.sleep(.03)
                self.wait_override(200)
                self.events.message.emit('Resuming held X edge at 240 mm/min; remaining Y edge will use 300 mm/min.')
                self.record('resume_held_edge', target=[5,217,60], override_percent=200)
                self.machine.write(b'~')
                deadline=time.monotonic()+90
                while time.monotonic()<deadline:
                    self.guard()
                    state, pos=self.machine.query_status(self.guard)
                    if abs(pos[1]-217)>.005 or abs(pos[2]-60)>.005 or not 4.995<=pos[0]<=start[0]+.005:
                        raise RuntimeError('Resumed trajectory differs from the held edge')
                    if state == 'Idle':
                        if abs(pos[0]-5)>.005:
                            raise RuntimeError('Resumed edge ended at unexpected position')
                        self.record('move_verified',position=pos)
                        break
                    if state.split(':')[0] not in ('Run','Hold'):
                        raise RuntimeError(f'Unexpected resume state: {state}')
                    time.sleep(.1)
                else:
                    raise TimeoutError('Held edge did not complete')
                self.machine.write(bytes([0x90]))
                self.wait_override(100)
                state,start=self.machine.query_status(self.guard)
            if state != 'Idle':
                raise RuntimeError(f'Controller is {state}; expected Idle')
            Settings().check(start)
            # Homing was explicitly confirmed by the operator; never issue $H/$X here.
            self.machine.command('G21 G90', self.guard)
            self.machine.ready = True
            targets = [(start[0],start[1],60), (5,7,60), (105,7,60),
                       (105,217,60), (5,217,60), (5,7,60)]
            if self.resume_last_edge:
                targets=[(5,7,60)]
            for index, target in enumerate(targets):
                self.guard()
                if index or self.resume_last_edge:
                    if abs(self.machine.position[2]-60) > .005:
                        raise RuntimeError('XY blocked: Z60 was not verified')
                    Settings().check_footprint(target[0],target[1])
                self.events.message.emit(f'Move {index+1}/{len(targets)} → X {target[0]}  Y {target[1]}  Z {target[2]} mm\n'
                                         'Escape or STOP sends immediate feed hold.')
                feed=self.feed if index or self.resume_last_edge else 60
                self.record('move_requested', target=target, feed=feed)
                self.machine.move(target, feed, self.guard)
                self.record('move_verified', position=self.machine.position)
            success = True
            self.record('complete', position=self.machine.position)
        except Exception as error:
            if self.machine:
                try:
                    self.machine.hold()
                except Exception:
                    pass
            self.record('fault', error=str(error))
            self.events.message.emit(f'TEST STOPPED: {error}\nNo further moves will be sent.')
        finally:
            if self.machine:
                try:
                    self.machine.write(bytes([0x90]))
                except Exception:
                    pass
                self.machine.close()
            self.events.done.emit(success)

    def wait_override(self, expected):
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            self.guard()
            self.machine.query_status(self.guard)
            value=self.machine.status_fields.get('Ov','').split(',')[0]
            if value and int(value)==expected:
                self.record('override_verified',percent=expected)
                return
            time.sleep(.1)
        raise RuntimeError(f'Could not verify {expected}% feed override; remaining held')

    def complete(self, success):
        self.finished = True
        if success:
            self.status.setText('PERIMETER COMPLETE — verified Idle at X5, Y7, Z60.\nNo pressing or capture was performed.')

    def closeEvent(self, event):
        if not self.finished:
            self.halt()
            event.ignore()
        else:
            event.accept()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', required=True)
    parser.add_argument('--homed-and-clear-confirmed', action='store_true', required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--feed',type=int,choices=(120,300),default=120)
    parser.add_argument('--resume-last-edge',action='store_true')
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    window = AirTest(args.port, args.log, args.feed, args.resume_last_edge)
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
