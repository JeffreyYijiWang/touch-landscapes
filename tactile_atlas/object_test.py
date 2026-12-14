"""Supervised, single-point nominal-force experiment on an inanimate object.

Does not qualify Morph force or arm the normal scan engine. No XY motion,
automatic homing, alarm unlock, or resume of a held command.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import threading
import time

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QTableWidget

from .app import Window
from .motion import Settings, Stopped
from .vision import save_capture


class TargetReached(Exception):
    pass


def nominal_force(frame, baseline):
    value = (frame.total - baseline) * .00980665
    if not np.isfinite(value):
        raise RuntimeError('Invalid nominal Morph force')
    if value < -.15:
        raise RuntimeError('Load fell below tare: object moved or baseline drifted')
    if value >= .75:
        raise RuntimeError('Nominal overload: stop without declaring target success')
    return value


def check_position(position, initial, z_range):
    Settings().check(position)
    if max(abs(a-b) for a,b in zip(position[:2], initial[:2])) > .005:
        raise RuntimeError('Unexpected XY movement during Z-only test')
    if not z_range[0]-.005 <= position[2] <= z_range[1]+.005:
        raise RuntimeError('Z feedback outside the single commanded step; stopping')


class ObjectTest(Window):
    def __init__(self, output, expected_position):
        super().__init__()
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.trace = self.output / 'test.jsonl'
        self.mode.setCurrentIndex(1)
        self.port.setCurrentText('COM6')
        self.camera_index.setValue(0)
        self.morph_port.setCurrentText('COM5')
        self.setWindowTitle('INANIMATE OBJECT TEST — nominal +0.5 N — Escape / STOP')
        self.worker = None
        self.stage = 'connecting'
        self.started = time.monotonic()
        self.last_trace = 0.
        self.expected_position = tuple(expected_position)
        self.z_range = (expected_position[2], expected_position[2])
        self.camera_ready_frames = set()
        # Only STOP remains available while this dedicated controller owns motion.
        for kind in (QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QTableWidget):
            for widget in self.findChildren(kind):
                if not (isinstance(widget, QPushButton) and 'STOP' in widget.text().upper()):
                    widget.setEnabled(False)
        self.prep_timer = QTimer(self)
        self.prep_timer.timeout.connect(self.prepare)
        self.prep_timer.start(250)

    def record(self, event, **data):
        row = dict(event=event, monotonic=time.monotonic(), **data)
        with self.trace.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        print(json.dumps(row), flush=True)

    def prepare(self):
        try:
            if self.stage == 'connecting':
                self.connect_device()
                self.connect_morph()
                self.record('connected', camera=0, machine='COM6', morph='COM5')
                self.stage = 'camera'
            elif self.stage == 'camera' and self.engine.snapshot() is not None:
                obs = self.engine.snapshot()
                if time.monotonic()-obs.stamp < 1.:
                    self.camera_ready_frames.add(obs.sequence)
                if len(self.camera_ready_frames) >= 5:
                    self.zero()
                    self.stage = 'calibrating'
            elif self.stage == 'calibrating' and self.engine.reference is not None:
                self.prep_timer.stop()
                self.stage = 'testing'
                self.worker = threading.Thread(target=self.run_test, daemon=True)
                self.worker.start()
            if time.monotonic()-self.started > 100:
                raise RuntimeError('Camera calibration timed out; no descent')
        except Exception as error:
            self.prep_timer.stop()
            self.record('preparation_failed', error=str(error))
            self.bridge.message.emit(str(error))

    def guard(self, threshold=False):
        e = self.engine
        e.guard()
        check_position(e.machine.position, self.expected_position, self.z_range)
        e.camera_observation()
        if e.reference is None or e.calibrated_at is None:
            raise RuntimeError('GelSight reference lost')
        frame = self.morph.snapshot(.25)
        if self.morph.baseline is None:
            raise RuntimeError('Object tare lost')
        force = nominal_force(frame, self.morph.baseline)
        if time.monotonic()-self.last_trace >= .2:
            self.record('feedback', position=e.machine.position, nominal_force_n=force,
                        pressure_age_s=time.monotonic()-frame.stamp,
                        camera_age_s=time.monotonic()-e.snapshot().stamp)
            self.last_trace = time.monotonic()
        if threshold and force >= .5:
            raise TargetReached()
        return force, frame

    def run_test(self):
        e, m = self.engine, self.engine.machine
        e.busy = True
        moving = False
        try:
            state, initial = m.query_status(e.guard)
            Settings().check(initial)
            Settings().check_footprint(*initial[:2])
            if state != 'Idle':
                raise RuntimeError('Controller must be Idle; no automatic unlock/resume')
            if max(abs(a-b) for a,b in zip(initial, self.expected_position)) > .005:
                raise RuntimeError(f'Position changed from confirmed test location: {initial}')
            self.record('calibrated', initial=initial, calibrated_at=e.calibrated_at,
                        signature=e.calibration_signature)
            # Require a stable object-only baseline, after optical calibration.
            self.morph.tare_stable(.05/.00980665, e.guard, duration=2.)
            self.record('tared', baseline_g=self.morph.baseline, samples=self.morph.tare_samples)
            self.bridge.message.emit('Calibrated and tared. Z-only descent: 0.01 mm steps at 1 mm/min; nominal +0.5 N target.')
            self.guard()
            m.write(bytes([0x90]))  # reset feed override; F1 must mean 1 mm/min
            override_deadline = time.monotonic()+3
            while True:
                state, pos = m.query_status(lambda: self.guard())
                if state != 'Idle' or max(abs(a-b) for a,b in zip(pos, initial)) > .005:
                    raise RuntimeError('Machine moved during preparation')
                if getattr(m, 'status_fields', {}).get('Ov', '').split(',')[0] == '100':
                    break
                if time.monotonic() >= override_deadline:
                    raise RuntimeError('Could not verify 100% feed override')
            m.command('G21 G90', lambda: self.guard())
            deadline = time.monotonic()+600
            reason = None
            while time.monotonic() < deadline:
                try:
                    self.guard(threshold=True)
                    if m.position[2] <= -.5+.0001:
                        reason = 'floor_without_target'
                        break
                    target = (*initial[:2], max(-.5, round(m.position[2]-.01, 4)))
                    self.z_range = (target[2], m.position[2])
                    moving = True
                    self.record('move_requested', target=target, feed_mm_min=1)
                    m.command(f'G53 G1 Z{target[2]:.4f} F1.000',
                              lambda: self.guard(threshold=True), target, timeout=5)
                    moving = False
                    self.guard(threshold=True)
                    # No next step until a newly acquired pressure frame and camera frame
                    # both follow verified Idle completion of the previous command.
                    settled = time.monotonic()
                    while True:
                        _, pf = self.guard(threshold=True)
                        if pf.stamp > settled+.1 and e.snapshot().stamp > settled+.1:
                            break
                        time.sleep(.01)
                except TargetReached:
                    reason = 'nominal_target_reached'
                    if moving:
                        m.hold()
                    break
            if reason is None:
                raise RuntimeError('Ten-minute test timeout; no further descent')
            # Drain acknowledgments and verify stopped state. Never send cycle-start.
            stop_deadline = time.monotonic()+5
            while True:
                state, pos = m.query_status(lambda: self.guard())
                if state in ('Idle', 'Hold:0'):
                    break
                if time.monotonic() >= stop_deadline:
                    raise RuntimeError('Controller failed to confirm stopped position')
            stopped_at = time.monotonic()
            while True:
                force, pf = self.guard()
                obs = e.camera_observation()
                if obs.stamp > stopped_at and abs(obs.stamp-pf.stamp) <= .15:
                    break
                if time.monotonic()-stopped_at > 4:
                    raise RuntimeError('No synchronized fresh camera/pressure pair after stop')
                time.sleep(.01)
            obs = replace(obs, force=force, uncertainty=None, pressure=pf.grams,
                          pressure_stamp=pf.stamp)
            folder = save_capture(self.output, obs, dict(
                capture_reason=reason, position=pos, controller_state=state,
                force_source='UNVALIDATED Morph nominal delta; gain 1',
                target_n=.5, calibrated_at=e.calibrated_at,
                morph_tared_at=self.morph.baseline_stamp, tare_g=self.morph.baseline,
                pressure_stamp=pf.stamp, camera_stamp=obs.stamp,
                automatic_retraction=False), e.reference)
            np.save(folder/'morph_tare_grams.npy', self.morph.baseline_map)
            self.record('captured', folder=str(folder), reason=reason, nominal_force_n=force,
                        position=pos, state=state)
            self.bridge.message.emit('CAPTURE:'+str(folder))
            self.bridge.message.emit('Test complete. Motion stopped; no automatic resume or XY travel.')
        except Exception as error:
            try:
                m.hold()
            except Exception as hold_error:
                self.record('hold_failed', error=str(hold_error))
            self.record('failed', error=str(error), position=m.position)
            self.bridge.message.emit('TEST STOPPED: '+str(error))
        finally:
            e.busy = False
            self.stage = 'finished'

    def closeEvent(self, event):
        if self.worker and self.worker.is_alive():
            self.halt()
            event.ignore()
            self.bridge.message.emit('Stopping test; close again once stopped.')
            return
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inanimate-object-confirmed', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-position', nargs=3, type=float, required=True)
    args = parser.parse_args()
    app = QApplication([])
    window = ObjectTest(args.output, args.expected_position)
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
