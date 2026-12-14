import json
from pathlib import Path
import queue
import threading
import time
from dataclasses import asdict, replace

import numpy as np

from .motion import Settings, Stopped
from .vision import ForceModel, Observation, features, save_capture


class Engine:
    """Worker owns motion; UI supplies immutable, timestamped processed camera frames."""
    def __init__(self, machine, notify=lambda *_: None, output="captures"):
        self.machine = machine
        self.notify = notify
        self.output = Path(output)
        self.settings = Settings()
        self.stop = threading.Event()
        self.quit = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.reference = None
        self.model = None
        self.morph = None
        self.pad = None
        self.armed = False
        self.busy = False
        self.faulted = False
        self.last_error = None
        self.calibration_signature = None
        self.calibrated_at = None
        self.commands = queue.Queue(maxsize=1)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, action, *args):
        if self.busy or not self.commands.empty():
            raise RuntimeError("An operation is already running")
        # Reject unmet setup requirements before scheduling work. These are not
        # in-motion faults and must not turn an innocent click into a feed hold.
        self.guard()
        if action in ('goto', 'lift', 'step_z', 'approach', 'scan'):
            self.require_ready()
        self.busy = True
        try:
            self.commands.put_nowait((action, args))
        except Exception:
            self.busy = False
            raise

    def publish(self, obs, signature):
        with self.lock:
            if self.calibration_signature is not None and signature != self.calibration_signature:
                self.reference = None
                self.armed = False
                self.calibrated_at = None
                if self.morph:
                    self.morph.clear_tare()
            self.latest = obs

    def snapshot(self):
        with self.lock:
            return self.latest

    def halt(self):
        self.stop.set()
        self.armed = False
        self.faulted = True
        self.machine.hold()
        self.notify("Stopped — feed hold latched. Reconnect before further motion.")

    def guard(self, force=False):
        if self.stop.is_set() or self.quit.is_set() or self.faulted:
            raise Stopped("Stop is latched; reconnect and home")
        if force:
            obs = self.observe()
            if obs.force is None:
                raise RuntimeError("Load a force calibration before descending")
            if obs.force + obs.uncertainty >= self.settings.limit:
                raise RuntimeError("Estimated force plus empirical error reached stop limit")
        return True

    def observe(self):
        obs = self.camera_observation()
        if self.morph is not None:
            force, error, pressure = self.morph.force(min(.5, self.settings.stale))
            obs = replace(obs, force=force, uncertainty=error, pressure=pressure.grams,
                          pressure_stamp=pressure.stamp)
        return obs

    def camera_observation(self):
        obs = self.snapshot()
        if obs is None or time.monotonic() - obs.stamp > self.settings.stale:
            age = float('inf') if obs is None else time.monotonic() - obs.stamp
            raise RuntimeError(f"Camera/processing feedback stale ({age:.2f}s > {self.settings.stale:.2f}s)")
        if not np.isfinite(obs.depth).all() or not np.isfinite(obs.normals).all():
            raise RuntimeError("Invalid geometry feedback")
        return obs

    def require_prepared(self):
        if self.reference is None:
            raise RuntimeError('Calibrate untouched GelSight before capture')
        if self.morph:
            if self.calibrated_at is None or self.morph.baseline is None or (self.morph.baseline_stamp or 0) <= self.calibrated_at:
                raise RuntimeError('After GelSight calibration, place the object and tare Morph before capture')

    def tare_object(self):
        if self.armed or self.reference is None or self.calibrated_at is None or self.morph is None:
            raise RuntimeError('Disarm and calibrate untouched GelSight before object tare')
        self.camera_observation()
        if not self.machine.simulated:
            state, pos = self.machine.query_status(self.guard)
            self.settings.check(pos)
            if state != 'Idle' or abs(pos[2]-60) > .005:
                raise RuntimeError('Object tare requires fresh Idle controller status at Z = 60')
        gain = self.morph.profile['gain'] if self.morph.profile else 1
        self.morph.tare_stable(self.settings.tolerance/(2*.00980665*gain), self.guard)
        self.notify(f'Object tare complete: {self.morph.baseline:.3f} g offset; additional pressing force now zero')

    def fresh(self, after):
        deadline = time.monotonic() + self.settings.stale + 1
        while time.monotonic() < deadline:
            # Machine is stationary here. Reacquire after a capture/settle instead of
            # treating disk or screenshot latency as permission to reuse an old frame.
            self.guard()
            obs = self.snapshot()
            if obs is not None and time.monotonic() - obs.stamp <= self.settings.stale:
                self.guard(True)
                obs = self.observe()
                if obs.stamp > after and (obs.pressure_stamp is None or obs.pressure_stamp > after):
                    return obs
            time.sleep(.02)
        self.observe()  # report stale/invalid data precisely
        raise RuntimeError("No new camera frame after motion")

    def move(self, p, feed, monitor=True):
        self.settings.check(p)
        # Vertical retraction is always possible; descent and XY require a valid footprint.
        old = self.machine.position
        if p[:2] != old[:2]:
            if abs(old[2]-60) > .005 or abs(p[2]-60) > .005:
                raise ValueError('Raise to Z = 60 before every XY move')
        if p[:2] != old[:2] or p[2] < old[2]:
            self.settings.check_footprint(p[0], p[1])
            if p[2] < self.settings.floor:
                raise ValueError('Target below lower Z limit')
        if self.pad is not None and (p[:2] != old[:2] or p[2] < old[2]):
            self.pad.check(p[0], p[1], self.settings.cell_width, self.settings.cell_height)
        self.guard(monitor)
        self.machine.move(p, feed, lambda: self.guard(monitor))

    def require_ready(self):
        self.guard()
        self.settings.validate()
        if not self.machine.ready:
            raise RuntimeError("Home before motion")
        self.settings.check(self.machine.position)
        if not self.machine.simulated and not self.armed:
            raise RuntimeError("Verify setup and arm hardware motion first")
        if self.morph is not None and self.pad is None:
            raise RuntimeError('Register Morph edges before motion')

    def goto(self, x, y):
        self.require_ready()
        x0, y0, z = self.machine.position
        # Never traverse while indented. Raise first, then move XY at clearance.
        if z > self.settings.clearance + .005:
            raise RuntimeError("Current Z above configured clearance; set clearance to current Z or higher")
        self.move((x0, y0, self.settings.clearance), self.settings.travel_feed, False)
        obs = self.fresh(time.monotonic() + self.settings.settle)
        if obs.force is not None and obs.force > self.settings.tolerance:
            raise RuntimeError("Contact remains at clearance; XY travel blocked")
        self.move((x, y, self.settings.clearance), self.settings.travel_feed)

    def approach(self, cell=None):
        self.require_ready()
        self.require_prepared()
        if self.morph is not None:
            self.morph.force()
            p = self.morph.profile
            if self.settings.limit > p['max_force_n'] or self.settings.target + p['validation_max_error_n'] >= self.settings.limit:
                raise RuntimeError('Force target/limit exceed Morph qualification')
        elif not self.machine.simulated:
            if self.model is None:
                raise RuntimeError("A measured-load force calibration is required")
            if self.settings.limit > self.model.data["max_force_n"]:
                raise RuntimeError("Stop limit exceeds force calibration range")
            if self.settings.target + self.model.data["validation_max_error_n"] >= self.settings.limit:
                raise RuntimeError("Target plus validation error must be below force limit")
        started = time.monotonic()
        stable = 0
        after = started
        # Full 60.5 mm travel at 2 mm/min takes >30 minutes, plus settling per step.
        travel = max(0, self.machine.position[2]-self.settings.floor)
        timeout = travel/self.settings.approach_feed*60 + (travel/self.settings.step+1)*(self.settings.settle+self.settings.stale+1) + 30
        while time.monotonic() - started < timeout:
            obs = self.fresh(after)
            after = max(obs.stamp, obs.pressure_stamp or 0)
            if obs.force > self.settings.target + self.settings.tolerance:
                raise RuntimeError("Target overshot; stopped without capture")
            if obs.force >= self.settings.target - self.settings.tolerance:
                stable += 1
                if stable >= 3:
                    path = self.capture(cell, observation=obs, reason='target_reached')
                    self.notify(f"Captured {path.name}")
                    x, y, _ = self.machine.position
                    self.move((x, y, self.settings.clearance), self.settings.travel_feed, False)
                    return path
                continue
            stable = 0
            x, y, z = self.machine.position
            if z <= self.settings.floor + 1e-7:
                path = self.capture(cell, observation=obs, reason='floor_without_target')
                self.notify('Captured at lower Z limit; target force not reached')
                self.move((x, y, 60), self.settings.travel_feed, False)
                return path
            next_z = max(self.settings.floor, z - self.settings.step)
            self.move((x, y, next_z), self.settings.approach_feed)
            after = time.monotonic() + self.settings.settle
        raise TimeoutError("Contact search exceeded bounded travel/settle time")

    def capture(self, cell=None, label=None, observation=None, reason='manual'):
        self.require_prepared()
        obs = observation if observation is not None else self.observe()
        if self.reference is None:
            raise RuntimeError("Zero first")
        metadata = dict(position_mm=self.machine.position, cell=cell, capture_reason=reason,
                        target_reached=reason == 'target_reached', calibrated_at=self.calibrated_at,
                        morph_tared_at=self.morph.baseline_stamp if self.morph else None,
                        simulated=self.machine.simulated, settings=asdict(self.settings),
                        measured_load_n=label, force_model_sha256=self.model.digest if self.model else None,
                        processing_signature=self.calibration_signature,
                        force_source='Morph' if self.morph else ('simulation' if self.machine.simulated else 'image model'),
                        morph_serial=self.morph.serial_number if self.morph else None,
                        morph_baseline_g=self.morph.baseline if self.morph else None,
                        morph_qualification=self.morph.profile if self.morph else None,
                        morph_edges=asdict(self.pad) if self.pad else None,
                        pressure_stamp=obs.pressure_stamp)
        path = save_capture(self.output, obs, metadata, self.reference)
        self.notify('CAPTURE:' + str(path.resolve()))
        return path

    def run(self):
        while not self.quit.is_set():
            try:
                action, args = self.commands.get(timeout=.1)
            except queue.Empty:
                continue
            self.busy = True
            try:
                self.guard()
                self.notify(action.replace("_", " ").capitalize())
                if action == "home":
                    self.machine.home(lambda: self.guard())
                    self.settings.check(self.machine.position)
                elif action == 'status':
                    state, position = self.machine.query_status(self.guard)
                    self.notify(f'Controller {state}: {position}; status check does not establish homing')
                elif action == 'tare_object':
                    self.tare_object()
                elif action == "goto":
                    self.goto(*args)
                elif action == "lift":
                    self.require_ready()
                    x, y, z = self.machine.position
                    if z > self.settings.clearance:
                        raise ValueError("Clearance below current Z")
                    self.move((x, y, self.settings.clearance), self.settings.travel_feed, False)
                elif action == "step_z":
                    self.require_ready()
                    x, y, z = self.machine.position
                    down = args[0] < 0
                    p = (x, y, z + self.settings.step * args[0])
                    if p[2] < self.settings.floor:
                        raise ValueError("Lower Z limit")
                    self.move(p, self.settings.approach_feed, down)
                elif action == "approach":
                    self.approach()
                elif action == "scan":
                    self.require_prepared()
                    self.require_ready()
                    if self.pad:
                        for _, _, x, y in self.settings.grid():
                            self.pad.check(x, y, self.settings.cell_width, self.settings.cell_height)
                    for row, col, x, y in self.settings.grid():
                        self.notify(f"Cell {row+1}, {col+1}")
                        self.goto(x, y)
                        self.approach((row, col))
                elif action == "capture":
                    self.notify(str(self.capture()))
                elif action == "label":
                    self.notify(str(self.capture(label=args[0])))
                self.notify("Ready")
            except Exception as error:
                self.last_error = str(error)
                try:
                    self.halt()
                except Exception:
                    pass
                self.notify(f"FAULT: {error}")
            finally:
                self.busy = False

    def close(self):
        self.quit.set()
        try:
            self.machine.hold()
        except Exception as error:
            self.notify(f'Could not send feed hold while closing: {error}')
        finally:
            self.thread.join(timeout=2)
            self.machine.close()
