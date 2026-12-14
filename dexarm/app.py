"""Run with python app.py. Tk stays responsive while serial I/O runs in one worker."""
import argparse
import copy
import json
import queue
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from dexarm import DexArm, EncoderPosition, RobotError, HomeConfirmationRequired, available_ports, validate_cartesian
from diagnostic_log import DiagnosticLog
from recording import Recording
from playback import replay, validate_program
from step_playback import StepPlayback
from gelsight_capture import GelsightCamera, CaptureError, camera_devices
from position_view import PositionView
from play_view import PlayView
from scroll_page import ScrollPage


class DemoArm:
    """Explicitly isolated UI demo; never opens a serial port."""
    connected = False
    teaching = False
    port = None
    count = 0
    arm_homed = False
    rail_position = None
    motion_fault = ""
    rail_home_pending = False

    def __init__(self):
        self.position = {"x": 0.0, "y": 300.0, "z": 0.0}
        self.visual_sample = None

    def read_visual_position(self):
        self.visual_sample = (dict(self.position), time.monotonic())
        return dict(self.position)

    def connect(self, port):
        self.connected, self.port = True, "DEMO"
        return "DEMO • No robot connected"

    def start_teaching(self, preserve_rail=False):
        self.arm_homed = False
        if not preserve_rail:
            self.rail_position = None
        self.teaching = True

    def hold_arm(self):
        self.teaching = False
        self.arm_homed = True

    def require_motion_ready(self):
        if not self.connected or self.teaching or self.motion_fault:
            raise RobotError("Connect and hold the arm before movement.")

    def prepare_recording(self, include_rail=True):
        self.require_motion_ready()
        if not self.arm_homed or (include_rail and self.rail_position is None):
            raise RobotError("Home the arm and rail first.")

    def capture_pose(self, include_rail=True):
        if include_rail and self.rail_position is None:
            raise RobotError("Home the rail first.")
        return self.record(), self.read_visual_position(), self.rail_position if include_rail else None

    def move_arm(self, position, feedrate=600):
        self.require_motion_ready()
        self.position = validate_cartesian(position)
        self.read_visual_position()
        return self.position

    def jog_arm(self, axis, distance):
        position = dict(self.position)
        position[axis] += distance
        return self.move_arm(position)

    def move_rail_to(self, target, feedrate=600):
        self.require_motion_ready()
        if self.rail_position is None or not 0 <= target <= 1000:
            raise RobotError("Home the rail and choose a valid target.")
        self.rail_position = target
        return target

    def home_arm(self):
        self.arm_homed = True
        self.position = {"x": 0.0, "y": 300.0, "z": 0.0}

    def home_rail(self):
        self.rail_position = 0.0

    def read_rail_status(self):
        return ["E home:Yes" if self.rail_position is not None else "E home:No"]

    def read_diagnostics(self):
        return {"M2006": self.read_rail_status(), "M122": ["DEMO driver report"], "M503": ["DEMO settings"]}

    def jog_rail(self, distance):
        target = self.rail_position + distance
        if not 0 <= target <= 1000:
            raise ValueError("That move would leave the rail's 0–1000 mm travel range.")
        self.rail_position = target
        return target

    def emergency_stop(self):
        self.close()

    def record(self):
        self.count += 1
        return EncoderPosition(23000 + self.count * 40, 21000 + self.count * 60, 31000 + self.count * 20)

    def finish_teaching(self):
        self.teaching = False

    def close(self):
        self.visual_sample = None
        self.connected = self.teaching = False
        self.arm_homed = False
        self.rail_position = None
        self.port = None


class TeachApp:
    def __init__(self, root, demo=False, directory=None):
        self.root, self.demo = root, demo
        log_directory = Path(directory) / "diagnostics" if directory else Path(__file__).parent / "diagnostics"
        self.diagnostics = DiagnosticLog(log_directory)
        self.diagnostics.record("SESSION", simulated=demo)
        self.arm = DemoArm() if demo else DexArm(diagnostics=self.diagnostics)
        self.recording = Recording(directory or Path(__file__).parent / "recordings", simulated=demo)
        self.results = queue.Queue()
        self.busy = False
        self.recording_active = False
        self.playing = False
        self.step_session = None
        self.advance_down = False
        self.camera = GelsightCamera()
        self.camera_options = {}
        self.camera_choice = tk.StringVar()
        self.image_status = tk.StringVar(value="Select your GelSight camera, then connect. Enter saves a fresh image while stopped.")
        self.capture_directory = Path(directory) / "captures" if directory else Path(__file__).parent / "captures"
        self.last_move_finished = 0.
        self.generation = 0
        self.progress = queue.Queue()
        self.last_visual_refresh = 0.0
        self.closing = False
        self.enter_down = False
        self.last_capture = 0.0
        self.port = tk.StringVar()
        self.status = tk.StringVar(value="Connect your DexArm to begin.")
        self.connection = tk.StringVar(value="NOT CONNECTED")
        self.mode = tk.StringVar(value="01  /  CONNECT YOUR ARM")
        self.count = tk.StringVar(value="0 positions")
        self.saved = tk.StringVar(value="Each recorded position is automatically saved on this computer.")
        self.supported = tk.BooleanVar()
        self.path_clear = tk.BooleanVar()
        self.rail_state = tk.StringVar(value="Rail position unknown — home at right end")
        self.rail_step = tk.StringVar(value="10")
        self.arm_step = tk.StringVar(value="5")
        self.include_rail = tk.BooleanVar(value=True)
        self.auto_record = tk.BooleanVar(value=True)
        root.title("DexArm • Teach & Play" + (" [DEMO]" if demo else ""))
        root.geometry(f"{min(1180, root.winfo_screenwidth()-80)}x{min(900, root.winfo_screenheight()-80)}")
        root.minsize(640, 480)
        root.configure(bg="#edf1f6")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#edf1f6")
        style.configure("TLabel", background="#edf1f6", foreground="#19283d", font=("Segoe UI", 11))
        style.configure("TButton", font=("Segoe UI", 11), padding=(14, 9))
        style.configure("TCheckbutton", background="#edf1f6", font=("Segoe UI", 10))
        style.configure("Primary.TButton", background="#126659", foreground="white", font=("Segoe UI Semibold", 14), padding=(24, 16))
        style.map("Primary.TButton", background=[("disabled", "#c4d1ce"), ("active", "#0a5348")])
        style.configure("Treeview", font=("Consolas", 11), rowheight=32, background="white", fieldbackground="white")
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10), padding=8)
        banner = tk.Frame(root, bg="#172c43", padx=28, pady=12)
        banner.pack(fill="x")
        tk.Label(banner, text="ROTRICS  /  DEXARM", bg="#172c43", fg="#86d4c1", font=("Segoe UI Semibold", 10)).pack(anchor="w")
        tk.Label(banner, text="Teach & Play", bg="#172c43", fg="white", font=("Segoe UI Semibold", 24)).pack(anchor="w", pady=(3, 0))
        tk.Label(banner, text="Teach positions → prepare a route → Space / 0: next position → Enter: GelSight image in Play.", bg="#172c43", fg="#d3dde9", font=("Segoe UI", 11)).pack(anchor="w", pady=(3, 0))
        if demo:
            tk.Label(banner, text="DEMO — SIMULATED POSITIONS ONLY", bg="#172c43", fg="#ffce7a").pack(anchor="w")
        status_bar = ttk.Frame(root, padding=(28, 12))
        status_bar.pack(side="bottom", fill="x")
        self.stop_button = ttk.Button(status_bar, text="STOP • Power cycle required", command=self.stop)
        self.stop_button.pack(side="left", padx=(0, 16))
        ttk.Label(status_bar, textvariable=self.status, wraplength=650, font=("Segoe UI", 10)).pack(side="left", fill="x", expand=True)
        body = ttk.Frame(root, padding=(28, 18))
        body.pack(fill="both", expand=True)
        row = ttk.Frame(body)
        row.pack(fill="x")
        ttk.Label(row, text="Robot port").pack(side="left", padx=(0, 10))
        self.ports = ttk.Combobox(row, textvariable=self.port, state="readonly", width=17)
        self.ports.pack(side="left")
        self.refresh_button = ttk.Button(row, text="Refresh", command=self.refresh)
        self.refresh_button.pack(side="left", padx=8)
        self.connect_button = ttk.Button(row, text="Connect", command=self.connect)
        self.connect_button.pack(side="left")
        ttk.Label(row, textvariable=self.connection, foreground="#126659", font=("Segoe UI Semibold", 10)).pack(side="right")
        ttk.Separator(body).pack(fill="x", pady=16)
        self.tabs = ttk.Notebook(body)
        self.tabs.pack(fill="both", expand=True)
        self.teach_page = teach_tab = ScrollPage(self.tabs)
        rail_tab = ScrollPage(self.tabs)
        self.tabs.add(teach_tab, text="  Teach & Play  ")
        self.tabs.add(rail_tab, text="  Setup / Home  ")
        self.build_rail_tab(rail_tab.content)
        self.play_view = PlayView(self.tabs, self)
        self.tabs.add(self.play_view, text="  Play  ")
        self.position_view = PositionView(self.tabs, self.refresh_visual_position)
        self.tabs.add(self.position_view, text="  Position Visual  ")
        self.diagnostics_tab = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(self.diagnostics_tab, text="  Diagnostics  ")
        self.build_diagnostics_tab(self.diagnostics_tab)
        body = teach_tab.content
        ttk.Label(body, textvariable=self.mode, font=("Segoe UI Semibold", 11), foreground="#126659").pack(anchor="w")
        options = ttk.Frame(body)
        options.pack(fill="x", pady=(6, 4))
        self.start_button = ttk.Button(options, text="Start recording", command=self.start_recording)
        self.start_button.pack(side="left")
        self.include_check = ttk.Checkbutton(options, text="Include sliding rail", variable=self.include_rail, command=self.sync)
        self.include_check.pack(side="left", padx=12)
        self.auto_check = ttk.Checkbutton(options, text="Save after each button move", variable=self.auto_record)
        self.auto_check.pack(side="left")
        self.support_check = ttk.Checkbutton(body, text="I am supporting the arm and ready to guide it by hand", variable=self.supported, command=self.sync)
        self.support_check.pack(anchor="w")
        controls = ttk.Frame(body)
        controls.pack(fill="x", pady=(10, 12))
        self.teach_button = ttk.Button(controls, text="Guide arm by hand", command=self.teach)
        self.teach_button.pack(side="left")
        self.hold_button = ttk.Button(controls, text="Hold arm / use buttons", command=self.hold)
        self.hold_button.pack(side="left", padx=(8, 0))
        self.record_button = ttk.Button(controls, text="●  Record position    ↵ Enter", style="Primary.TButton", command=self.capture)
        self.record_button.pack(side="left", padx=12)
        self.finish_button = ttk.Button(controls, text="Finish & hold", command=self.finish)
        self.finish_button.pack(side="left")
        jogs = ttk.Frame(body)
        jogs.pack(fill="x", pady=(0, 5))
        ttk.Label(jogs, text="Arm step (mm)").pack(side="left")
        self.arm_step_box = ttk.Combobox(jogs, textvariable=self.arm_step, values=("1", "5", "10"), width=4, state="readonly")
        self.arm_step_box.pack(side="left", padx=8)
        self.arm_buttons = []
        for axis in "xyz":
            for direction in (-1, 1):
                button = ttk.Button(jogs, text=axis.upper() + (" −" if direction < 0 else " +"), width=4,
                                    command=lambda a=axis, d=direction: self.jog_arm(a, d))
                button.pack(side="left", padx=3)
                self.arm_buttons.append(button)
        rail_controls = ttk.Frame(body)
        rail_controls.pack(fill="x", pady=(0, 5))
        ttk.Label(rail_controls, text="Rail step (mm)").pack(side="left")
        self.teach_rail_step = ttk.Combobox(rail_controls, textvariable=self.rail_step, values=("1", "5", "10", "25"), width=4, state="readonly")
        self.teach_rail_step.pack(side="left", padx=8)
        self.teach_plus = ttk.Button(rail_controls, text="← Left (+)", command=lambda: self.jog(1))
        self.teach_plus.pack(side="left", padx=3)
        self.teach_minus = ttk.Button(rail_controls, text="Right (−) →", command=lambda: self.jog(-1))
        self.teach_minus.pack(side="left", padx=3)
        ttk.Label(rail_controls, textvariable=self.rail_state, font=("Segoe UI", 10)).pack(side="left", padx=10)
        heading = ttk.Frame(body)
        heading.pack(fill="x", pady=(0, 6))
        ttk.Label(heading, text="RECORDED POSITIONS", font=("Segoe UI Semibold", 10)).pack(side="left")
        ttk.Label(heading, textvariable=self.count).pack(side="right")
        table_frame = ttk.Frame(body)
        table_frame.pack(fill="both", expand=True)
        self.table = ttk.Treeview(table_frame, columns=("point", "x", "y", "z", "rail", "time"), show="headings", height=3)
        for col, label, width in [("point", "Point", 60), ("x", "Arm X (mm)", 120), ("y", "Arm Y (mm)", 120), ("z", "Arm Z (mm)", 120), ("rail", "Rail left of home (mm)", 180), ("time", "Captured (UTC)", 200)]:
            self.table.heading(col, text=label)
            self.table.column(col, width=width, anchor="center")
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        scrollbar.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scrollbar.set)
        footer = ttk.Frame(body)
        footer.pack(fill="x", pady=(12, 0))
        self.export_button = ttk.Button(footer, text="Save JSON copy…", command=self.export)
        self.export_button.pack(side="left")
        self.new_button = ttk.Button(footer, text="New recording", command=self.new_recording)
        self.new_button.pack(side="left", padx=8)
        self.load_button = ttk.Button(footer, text="Open recording…", command=self.load_recording)
        self.load_button.pack(side="left")
        self.play_button = ttk.Button(footer, text="Prepare step playback", command=self.play)
        self.play_button.pack(side="right")
        ttk.Label(body, text="Playback: arm first, then rail • 600 mm/min • Add intermediate points for a clear path.", font=("Segoe UI", 9)).pack(anchor="w", pady=(5, 0))
        ttk.Label(body, textvariable=self.saved, wraplength=930, font=("Segoe UI", 9), foreground="#58687b").pack(anchor="w", pady=(10, 0))
        # Prepend the hotkey tag, before button class bindings, so Enter cannot
        # invoke a focused Connect/Finish button as well as capturing a point.
        self.install_keytags(root)
        root.bind_class("CaptureKey", "<KeyPress-Return>", self.enter)
        root.bind_class("CaptureKey", "<KeyRelease-Return>", self.release_enter)
        root.bind_class("CaptureKey", "<KeyPress-KP_Enter>", self.enter)
        root.bind_class("CaptureKey", "<KeyRelease-KP_Enter>", self.release_enter)
        for key in ("space", "0", "KP_0"):
            root.bind_class("CaptureKey", f"<KeyPress-{key}>", self.advance_key)
            root.bind_class("CaptureKey", f"<KeyRelease-{key}>", self.release_advance)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        root.after(60, self.poll)

    def build_rail_tab(self, pane):
        ttk.Label(pane, text="HOME, THEN MOVE THE TRACK", font=("Segoe UI Semibold", 14)).pack(anchor="w", pady=(8, 12))
        ttk.Label(pane, text="With power off, connect the rail to the 12-pin port and place the carriage near the middle.\nHome is the right end (0 mm). Homing makes two passes toward the right; keep the full path clear.", wraplength=900).pack(anchor="w")
        self.clear_check = ttk.Checkbutton(pane, text="Rail connected; arm and full rail path are clear", variable=self.path_clear, command=self.sync)
        self.clear_check.pack(anchor="w", pady=18)
        row = ttk.Frame(pane)
        row.pack(fill="x", pady=(0, 20))
        self.home_arm_button = ttk.Button(row, text="1  Home arm", command=self.home_arm)
        self.home_arm_button.pack(side="left", padx=(0, 12))
        self.home_rail_button = ttk.Button(row, text="2  Home rail (right end)", command=self.home_rail)
        self.home_rail_button.pack(side="left")
        self.rail_status_button = ttk.Button(row, text="Check rail status (no motion)", command=self.check_rail_status)
        self.rail_status_button.pack(side="left", padx=12)
        self.confirm_home_button = ttk.Button(pane, text="Confirm carriage physically reached home…", command=self.confirm_observed_home)
        self.confirm_home_button.pack(anchor="w", pady=(0, 12))
        ttk.Label(pane, textvariable=self.rail_state, font=("Segoe UI Semibold", 17), foreground="#126659").pack(anchor="w", pady=(0, 14))
        row = ttk.Frame(pane)
        row.pack(fill="x")
        ttk.Label(row, text="Step (mm)").pack(side="left", padx=(0, 10))
        self.step_box = ttk.Combobox(row, textvariable=self.rail_step, values=("1", "5", "10", "25"), width=5, state="readonly")
        self.step_box.pack(side="left", padx=(0, 16))
        self.plus_button = ttk.Button(row, text="← Left (+)", command=lambda: self.jog(1))
        self.plus_button.pack(side="left", padx=(0, 10))
        self.minus_button = ttk.Button(row, text="Right (−) →", command=lambda: self.jog(-1))
        self.minus_button.pack(side="left")
        ttk.Label(pane, text="Jog speed: 2,000 mm/min  •  Travel: 0–1,000 mm\nRail position is estimated from completed commands, not a rail encoder.\nCombined hand guiding releases only the arm; the rail stays held.\nUse Hold arm before moving the rail. Do not slide the carriage by hand.\nIf STOP does not halt motion, cut power. Power cycle before reconnecting.", wraplength=900, font=("Segoe UI", 10)).pack(anchor="w", pady=(12, 0))

    def build_diagnostics_tab(self, pane):
        ttk.Label(pane, text="Serial replies and errors are saved locally. Refreshing does not contact the robot.",
                  wraplength=900).pack(anchor="w", pady=(0, 10))
        row = ttk.Frame(pane)
        row.pack(fill="x", pady=(0, 10))
        ttk.Button(row, text="Refresh log", command=self.refresh_diagnostics).pack(side="left")
        ttk.Button(row, text="Copy diagnostic report", command=self.copy_diagnostics).pack(side="left", padx=10)
        self.read_diagnostics_button = ttk.Button(row, text="Read robot reports (no motion)", command=self.read_robot_reports)
        self.read_diagnostics_button.pack(side="left")
        frame = ttk.Frame(pane)
        frame.pack(fill="both", expand=True)
        self.diagnostic_text = tk.Text(frame, wrap="word", height=10, font=("Consolas", 10))
        self.diagnostic_text.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.diagnostic_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.diagnostic_text.configure(yscrollcommand=scrollbar.set)
        self.refresh_diagnostics()

    def refresh_diagnostics(self):
        self.diagnostic_text.configure(state="normal")
        self.diagnostic_text.delete("1.0", "end")
        self.diagnostic_text.insert("1.0", self.diagnostics.report())
        self.diagnostic_text.configure(state="disabled")
        label = "  Diagnostics • error saved  " if self.diagnostics.last_error else "  Diagnostics  "
        self.tabs.tab(self.diagnostics_tab, text=label)

    def copy_diagnostics(self):
        self.refresh_diagnostics()
        self.root.clipboard_clear()
        self.root.clipboard_append(self.diagnostics.report())

    def read_robot_reports(self):
        if self.arm.connected and not self.busy:
            self.status.set("Reading rail status, motor-driver report and settings; no motion commands…")
            self.run(self.arm.read_diagnostics, lambda _: self.status.set("Robot reports saved. Review the M2006, M122 and M503 replies below."))

    def check_rail_status(self):
        if self.arm.connected and not self.busy:
            self.run(self.arm.read_rail_status,
                     lambda lines: self.status.set("Rail status: " + (" | ".join(lines) or "No status returned; see Diagnostics.")))

    def motion_ready(self):
        return (self.arm.connected and not self.arm.teaching and not self.busy
                and not self.playing and not self.arm.motion_fault and self.path_clear.get())

    def refresh_visual_position(self):
        if self.arm.connected and not self.busy and not self.arm.motion_fault:
            self.last_visual_refresh = time.monotonic()
            self.run(self.arm.read_visual_position, lambda _: None)

    def update_visual(self):
        self.position_view.refresh_button.configure(state="normal" if self.arm.connected and not self.busy and not self.arm.motion_fault else "disabled")
        self.position_view.update_position(getattr(self.arm, "visual_sample", None), self.arm.rail_position,
                                           self.arm.connected, self.busy)

    def confirm_observed_home(self):
        if not self.arm.rail_home_pending or self.busy:
            return
        if messagebox.askyesno("Physical home check", "Did you observe the carriage travel to the home end and back off?\n\nChoose No if it only twitched, stalled, or you did not observe it. Firmware progress messages alone are insufficient.", parent=self.root):
            self.arm.confirm_observed_rail_home()
            self.status.set("Rail home confirmed by your observation. Begin with a short test move.")
            self.refresh_diagnostics()
            self.sync()

    def home_arm(self):
        if self.motion_ready() and not self.recording_active:
            self.status.set("Homing the arm… keep clear until it finishes.")
            self.run(self.arm.home_arm, lambda _: self.status.set("Arm home completed. You can now home the sliding rail."))

    def home_rail(self):
        if self.motion_ready() and self.arm.arm_homed and not self.recording_active:
            self.status.set("Homing the rail… this can take up to 3 minutes. Keep the full track clear.")
            self.run(self.arm.home_rail, lambda _: self.status.set("Rail home confirmed at the right end (0 mm). Use Left (+) for a short test move."))

    def jog(self, direction):
        if self.motion_ready() and self.arm.arm_homed and self.arm.rail_position is not None:
            if self.recording_active and not self.recording.include_rail:
                return
            distance = direction * float(self.rail_step.get())
            self.status.set(f"Moving the rail {'left (+)' if direction > 0 else 'right (−)'} {abs(distance):g} mm…")
            self.move_and_record(lambda: self.arm.jog_rail(distance))

    def jog_arm(self, axis, direction):
        if self.motion_ready() and self.arm.arm_homed:
            distance = direction * float(self.arm_step.get())
            self.status.set(f"Moving arm {axis.upper()} {distance:+g} mm…")
            self.move_and_record(lambda: self.arm.jog_arm(axis, distance))

    def save_pose(self):
        if len(self.recording.points) >= 1000:
            raise RobotError("This recording has 1,000 points. Start a new recording.")
        encoders, cartesian, rail = self.arm.capture_pose(self.recording.include_rail)
        if not self.arm.connected:
            raise RobotError("Disconnected before capture completed. No point was saved.")
        return self.recording.append(encoders, self.arm.port, cartesian, rail)

    def move_and_record(self, move):
        save_after = self.recording_active and self.auto_record.get()
        def work():
            move()
            return self.save_pose() if save_after else None
        def done(point):
            if point:
                self.show_saved(point)
            else:
                self.status.set("Movement completed. Press Record position to save this pose.")
        self.run(work, done)

    def start_recording(self):
        if not self.motion_ready() or not self.arm.arm_homed:
            return
        include = self.include_rail.get()
        if self.recording.points and self.recording.include_rail != include:
            self.status.set("Start a New recording before changing whether the rail is included.")
            return
        self.recording.include_rail = include
        def work():
            self.arm.prepare_recording(include)
            return self.save_pose()
        def started(point):
            self.recording_active = True
            self.show_saved(point)
            self.status.set("Recording started. Use the move buttons or guide the arm; Enter saves a position.")
        self.run(work, started)

    def hold(self):
        if self.arm.teaching and not self.busy:
            self.run(self.arm.hold_arm, lambda _: self.status.set("Arm held at its current pose. You can now use the movement buttons."))

    def play(self, document=None):
        if not self.motion_ready() or not self.arm.arm_homed or self.recording_active:
            return
        document = copy.deepcopy(self.recording.document() if document is None else document)
        try:
            validate_program(document, self.demo, check_motion_limits=False)
        except RobotError as error:
            self.status.set(str(error))
            return
        if document["include_rail"] and self.arm.rail_position is None:
            self.status.set("Home the rail before playing this recording.")
            return
        self.playing = True
        self.step_session = None
        self.status.set("Repairing and checking the whole route. Preparing sends no movement…")
        def done(session):
            self.step_session = session
            self.play_view.add_program(session.document, "Prepared · press Space / 0")
            self.tabs.select(self.play_view)
            self.status.set(f"Ready: 0 / {session.total} recorded positions. Review the route, then press Space or 0 for the first position. Enter captures GelSight.")
        self.run(lambda: StepPlayback(self.arm, document, self.demo), done)

    def advance_position(self):
        if (not self.playing or self.step_session is None or self.busy or not self.arm.connected
                or self.arm.teaching or self.arm.motion_fault or not self.path_clear.get()):
            return
        session = self.step_session
        self.status.set(f"Moving to recorded position {session.completed+1} / {session.total}, including its intermediate waypoints…")
        def done(result):
            count, total = result
            self.last_move_finished = time.monotonic()
            if count == total:
                self.playing = False
                self.status.set(f"Replay finished: {total} recorded positions. Enter can capture the final GelSight image.")
            else:
                self.status.set(f"Stopped at position {count} / {total}. Enter: capture GelSight. Space or 0: next position.")
        self.run(session.advance, done)

    def finish_step_playback(self):
        if not self.busy:
            self.playing = False
            self.status.set("Step playback ended. Robot stays at its current position.")
            self.sync()

    def refresh_cameras(self):
        if self.busy:
            return
        def work():
            try:
                return camera_devices()
            except Exception as error:
                raise CaptureError(f"Could not list cameras: {error}") from error
        def done(devices):
            self.camera_options = {f"{name} (device {index})": (index, name) for index, name in devices}
            self.play_view.camera_box.configure(values=list(self.camera_options))
            matches = [label for label in self.camera_options if "gelsight" in label.lower()]
            if self.camera_choice.get() not in self.camera_options:
                self.camera_choice.set(matches[0] if len(matches) == 1 else "")
            self.image_status.set("Choose the GelSight camera and click Connect camera." if devices else "No cameras found.")
        self.run(work, done)

    def connect_camera(self):
        if self.busy:
            return
        selection = self.camera_options.get(self.camera_choice.get())
        if selection is None:
            self.image_status.set("Refresh cameras and select your GelSight camera first.")
            return
        self.run(lambda: self.camera.connect(*selection),
                 lambda name: self.image_status.set(f"Camera connected: {name}. Enter captures a fresh PNG while the robot is stopped."))

    def capture_image(self):
        if self.busy or self.arm.teaching or not self.arm.connected or self.arm.motion_fault:
            return
        if not self.camera.connected:
            self.image_status.set("Connect the selected GelSight camera before pressing Enter.")
            return
        session = self.step_session
        target = copy.deepcopy(session.last_point) if session else None
        completed = session.completed if session else None
        capture_generation = self.generation
        def work():
            try:
                position = self.arm.read_visual_position()
                return self.camera.capture(self.capture_directory,
                    {"device": "Rotrics DexArm", "simulated_robot": self.demo,
                     "completed_recorded_position": completed, "last_completed_target": target,
                     "physical_cartesian_mm": position, "estimated_rail_mm": self.arm.rail_position},
                    not_before=self.last_move_finished+.15,
                    cancelled=lambda: self.generation != capture_generation or self.closing)
            except Exception as error:
                raise CaptureError(str(error)) from error
        self.run(work, lambda path: self.image_status.set(f"Saved GelSight image: {path}"))

    def load_recording(self):
        if self.busy or self.playing or self.recording_active or self.arm.teaching:
            return
        path = filedialog.askopenfilename(parent=self.root, title="Open a teach-and-play recording",
                                          initialdir=self.recording.directory, filetypes=[("JSON recording", "*.json")])
        if not path:
            return
        try:
            if Path(path).stat().st_size > 5_000_000:
                raise RobotError("Recording exceeds the 5 MB limit.")
            document = json.loads(Path(path).read_text(encoding="utf-8"))
            if document.get("range_fit"):
                self.play_view.add_program(document, Path(path).stem)
                self.tabs.select(self.play_view)
                self.status.set("Fitted recording opened in Play, preserving its tool profile and original coordinates.")
                return
            validate_program(document, self.demo)
            loaded = Recording(self.recording.directory, self.demo, document["include_rail"])
            # Normalize display-only fields; never execute commands in the file.
            loaded.points = []
            for index, point in enumerate(document["points"], 1):
                loaded.points.append({**point, "index": index, "captured_at": str(point.get("captured_at", ""))})
            self.recording = loaded
            self.include_rail.set(loaded.include_rail)
            self.table.delete(*self.table.get_children())
            for point in loaded.points:
                self.insert_point(point)
            self.count.set(f"{len(loaded.points)} positions")
            self.saved.set(f"Opened: {path}. Edits will save to a new recording.")
            self.status.set("Recording opened. Home as needed, clear the path, then prepare step playback.")
            self.sync()
        except (OSError, ValueError, RobotError) as error:
            self.status.set(f"Could not open recording: {error}")

    def stop(self):
        # Independent of the serial worker, so Stop remains available during homing.
        # Also cancel scheduled startup before the serial connection exists.
        self.generation += 1
        self.startup_pending = False
        self.recording_active = False
        self.playing = False
        self.step_session = None
        if self.arm.connected:
            self.arm.emergency_stop()
            self.status.set("Stop sent; disconnected. If motion continues, cut power. Power cycle before reconnecting.")
        else:
            self.status.set("Pending run cancelled. No motion sent.")
        self.supported.set(False)
        self.path_clear.set(False)
        self.sync()

    def sync(self):
        self.update_visual()
        self.play_view.sync()
        active = self.arm.connected and self.arm.teaching
        def enable(widget, value):
            widget.configure(state="normal" if value else "disabled")
        enable(self.connect_button, not self.busy and not self.playing)
        self.connect_button.configure(text="Disconnect" if self.arm.connected else "Connect")
        self.ports.configure(state="readonly" if not self.busy and not self.arm.connected else "disabled")
        enable(self.refresh_button, not self.busy and not self.arm.connected)
        enable(self.support_check, not self.busy and not self.playing and not active)
        enable(self.teach_button, self.arm.connected and not self.playing and not active and not self.busy and not self.arm.motion_fault and self.supported.get())
        enable(self.hold_button, active and not self.busy)
        enable(self.record_button, self.arm.connected and self.recording_active and not self.busy and not self.arm.motion_fault)
        enable(self.finish_button, self.recording_active and not self.busy)
        enable(self.export_button, bool(self.recording.points) and not self.busy)
        enable(self.new_button, not self.busy and not self.playing and not self.recording_active and not active)
        enable(self.load_button, not self.busy and not self.playing and not self.recording_active and not active)
        enable(self.include_check, not self.busy and not self.recording_active and not self.recording.points)
        enable(self.auto_check, not self.busy)
        ready = self.motion_ready()
        enable(self.start_button, ready and self.arm.arm_homed and not self.recording_active and
               (not self.include_rail.get() or self.arm.rail_position is not None))
        enable(self.play_button, ready and self.arm.arm_homed and not self.recording_active and bool(self.recording.points) and
               (not self.recording.include_rail or self.arm.rail_position is not None))
        for button in self.arm_buttons:
            enable(button, ready and self.arm.arm_homed)
        self.arm_step_box.configure(state="readonly" if not self.busy else "disabled")
        self.teach_rail_step.configure(state="readonly" if not self.busy else "disabled")
        enable(self.clear_check, not self.busy)
        enable(self.home_arm_button, ready and not self.recording_active)
        enable(self.home_rail_button, ready and self.arm.arm_homed and not self.recording_active)
        enable(self.confirm_home_button, self.arm.connected and self.arm.rail_home_pending and not self.busy)
        enable(self.rail_status_button, self.arm.connected and not self.busy)
        enable(self.read_diagnostics_button, self.arm.connected and not self.busy)
        rail_ready = ready and self.arm.arm_homed and self.arm.rail_position is not None and (not self.recording_active or self.recording.include_rail)
        enable(self.minus_button, rail_ready and self.arm.rail_position > 0)
        enable(self.plus_button, rail_ready and self.arm.rail_position < 1000)
        enable(self.teach_minus, rail_ready and self.arm.rail_position > 0)
        enable(self.teach_plus, rail_ready and self.arm.rail_position < 1000)
        self.step_box.configure(state="readonly" if not self.busy else "disabled")
        enable(self.stop_button, self.arm.connected or self.busy or getattr(self, "startup_pending", False))
        self.rail_state.set("Rail homing sequence finished — confirm physical home" if self.arm.rail_home_pending else
                            f"Rail ≈ {self.arm.rail_position:g} mm left of home (right end)" if self.arm.rail_position is not None else "Rail position unknown — home at right end")
        self.connection.set(("DEMO" if self.demo else f"VERIFIED • {self.arm.port}") if self.arm.connected else "NOT CONNECTED")
        self.mode.set("REPLAYING" if self.playing else "HAND GUIDING — support the arm; hold before rail movement" if active else
                      "RECORDING — Enter saves arm + rail" if self.recording_active and self.recording.include_rail else
                      "RECORDING — arm only" if self.recording_active else
                      "READY — home in Setup, then Start recording" if self.arm.connected else "01 / CONNECT YOUR ARM")

    def refresh(self):
        ports = ["DEMO"] if self.demo else [p.device for p in available_ports()]
        self.ports.configure(values=ports)
        if self.port.get() not in ports:
            self.port.set(ports[0] if ports else "")
        if not ports:
            self.status.set("No STM USB port found. Power on the DexArm, connect its USB data cable, then click Refresh.")
        self.sync()

    def run(self, work, done):
        if self.busy:
            return
        self.busy = True
        generation = self.generation
        self.sync()
        def worker():
            try:
                self.results.put((generation, done, work(), None))
            except Exception as error:
                self.results.put((generation, done, None, error))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        while not self.progress.empty():
            index, total = self.progress.get_nowait()
            if self.playing:
                self.status.set(f"Replaying: {index} of {total} positions completed.")
        try:
            generation, done, result, error = self.results.get_nowait()
        except queue.Empty:
            pass
        else:
            self.busy = False
            if generation != self.generation:
                if error:
                    self.diagnostics.record("ERROR", operation="cancelled action", message=str(error))
            elif error:
                if not isinstance(error, CaptureError):
                    self.playing = False
                    self.step_session = None
                else:
                    self.image_status.set(f"Capture error: {error}")
                if not self.arm.connected or self.arm.motion_fault or isinstance(error, OSError):
                    self.recording_active = False
                pending_home = isinstance(error, HomeConfirmationRequired)
                self.diagnostics.record("NOTICE" if pending_home else "ERROR", operation="app", message=str(error))
                self.status.set(str(error) if pending_home else f"Could not complete action: {error}")
                if not self.arm.connected:
                    self.supported.set(False)
                    self.path_clear.set(False)
            else:
                done(result)
            self.refresh_diagnostics()
            self.sync()
        if self.closing and not self.busy:
            self.camera.stop_event.set()
            self.arm.close()
            self.root.destroy()
            return
        if not self.closing and self.tabs.select() == str(self.position_view):
            self.update_visual()
            if self.position_view.auto.get() and time.monotonic() - self.last_visual_refresh >= 1.5:
                self.refresh_visual_position()
        self.root.after(60, self.poll)

    def connect(self):
        if self.busy:
            return
        if self.arm.connected:
            self.recording_active = False
            self.arm.close()
            self.supported.set(False)
            self.path_clear.set(False)
            self.status.set("Disconnected. Motors are not re-enabled by disconnecting; support the arm.")
            self.sync()
        elif self.port.get():
            port = self.port.get()
            self.status.set("Verifying a reply from the DexArm…")
            self.run(lambda: self.arm.connect(port), lambda _: self.status.set("Robot verified. Home in Setup, then start Teach & Play."))

    def teach(self):
        if not self.arm.connected or not self.supported.get() or self.busy or self.playing or self.arm.motion_fault:
            return
        preserve = self.include_rail.get()
        if preserve and (not self.arm.arm_homed or self.arm.rail_position is None):
            self.status.set("Home the arm and rail in Setup first, or uncheck Include sliding rail for arm-only teaching.")
            return
        if self.recording.points and self.recording.include_rail != preserve:
            self.status.set("Start a New recording before changing whether the rail is included.")
            return
        self.recording.include_rail = preserve
        def ready(_):
            self.recording_active = True
            self.status.set("Free movement enabled. Gently guide the arm, pause, and press Enter for each position. Do not force a locked joint.")
            self.record_button.focus_set()
        self.run(lambda: self.arm.start_teaching(preserve_rail=preserve), ready)

    def enter(self, event):
        if isinstance(event.widget, (ttk.Entry, ttk.Combobox, tk.Entry, tk.Text, ttk.Spinbox, tk.Spinbox)):
            return
        if getattr(event, "state", 0) & (0x4 | 0x8 | 0x20000):
            return
        if self.playing or self.tabs.select() == str(self.play_view):
            if not self.enter_down:
                self.enter_down = True
                self.capture_image()
            return "break"
        if self.recording_active:
            if not self.enter_down:
                self.enter_down = True
                self.capture()
            return "break"

    def release_enter(self, event=None):
        self.enter_down = False

    def install_keytags(self, widget):
        if "CaptureKey" not in widget.bindtags():
            widget.bindtags(("CaptureKey", *widget.bindtags()))
        for child in widget.winfo_children():
            self.install_keytags(child)

    def advance_key(self, event):
        if isinstance(event.widget, (ttk.Entry, ttk.Combobox, tk.Entry, tk.Text, ttk.Spinbox, tk.Spinbox)):
            return
        if getattr(event, "state", 0) & (0x4 | 0x8 | 0x20000):
            return
        if self.playing or self.tabs.select() == str(self.play_view):
            if not self.advance_down:
                self.advance_down = True
                self.advance_position()
            return "break"

    def release_advance(self, event=None):
        self.advance_down = False

    def capture(self):
        if not self.recording_active or self.busy or time.monotonic() - self.last_capture < 0.35:
            return
        self.last_capture = time.monotonic()
        self.run(self.save_pose, self.show_saved)

    def insert_point(self, point):
        position = point["cartesian"]
        rail = point.get("rail_mm")
        iid = self.table.insert("", "end", values=(point["index"], *(f"{position[a]:.2f}" for a in "xyz"),
                                                   "—" if rail is None else f"{rail:.2f}", point["captured_at"][11:23]))
        self.table.see(iid)
        self.table.selection_set(iid)

    def show_saved(self, point):
        self.insert_point(point)
        self.count.set(f"{len(self.recording.points)} positions")
        self.status.set(f"Position {point['index']} saved. Move to the next point and press Enter.")
        self.saved.set(f"Autosaved: {self.recording.path}")

    def finish(self):
        if self.busy:
            return
        def done(_=None):
            self.recording_active = False
            self.supported.set(False)
            self.status.set("Recording finished and arm held. Prepare step playback; Space / 0 advances each position.")
            self.sync()
        if self.arm.teaching:
            self.run(self.arm.hold_arm, done)
        else:
            done()

    def new_recording(self):
        if self.busy or self.recording_active or self.arm.teaching:
            return
        self.recording = Recording(self.recording.directory, simulated=self.demo, include_rail=self.include_rail.get())
        for iid in self.table.get_children():
            self.table.delete(iid)
        self.count.set("0 positions")
        self.saved.set("New recording. Earlier sessions remain in the recordings folder.")
        self.sync()

    def export(self):
        path = filedialog.asksaveasfilename(parent=self.root, title="Save recording copy", defaultextension=".json", filetypes=[("JSON recording", "*.json")], initialfile=self.recording.path.name)
        if path:
            try:
                self.recording.export(path)
                self.saved.set(f"Copy saved: {path}")
            except OSError as error:
                messagebox.showerror("Save failed", str(error), parent=self.root)

    def close(self):
        if self.busy and self.arm.connected:
            self.stop()
        self.closing = True
        self.status.set("Closing after the current serial request finishes…")


def main():
    parser = argparse.ArgumentParser(description="DexArm arm and rail Teach & Play")
    parser.add_argument("--demo", action="store_true", help="Simulated UI; no hardware commands")
    parser.add_argument("--home-and-play", metavar="JSON", help="Explicitly home then prepare this recording; Space / 0 advances each position")
    parser.add_argument("--port", help="Serial port for the explicit home-and-play run")
    parser.add_argument("--path-clear", action="store_true", help="Operator has confirmed the full arm sweep and rail path are clear")
    args = parser.parse_args()
    if args.home_and_play and (not args.port or not args.path_clear):
        parser.error("--home-and-play requires --port and explicit --path-clear")
    root = tk.Tk()
    app = TeachApp(root, demo=args.demo)
    if args.home_and_play:
        from startup_run import home_and_play
        home_and_play(app, json.loads(Path(args.home_and_play).read_text(encoding="utf-8")), args.port)
    root.mainloop()


if __name__ == "__main__":
    main()
