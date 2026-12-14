"""Saved recording tabs and explicit home/select/run workflow."""
import copy
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from dexarm import RobotError
from playback import validate_program
from scroll_page import ScrollPage
from recording import Recording
from workspace_limits import plan_program


class PlayView(ScrollPage):
    def __init__(self, parent, app):
        super().__init__(parent, padding=12)
        self.app = app
        self.programs = {}
        row = ttk.Frame(self.content)
        row.pack(fill="x", pady=(0, 8))
        self.open_button = ttk.Button(row, text="Open saved recording…", command=self.open_recording)
        self.open_button.pack(side="left")
        self.current_button = ttk.Button(row, text="Use current recording", command=self.use_current)
        self.current_button.pack(side="left", padx=8)
        self.close_button = ttk.Button(row, text="Close recording tab", command=self.close_tab)
        self.close_button.pack(side="left")
        row = ttk.Frame(self.content)
        row.pack(fill="x", pady=(0, 8))
        self.fit_button = ttk.Button(row, text="Fit positions & plan route", command=self.fit_positions)
        self.fit_button.pack(side="left")
        self.save_button = ttk.Button(row, text="Save recording copy…", command=self.save_copy)
        self.save_button.pack(side="left", padx=8)
        ttk.Label(self.content, text="Fit makes a review copy: Z −127…167 mm; nearest XY and checked intermediate moves.\nTransit moves may extend the arm to 300 mm radius. Review the route and clear the full sweep; Rotary tool profile (109.5 mm).",
                  wraplength=980, font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 8))
        self.clear_check = ttk.Checkbutton(self.content, text="Arm and full rail path are clear for homing and the selected moves",
                                           variable=app.path_clear, command=app.sync)
        self.clear_check.pack(anchor="w", pady=(0, 8))
        row = ttk.Frame(self.content)
        row.pack(fill="x", pady=(0, 8))
        self.home_button = ttk.Button(row, text="1  Home for this recording", command=self.home)
        self.home_button.pack(side="left")
        self.confirm_button = ttk.Button(row, text="Confirm physical rail home…", command=app.confirm_observed_home)
        self.confirm_button.pack(side="left", padx=8)
        self.readiness = tk.StringVar()
        ttk.Label(self.content, textvariable=self.readiness, wraplength=980).pack(anchor="w", pady=(0, 8))
        row = ttk.Frame(self.content)
        row.pack(fill="x", pady=(0, 8))
        self.next_button = ttk.Button(row, text="Next position · Space / 0", command=app.advance_position)
        self.next_button.pack(side="left")
        self.capture_button = ttk.Button(row, text="Capture GelSight · Enter", command=app.capture_image)
        self.capture_button.pack(side="left", padx=8)
        self.end_button = ttk.Button(row, text="End step playback", command=app.finish_step_playback)
        self.end_button.pack(side="left")
        row = ttk.Frame(self.content)
        row.pack(fill="x", pady=(0, 8))
        self.camera_box = ttk.Combobox(row, textvariable=app.camera_choice, state="readonly", width=35)
        self.camera_box.pack(side="left")
        self.camera_refresh = ttk.Button(row, text="Refresh cameras", command=app.refresh_cameras)
        self.camera_refresh.pack(side="left", padx=8)
        self.camera_connect = ttk.Button(row, text="Connect camera", command=app.connect_camera)
        self.camera_connect.pack(side="left")
        ttk.Label(self.content, textvariable=app.image_status, wraplength=980).pack(anchor="w", pady=(0, 8))
        self.tabs = ttk.Notebook(self.content)
        self.tabs.pack(fill="both", expand=True)
        self.tabs.bind("<<NotebookTabChanged>>", lambda _: app.sync())
        self.empty = ttk.Frame(self.tabs, padding=25)
        ttk.Label(self.empty, text="Open a saved JSON recording, or use the current recording.\nEach program gets its own tab; opening a tab does not move the robot.", wraplength=850).pack(anchor="w")
        self.tabs.add(self.empty, text="No recording open")
        row = ttk.Frame(self.content)
        row.pack(fill="x", pady=(10, 0))
        self.all_button = ttk.Button(row, text="Select all rows", command=self.select_all)
        self.all_button.pack(side="left")
        self.run_selected = ttk.Button(row, text="2  Prepare selected positions", command=lambda: self.run(True))
        self.run_selected.pack(side="right")
        self.run_all = ttk.Button(row, text="Prepare whole recording", command=lambda: self.run(False))
        self.run_all.pack(side="right", padx=8)
        ttk.Label(self.content, text="Prepare repairs the selected targets and checks a route from the current arm pose; it sends no movement.\nSpace or 0 runs one recorded position including its transit waypoints, then waits. Enter captures GelSight while stopped.",
                  wraplength=980, font=("Segoe UI", 9)).pack(anchor="w", pady=(8, 0))

    def active(self):
        return self.programs.get(self.tabs.select())

    def editable(self):
        return not self.app.busy and not self.app.playing and not self.app.recording_active and not self.app.arm.teaching

    def add_program(self, document, title):
        # Hand-taught files may be outside powered limits. Allow inspection and
        # fitting, but normal playback still performs strict movement validation.
        validate_program(document, self.app.demo, check_motion_limits=False)
        snapshot = copy.deepcopy(document)
        frame = ttk.Frame(self.tabs, padding=8)
        tree = ttk.Treeview(frame, columns=("point", "x", "y", "z", "rail", "original"), show="headings", selectmode="extended", height=6)
        for key, label in (("point", "Recorded point"), ("x", "Arm X (mm)"), ("y", "Arm Y (mm)"),
                           ("z", "Arm Z (mm)"), ("rail", "Rail left of home (mm)"), ("original", "Original XYZ if adjusted")):
            tree.heading(key, text=label)
            tree.column(key, width=170, anchor="center")
        tree.column("original", width=250)
        tree.tag_configure("adjusted", background="#fff0c2")
        tree.tag_configure("transit", background="#e0edf9")
        tree.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        scroll.pack(side="right", fill="y")
        tree.configure(yscrollcommand=scroll.set)
        for index, point in enumerate(snapshot["points"]):
            pos, rail = point["cartesian"], point.get("rail_mm")
            original = point.get("original_cartesian")
            original_text = ""
            if isinstance(original, dict):
                original_text = ", ".join(str(original.get(a, "?")) for a in "xyz")
            if "original_rail_mm" in point:
                original_text += f"; rail {point['original_rail_mm']}"
            label = f"Transit → {point.get('before_recorded_point')}" if point.get("transit_waypoint") else point.get("recorded_point", index+1)
            tree.insert("", "end", iid=str(index), values=(label, *(f"{pos[a]:.2f}" for a in "xyz"),
                                                            "—" if rail is None else f"{rail:.2f}", original_text),
                        tags=("transit",) if point.get("transit_waypoint") else (("adjusted",) if original or "original_rail_mm" in point else ()))
        tree.bind("<<TreeviewSelect>>", lambda _: self.app.sync())
        if str(self.empty) in self.tabs.tabs():
            self.tabs.forget(self.empty)
        self.programs[str(frame)] = (snapshot, tree)
        self.tabs.add(frame, text=title)
        self.tabs.select(frame)
        self.app.install_keytags(frame)
        self.app.sync()

    def fit_positions(self):
        if not self.editable() or not self.active():
            return
        try:
            document = plan_program(self.active()[0], self.app.demo)
            title = self.tabs.tab(self.tabs.select(), "text")
            self.app.path_clear.set(False)
            self.add_program(document, "Planned · " + title.removeprefix("Planned · "))
            count = len(document["range_fit"]["changes"])
            blocked = document["range_fit"]["transitions_needing_waypoints"]
            detail = (f" Straight moves to positions {', '.join(map(str, blocked))} need intermediate waypoints."
                      if blocked else " Review highlighted rows and the physical path before running.")
            added = document["range_fit"]["transit_waypoints"]
            self.app.status.set(f"Adjusted {count} positions; added {added} transit waypoints in a new tab.{detail} No movement sent.")
        except RobotError as error:
            self.app.status.set(str(error))

    def save_copy(self):
        if not self.editable() or not self.active():
            return
        name = filedialog.asksaveasfilename(parent=self.app.root, title="Save recording copy",
                                           initialdir=self.app.recording.directory, defaultextension=".json",
                                           filetypes=[("JSON recording", "*.json")])
        if name:
            try:
                Recording.write(name, self.active()[0])
                self.app.status.set(f"Saved recording copy: {name}")
            except OSError as error:
                self.app.status.set(f"Could not save copy: {error}")

    def use_current(self):
        if not self.editable():
            return
        try:
            self.add_program(self.app.recording.document(), "Current · " + self.app.recording.path.stem)
        except RobotError as error:
            self.app.status.set(str(error))

    def open_recording(self):
        if not self.editable():
            return
        name = filedialog.askopenfilename(parent=self.app.root, title="Open recording in a Play tab",
                                          initialdir=self.app.recording.directory, filetypes=[("JSON recording", "*.json")])
        if not name:
            return
        try:
            path = Path(name)
            if path.stat().st_size > 5_000_000:
                raise RobotError("Recording exceeds the 5 MB limit.")
            self.add_program(json.loads(path.read_text(encoding="utf-8")), path.stem)
        except (OSError, ValueError, RobotError) as error:
            self.app.status.set(f"Could not open recording: {error}")

    def close_tab(self):
        if not self.editable() or not self.active():
            return
        tab = self.tabs.select()
        self.programs.pop(tab)
        widget = self.nametowidget(tab)
        self.tabs.forget(tab)
        widget.destroy()
        if not self.programs:
            self.tabs.add(self.empty, text="No recording open")
        self.app.sync()

    def select_all(self):
        if self.editable() and self.active():
            tree = self.active()[1]
            tree.selection_set(tree.get_children())
            self.app.sync()

    def selected_document(self, selected_only):
        active = self.active()
        if not active:
            raise RobotError("Open a recording first.")
        document, tree = active
        result = copy.deepcopy(document)
        if selected_only:
            rows = sorted(map(int, tree.selection()))
            if not rows:
                raise RobotError("Select at least one recorded position.")
            result["points"] = [result["points"][i] for i in rows]
        validate_program(result, self.app.demo, check_motion_limits=False)
        return result

    def home(self):
        if not self.editable() or not self.app.motion_ready() or not self.active():
            return
        document = self.active()[0]
        def work():
            self.app.arm.home_arm()
            if document["include_rail"]:
                self.app.arm.home_rail()
        self.app.status.set("Homing for the active recording. Keep the full path clear.")
        self.app.run(work, lambda _: self.app.status.set("Home completed. Select positions, then Prepare selected positions; Space / 0 advances."))

    def run(self, selected_only):
        if not self.editable():
            return
        try:
            self.app.play(document=self.selected_document(selected_only))
        except RobotError as error:
            self.app.status.set(str(error))

    def sync(self):
        active = self.active()
        editable = self.editable()
        app = self.app
        self.camera_box.configure(state="disabled" if app.busy else "readonly")
        ready = bool(active) and app.motion_ready() and app.arm.arm_homed and (
            not active[0]["include_rail"] or app.arm.rail_position is not None)
        states = ((self.open_button, editable), (self.current_button, editable and bool(app.recording.points)),
                  (self.next_button, app.playing and app.step_session is not None and not app.busy and app.path_clear.get() and app.arm.connected and not app.arm.motion_fault),
                  (self.capture_button, not app.busy and app.arm.connected and not app.arm.teaching and not app.arm.motion_fault and app.camera.connected),
                  (self.end_button, app.playing and not app.busy),
                  (self.camera_refresh, not app.busy), (self.camera_connect, not app.busy),
                  (self.fit_button, editable and bool(active)), (self.save_button, editable and bool(active)),
                  (self.close_button, editable and bool(active)), (self.clear_check, not app.busy),
                  (self.home_button, editable and bool(active) and app.motion_ready()),
                  (self.confirm_button, app.arm.connected and app.arm.rail_home_pending and not app.busy),
                  (self.all_button, editable and bool(active)), (self.run_all, editable and ready),
                  (self.run_selected, editable and ready and bool(active[1].selection())))
        for widget, enabled in states:
            widget.configure(state="normal" if enabled else "disabled")
        if not active:
            message = "Open a recording to begin."
        elif app.playing:
            session = app.step_session
            message = (f"{session.completed} / {session.total} recorded positions complete. " if session else "Preparing route. ")
            message += "Moving…" if app.busy else "Waiting for Space / 0. Enter captures GelSight; it never advances the robot."
        elif app.arm.motion_fault:
            message = app.arm.motion_fault
        elif ready:
            message = f"Ready • {len(active[1].selection())} selected / {len(active[0]['points'])} recorded positions."
        else:
            message = "Finish teaching, connect and clear the path, then home before running this recording."
        if active and isinstance(active[0].get("range_fit"), dict):
            blocked = active[0]["range_fit"].get("transitions_needing_waypoints", [])
            if blocked:
                if ready and not app.playing:
                    message = "Whole recording needs intermediate waypoints."
                message += " Add waypoints before positions " + ", ".join(map(str, blocked)) + ". Selected paths are checked again before motion."
        self.readiness.set(message)
