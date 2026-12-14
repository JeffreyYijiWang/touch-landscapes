# DexArm Teach & Play

A local desktop controller and recorder for the Rotrics DexArm and sliding rail.
Move with arm/rail buttons or hand-guide the arm, save both positions, and replay
the program one recorded position per keypress. Every recorded point is saved immediately to a local JSON file.
The **Setup / Home** tab establishes the arm and rail reference before movement.

## Run on Windows

Requires Python 3.10 or newer with Tkinter (included in the usual Windows installer).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

After setup, double-click **Launch Teach and Learn.cmd**.
On macOS/Linux use `python3`, `.venv/bin/python`, and install Tkinter if your Python distribution omits it.

## Record and replay a sequence

1. Power on the DexArm and connect its USB data cable to the computer.
2. Disconnect the arm from Rotrics Studio and any other serial-control application.
   Only one application can own the port at a time.
3. Click **Refresh**, choose the STM USB port, and click **Connect**.
   The app verifies the firmware's identity before enabling controls.
4. In **Setup / Home**, confirm the full path is clear, then **Home arm** and **Home rail**.
   If your firmware returns no home status, confirm physical home only after observing
   the carriage actually reach the home end and back off.
5. Return to **Teach & Play**. Leave **Include sliding rail** checked and click
   **Start recording**. This holds the motors and saves the initial position without moving.
6. Use **X− / X+ / Y− / Y+ / Z− / Z+** for 1, 5, or 10 mm arm steps, and **Left (+) / Right (−)**
   for 1, 5, 10, or 25 mm rail steps. **Save after each button move** is enabled by default.
   Turn it off to choose waypoints yourself with **Record position** or **Enter**.
7. To hand-guide, support the arm, check the support box, and click **Guide arm by hand**.
   Combined teaching uses `M18 X Y Z`: the arm is released while the rail stays energized.
   Do not slide the rail by hand. Pause and press Enter to save a pose, then choose
   **Hold arm / use buttons** before moving the rail. Holding uses `M17` to synchronize
   the planner from physical arm sensors, and checks that the rail coordinate is unchanged.
8. **Finish & hold** ends recording and holds the arm at its current pose. With the path
   clear, **Prepare step playback** repairs and checks the full routine without moving.
   Review the prepared tab, then press **Space** or **0** for each recorded position.
   One press executes that target's intermediate arm moves and rail move at 600 mm/min,
   then waits for another press. It does not reproduce hand speed,
   detect obstacles, or interpolate arm and rail simultaneously.
9. **Save JSON copy…** exports a copy. **Open recording…** loads a saved program without
   moving the robot. Edits autosave to a new file. **New recording** preserves older files.

In Teach & Play, Enter records a pose during teaching. In Play, Enter captures a
GelSight image and never advances the robot. Shortcuts ignore text/step selectors,
modified keys, held-key repeats, and presses during movement or capture; presses
are never queued for later movement. The app must have keyboard focus.
For arm-only hand guiding, uncheck **Include sliding rail** before starting a new recording.
That mode uses `M18`, clears the rail reference and requires homing the rail again later.
The app's Cartesian movement envelope is X −300…300, Y 100…400, Z −127…167 mm; it is a
software limit, not a guarantee that every pose or intervening path is reachable.
The arm's sensor position is checked after each arm move; an error over 2 mm stops playback.
Recording and holding accept valid finite physical sensor readings independently
of that movement envelope. Preparation repairs out-of-range finite coordinates
and rail targets in a review copy, preserves originals, and plans every connecting
segment from the current measured pose. Missing/nonfinite values, unknown units,
wrong device/profile, and unverified home are rejected rather than guessed.
A local validation error leaves the recording session active so you can correct
the position and capture again. Serial faults and failed disk writes still stop capture.

## Play tab — saved programs and selected positions

Open **Play**, then **Open saved recording…** or **Use current recording** after
finishing teaching. Each recording opens in its own tab with a snapshot of its
positions; switching tabs never moves the robot or replaces the teaching recording.
Closing a recording tab does not delete its saved file.

Confirm the full path is clear and click **1 Home for this recording**. It homes
the arm, then the rail for a combined recording. If the firmware returns only an
acknowledgement, use **Confirm physical rail home…** only after observing the rail
reach the right-hand home and back off. Homing does not automatically start replay.

Ctrl/Shift-click recorded target rows, or **Select all rows**, then **2 Prepare selected positions**.
Alternatively choose **Prepare whole recording**. Preparation replaces old transit
rows with a freshly checked route in recorded order. It sends no movement. Each
Space/0 press (including numeric keypad 0) moves to one recorded target, through
its generated transit rows, then waits. **Next position** is the equivalent button.
Changing visible tabs or selections cannot redirect the prepared snapshot.
**End step playback** leaves the arm held at rest. The main STOP interrupts motion;
a fresh connection/home is then needed. The explicit `--home-and-play` launch option
also waits for Space/0 after homing and preparation; it never auto-advances targets.

## GelSight image capture

In Play, click **Refresh cameras**, explicitly select the GelSight USB camera,
then **Connect camera**. Close other programs that own the camera first. If its
name is ambiguous, select the correct device; the app does not automatically pick
the integrated webcam. The camera uses its available default resolution, reported
in each saved manifest. Camera controls do not move the robot.

While the connected arm is stopped, press **Enter** (or **Capture GelSight**) to
save a fresh frame acquired after the request. This does not advance playback.
The app waits for motion completion and a short settling interval, rejects stale
or disconnected camera frames, and keeps the current step on capture failure.
Files are saved under `captures/` as a PNG plus JSON containing physical XYZ,
estimated rail position, last completed recorded target, camera name, resolution,
and timestamps. These are raw camera images, not reconstructed depth maps.
Nothing is uploaded. Captures and recordings are excluded from Git.

## Position Visual tab

The **Position Visual** tab shows the carriage on a 0–1,000 mm rail, with home on
the right and positive movement to the left. Separate top and side views show the
tool tip relative to the arm base, including XYZ, horizontal reach and sample age.
The blue reach line is schematic, not a model of the arm's individual joints.

**Read position (no motion)** reads physical coordinates with `M895`. Auto refresh
runs about every 1.5 seconds while the tab is visible and the serial worker is idle;
it waits during movement and playback. It does not send motion or homing commands.
Rail position remains an estimate from completed moves. Unknown positions are
shown as unknown, and disconnected sensor samples are cleared. During movement,
the view labels the last available samples rather than animating assumed motion.
The arm and rail views use separate scales and do not assume how the arm is mounted
relative to the rail. Physical readings outside the motion envelope can be displayed
without changing the permitted movement limits.

## Home and move the sliding rail

For this installation, **home is the rightmost position (0 mm)**. **Left (+)**
increases the rail coordinate as the carriage moves left; **Right (−)** decreases
it toward home. Recorded rail values are millimetres left of the right-hand home.

Use Rotrics firmware 2.2.2 or later. With power off, connect the rail to the arm's
12-pin port and follow Rotrics' rail setup instructions, including positioning the
carriage near the middle before initial power-on. Connect the arm's USB data cable
to the computer; the rail uses that same connection and does not get a separate COM port.

1. Connect and verify the robot in the app, then open **Setup / Home**.
2. Finish any recording. Check that the arm and the full rail path are clear, then
   check the readiness box. Homing physically moves the robot.
3. Click **1 Home arm**. The app sends `M1112` and waits for motion completion (`M400`).
4. Click **2 Home rail**. The app sends `M2005 X30 Y10 Z60 E60` (Rotrics' documented
   defaults), waits up to three minutes for its acknowledgement, then waits for
   queued motion with `M400`, then checks the home status with `M2006`.
   A positive `E home:Yes` report enables jogs.
   The firmware performs two homing passes and backs away from the home end.
   Some V2.2.5 builds acknowledge `M2006` without returning a status. After a complete
   homing progress trace, these require **Confirm carriage physically reached home…**.
   Confirm only if you actually observed it reach the home end and back off. A twitch
   near the middle is a failed home; do not confirm it or attempt jogs.
5. Choose 1, 5, 10, or 25 mm and click **Left (+)** or **Right (−)**. Each move uses an
   absolute E-axis target at 2,000 mm/min and waits for completion. Targets outside
   0–1,000 mm are rejected. Start with a short positive move after homing.

**Check rail status (no motion)** sends only `M2006`. It does not initialize the rail,
set its position, or clear a motion lock. Jogging uses `G90`, `M82`, then
`G1 E<absolute target> F2000`, as described in Rotrics' sliding rail guide, followed
by `M400`. The guide's `G92 X0 Y0 Z0 E0` is for changing the drawing origin; it is
not a substitute for physically homing the rail and is not sent by this app.

Before each rail home or jog, the app disables idle motor release with `M84 S0`,
applies `M204 R40` and `M205 E5`, and verifies
them with `M503`. These use Rotrics' published E-only acceleration and jerk defaults
(40 mm/s² and 5 mm/s), preserving arm acceleration P/T and XYZ jerk. Marlin uses
the **retract** acceleration for E-only moves, so reducing arm/travel acceleration
alone does not slow the rail's acceleration. These settings are changed in RAM;
the app does not save them to EEPROM. Each jog explicitly sets millimetres (`G21`)
and the rail feedrate (`F2000`) instead of inheriting an earlier arm move's speed.

The displayed rail position is an estimate from completed commands, not an encoder
measurement. Releasing all motors, disconnecting, or stopping invalidates the home state.
Combined hand guiding releases only XYZ and preserves the rail reference. Powered
movement is disabled until the arm is held again. Motors stay energized while idle;
power off after use. No motor settings are saved to EEPROM.
Connecting alone does not home or move anything. Use the rail tab only with the rail
attached; it uses the E axis that other accessories may otherwise use.

**STOP** sends `M112` without waiting for the active request and disconnects. Power
cycle the robot before reconnecting. It is a best-effort software stop: if motion
continues, cut robot power. Closing the app during an active command also requests
this stop. A motion error or timeout attempts the same stop and invalidates position.
If homing and `M400` finish but `M2006` cannot confirm home, the app instead locks
motor actions and preserves the USB connection for diagnostics. It does not retry
homing or issue a firmware-halting emergency stop just because the status is missing.
Check the setup, power cycle and reconnect before attempting homing again.

Recordings contain physical arm coordinates, three arm encoder readings, and an
optional estimated rail position. Rotary-tool, gripper and pump state are not recorded.
Playback is sequential and runs once; the emergency Stop remains available throughout.

## Saved data

Files live in `recordings/teach-<timestamp>.json` beside the app and are excluded
from Git. Schema version 2 records contain timestamps, source port, encoder ticks
(`M893`), sensor-derived Cartesian coordinates in mm (`M895`), and `rail_mm` when
rail capture is enabled. `M114` checks the commanded rail reference and detects
stale/shifted arm coordinates before movement; it is never used to capture a
hand-guided arm position. The saved `M894` string is retained
as a reference but is never executed during playback: bounded `G1` commands are
generated from validated numeric values. Entire programs are checked before motion.
Legacy encoder-only files cannot replay in this version; record new Cartesian points.
Demo recordings cannot run on a real robot, and real recordings cannot be loaded in demo.
JSON writes use a temporary file and atomic replacement. A failed read or save does
not add a point or claim success.

## Connection troubleshooting

Open **Diagnostics** to view or copy the last error and timestamped commands/raw
serial replies. These are also saved as `diagnostics/serial-<timestamp>.jsonl`,
excluded from Git. Later successful actions do not erase the last error. Logs from
earlier app sessions remain in that folder. If the disk cannot be written, the
diagnostic view reports that failure and retains a bounded in-memory transcript;
Stop remains available.
**Read robot reports (no motion)** requests `M2006`, `M122` and `M503`, in order.
It changes no motor settings and grants no home coordinate. A driver diagnostic
label such as `Driver error` is preserved as report data rather than mistaken for
a firmware `Error:` rejection.

- **No STM USB port:** check power/data cable and click Refresh. Bluetooth COM ports
  are not the robot's USB connection and are filtered out. COM numbers can change.
- **Port busy / access denied:** disconnect Rotrics Studio or the other serial app.
- **Timeout or device error:** the connection is closed to avoid reusing late replies;
  reconnect and enable free movement again.
- **Firmware identity rejected:** the app recognizes `DexArm`/`Rotrics` in the
  acknowledged `M115` reply. Some released DexArm firmware reports Marlin's generic
  `3D Printer` name instead; in that case the app also requires DexArm firmware and
  hardware versions (`M2010`/`M2011`) and valid physical encoder data (`M893`).
  A generic Marlin reply or an STM USB identifier alone is insufficient.
- **Windows 10/11 drivers:** use the built-in Microsoft USB serial driver. ST states
  the older W7/W8 STSW-STM32102 driver is no longer appropriate from Windows 10 onward.
- **Arm still locked:** support it, stop trying to move it, and check the app's error.
  A successful serial-open alone does not mean teaching mode was enabled.

## Development / verification

In **Play**, open the original recording and choose **Fit positions & plan route**.
This creates a separate tab for review. It clamps Z to −127…167 mm, then projects
XY to the nearest allowed point at that height within the app bounds and the
published Rotrics radial reach table. Already valid points and rail coordinates
stay unchanged. Highlighted rows show original XYZ next to the fitted values.
Use **Save recording copy…** to retain the adjusted program. Fitting sends no
motion and requires the path-clear checkbox to be checked again before playback.

The fitting profile uses the Rotary front offset of 109.5 mm reported by this
robot. Real playback checks that reported offset with M503 before any movement.
The numerical table in `reach_table.json` comes from Rotrics' published firmware;
the source and retrieval date are recorded there. This is an endpoint estimate:
the app inserts explicit transit waypoints where straight transitions cross the
published workspace, using a checked 300 mm radial corridor. Blue rows identify
these moves. The rail stays at its preceding recorded coordinate during transit.
Every segment is checked against every crossed height band, including the initial
approach from home. Unsupported routes fail without sending movement. Replay
checks the selected route again from the actual current arm position; skipping
transit rows can invalidate it. Review the full sweep before running. The installed firmware still
checks motion, and fitting does not prove that the physical route is clear. Capture keeps actual
sensor coordinates; fitted points never retain encoder commands for the old pose.

Teach & Play, Setup / Home, and Play have horizontal and vertical scrollbars so
their bottom controls remain reachable at smaller window sizes or higher Windows
display scaling. STOP stays outside the scrolling tabs.

If rail homing completes but `M2006` returns only `ok`, the app shows a pending
physical confirmation notice, not a failed command. Confirm only after observing
the carriage reach the right end and back off. An arm playback fault does not erase
an already confirmed rail home.

Firmware messages such as `XY beyond limit.....` can be followed by `ok`; that
acknowledgment does not mean the target was reached. Playback now reports the
rejected target and position number, waits for any already queued segments, and
blocks later arm/rail moves. Hand-reachable poses may be outside the firmware's
powered Cartesian workspace or have an invalid interpolated path. Firmware limits
remain enabled; re-record rejected poses using accepted button moves. Encoder
playback is not used as an automatic fallback around these checks.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe app.py --demo
```

Demo mode never opens a serial port, prominently labels the window, and marks saved
JSON as simulated. All serial operations run off the UI thread, one request at a time,
with bounded acknowledgement timeouts. Commands are limited to identity and encoder
reads, motor release/hold, arm/rail homing, rail status, bounded Cartesian/E-axis moves,
completion waits, and emergency stop. Tests use a serial simulator and an isolated Tk demo;
they do not establish that a physical robot has homed or moved successfully.
Regression tests cover fragmented USB replies, missing/negative/contradictory home
status, motion timeouts, emergency stop, retained error evidence, and the UI lock.
See the [homing and playback state map](../docs/architecture.md#robot-state-map) for the transitions between verification, motion and recovery.

## References

Built with [CreativeInquiry/Rotrics_control](https://github.com/CreativeInquiry/Rotrics_control)
as a workflow reference; the recorder implementation is new.

- [Rotrics serial command documentation](https://manual.rotrics.com/gcode/api-and-sdk)
- [Rotrics Teach & Playback instructions](https://manual.rotrics.com/get-start/picking-and-placing)
- [Rotrics sliding rail setup](https://manual.rotrics.com/get-start/sliding-rail-kit)
- [Rotrics rail firmware](https://github.com/Rotrics-Dev/Marlin_For_DexArm/blob/DexArm_Dev/Marlin/src/module/dexarm/dexarm_sliding_rail.cpp)
- [ST driver guidance](https://www.st.com/en/development-tools/stsw-stm32102.html)
