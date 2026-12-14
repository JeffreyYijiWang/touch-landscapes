# Scan workflow, November 4, 2026

The fixed machine-coordinate envelope is X 0–110 mm, Y 0–225 mm,
Z −0.5–60 mm. The entire configured GelSight footprint must fit inside XY.
Every XY command requires the current and destination Z to be 60 mm.
Retraction is a separate completed move before XY traversal.

The defaults use the short edge along X (10 mm), long edge along Y (14 mm).
These are the existing assumed footprint dimensions, not a newly measured
calibration. Verify the actual usable GelSight area before physical scanning.
**Fill full X/Y scan matrix** creates 11 X positions and 16 Y positions:
176 cells, with no overlap. X centers run 5–105, Y centers 7–217 mm.
The regular grid covers 110 × 224 mm; the final 1 mm of the Y range is unused.
Changing the footprint/overlap and refilling recomputes the largest regular grid.

The grid display places the origin at bottom-right: +X upward and +Y leftward.
This visual convention does not remap G-code machine coordinates or establish
where the Morph lies relative to the machine. Register the physical scan region
and verify axis direction with the probe clear of all objects. The Morph raw
array is explicitly shown in sensor-native orientation until a physical
pixel-to-machine calibration is established; the display is not a verified
spatially registered overlay.

## Preparation

1. With the gel untouched, run **Zero untouched gel**. Fifty processed frames
   establish the geometry baseline. This clears any previous Morph tare.
2. Place the inanimate test object in its final supported position on the Morph.
   Keep the probe clear at Z60.
3. Disarm and click **Tare stationary object**. The worker checks fresh Idle
   machine coordinates at Z60 and collects at least ten fresh pressure frames
   over one second. Excess variation rejects the tare.
4. The object's average weight is subtracted in memory for this session only.
   The map now shows per-sensel changes from that same baseline. No permanent
   firmware calibration is overwritten and the application does not continually
   zero during pressing. Recalibration/reconnection requires a new tare.
5. Load the measured Morph force qualification, verify homing and registration,
   and validate force stopping on an inanimate fixture before physical scans.

Capture requires a valid gel reference and a Morph tare newer than that reference.
Total additional normal load is used for stopping; local pixels are diagnostic.
With a hand or irregular object, support forces can redistribute away from the
probe location, so a local Morph patch does not measure all probe force.

## Per-cell behavior and saved files

Retract to Z60 → verify contact released → move XY → descend in bounded steps.
Three settled observations inside the target band trigger capture and retraction.
If the probe instead reaches the configured floor (default −0.5) with valid
feedback and force below target, save that observation and retract to Z60 before
the next cell. The final descent step is clamped to the floor, never below it.
Stale feedback or excessive force faults; these do not count as empty cells.

Each capture saves RGB, depth preview, raw depth and normals in measurement.npz,
normal_map.png, mesh.obj and metadata.json. Morph captures also save the raw
pressure array. Metadata identifies `target_reached`, `floor_without_target`, or
`manual`, with force, position, reference/tare times and qualification information.
Depth is currently in reconstruction solver units, not calibrated millimeters.

At 2 mm/min, an empty cell's full 60.5 mm descent alone takes 30.25 minutes,
before per-step settling and processing. The timeout now includes the entire
bounded travel plus feedback/settling; the old 180-second timeout would prevent
reaching the floor. A maximum matrix is not a promise of a short acquisition.

## Validation and launch

The 176-cell engine test uses virtual mechanics and synthetic camera/force frames;
it checks exports, target/floor outcomes, and Z60 before all XY moves. It is not
evidence of physical stopping accuracy. The Qt/WASM desktop test also exercises
calibration and two synthetic captures. No automated human-contact scan has been
performed. Force accuracy and stopping distance remain unvalidated on hardware.

The updated parallel Windows build is `dist/TactileAtlasScan/TactileAtlasScan.exe`.
Launch with `--full-grid-preview` for the labeled simulator matrix. The older
`dist/TactileAtlas` executable may still be running and does not contain these
new scan changes. Close it before connecting devices in the new build.
