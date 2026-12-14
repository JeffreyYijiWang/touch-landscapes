# Tactile Atlas — ArtFrame × GelSight Mini

A Windows desktop acquisition workstation built with PySide6/Qt. It embeds Golan Levin's **actual p5.js GelSight viewer**, including its local MLP/WASM reconstruction, 50-frame untouched calibration, depth view and rotatable mesh. A fourth panel shows RGB-encoded surface normals. Native controls handle the ArtFrame independently of the viewer.

## Run on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e '.[dev]'
.\.venv\Scripts\python -m tactile_atlas.app
```

Or run `launch.ps1` after installation. The application starts in **Simulator**, never connects to a machine automatically, and bundles its viewer assets for offline use. `build-windows.ps1` creates a folder-based Windows executable; keep the whole output folder together.

## Try the simulator

1. Wait for live images, then click **Zero untouched gel**. Wait for 50 processed frames.
2. Click **Home machine** (simulated). No hardware is used.
3. In Settings choose the target force, stop limit, tiny Z step, descent feed, safe Z range, and grid.
4. Double-click a grid cell to lift and position. Use the Z buttons for fine movement, **Press to target + capture** for one contact, or **Scan all cells** for a serpentine scan.
5. **STOP / Escape** latches a stop. Reconnect to start a new session.

Simulation has a synthetic height-varying surface and a known spring force. The bundled reconstruction model sees synthetic images, so its simulated depth is illustrative. Simulated force never comes from a model masquerading as calibrated Newtons.

## Hardware commissioning

Select **ArtFrame + GelSight**, the correct COM port and UVC camera index, then Connect. Select Home explicitly. The serial adapter uses 115200 baud, 8N1, CR-terminated commands, `G21 G90`, machine-coordinate `G53 G1` moves, and `?` reports. It requires **MPos** reports, checks the final position within 0.005 mm, and waits for both acknowledgement and Idle. An `ok` alone is not a completed move. Configure firmware reporting to supply MPos if needed.

Verify the configured machine coordinate envelope against your firmware before arming. Defaults are X=457.2, Y=609.6, Z=60 mm, with Z+ upward, following the prose in the supplied ArtFrame reference. Its Processing example swaps X/Y, so do not assume that example matches your installation. Negative machine-coordinate setups need an adapted envelope; this prototype rejects them.

Set clearance **above the highest object and fixtures** and set the lowest permitted Z to protect the mount and gel. Verify your physical stop. Default contact steps are 0.02 mm at 2 mm/min; the application caps descent configuration at 0.1 mm and 10 mm/min. Default lift/travel is 120 mm/min. The 14 × 10 mm cell footprint is an editable example, **not a verified measurement of your sensing area**. Measure the useful sensor footprint and its orientation in machine XY. A cell's coordinate is its sensor-center position; edge coverage depends on footprint and overlap. Changes to Settings take effect on the next operation.

Acquire the untouched reference, load a force model, and check the setup verification box to arm hardware. Lateral movement always lifts to clearance first and requires a fresh no-contact estimate. Descent takes one small step, waits for actual motion completion and settling, then waits for a newly acquired camera frame. Three distinct in-band frames trigger capture and retraction. Overshoot aborts without an automatic capture. Each new cell searches for contact independently, allowing varying object heights within the configured Z interval.

Stops, invalid data, stale feedback, serial errors, controller alarms, target overshoot and travel exhaustion latch a feed hold. A contact search also times out after 180 seconds; at the default 2 mm/min, this allows less than 6 mm of descent once settling/acquisition time is included. Set clearance close above the verified tallest object, and plan scans in height bands when variation exceeds that search range. There is no automatic resume or recovery movement after a fault: inspect the machine and recover/reconnect deliberately. `!` is **software feed hold, not a hardware emergency stop**. Reconnecting does not cancel a retained firmware planner queue; recover/reset the controller using its documented procedure before reconnecting and homing.

This is an experimental supervisory loop on Windows, **not hard real-time or a certified force limiter**. Step size, camera buffering, host scheduling, model error and machine stopping distance can produce force overshoot. Homing is a separate user-requested machine operation and is not image-force guarded. Hardware commissioning and load-cell validation have not been performed here.

## Geometry calibration versus force calibration

The calibration in the linked viewer is included. It averages 50 unloaded reconstructed frames and subtracts that baseline. Its depth is explicitly **solver units, not calibrated millimeters**. It does not identify a force law. Normal colors encode `(-gx,-gy,1)/norm`, with XYZ mapped from [-1,1] to RGB [0,255]; they represent the model's surface gradients, not force direction.

The force baseline fits reference-relative RGB statistics to measured **normal force in Newtons**. This is total normal force, not pressure in Pa. Pressure would additionally require a physically calibrated contact-area/force-density model. The provided baseline is intentionally modest and is not CANFNet or FeelAnyForce. Neither arbitrary-object generalization nor a guaranteed force bound is claimed.

To calibrate:

1. Lock the camera identity, exposure/lighting, crop, gel and processing settings. Zero the unloaded sensor.
2. Use an external loading jig/load cell to apply known loads; the initial calibration does not require automatic machine descent. Save samples with the **measured load** entered in the Calibration tab. Include zero and at least five load levels. Use many shapes/contact positions and repeated load/unload trials.
3. Collect independent trials/objects into separate `train` and `validation` directories using Capture folder. Do not split adjacent frames from a single press between the two sets. Each split requires at least ten labeled captures.
4. Fit the experimental model:

```powershell
.\.venv\Scripts\python -m tactile_atlas.calibrate --train data/train --validation data/validation --output force-model.json
```

5. Review held-out MAE and maximum error, then test again on the actual objects. Load the JSON in the app. The empirical maximum error is added to the estimated force when evaluating the stop threshold; **it is not a statistical guarantee**. Target plus error must be below the stop limit, and the stop limit must be within the calibrated load range. Out-of-domain image features are rejected.

The model is tied to the processing signature (camera index, crop, lambda, inference mode, smoothing). A camera index alone is not physical sensor identity: changing sensor, gel, exposure, illumination or mount requires new validation/calibration. Do not zero under load. A changed crop or invalid geometry baseline disarms motion and invalidates the unloaded image reference. During feedback, temporal input smoothing is disabled to avoid hidden lag.

## Saved acquisition

Each contact gets a unique folder beneath `captures/` (or your chosen directory):

- `rgb.png`, `mask.png`, `depth_preview.png`, `normal_map.png`.
- `measurement.npz`: original float depth, normals, RGB, reference and force features.
- `mesh.obj`: full resolution geometry in pixel XY / solver-unit Z.
- `metadata.json`: machine position, cell, settings, simulated flag, estimated force, empirical error, frame identity/age, processing signature and force-model hash.
- `viewer.png`: a desktop viewer screenshot taken when the capture notification reaches the UI. The screenshot is illustrative and may be a later display frame; measurement files all use the same selected observation.

Camera and motion run outside the UI thread. Reconstruction runs in the embedded local viewer; Python receives the same processed RGB/depth/gradient frame. A latest-frame mailbox prevents an inference backlog. Frame timestamps originate before native camera reads, not after inference. While this detects stalled acquisition/processing, it cannot prove that a camera driver has no internal buffering. The default feedback timeout is 2 seconds; reduce it only after measuring sustained acquisition latency on your computer. After a capture the stationary controller waits for new feedback before further contact motion. Only one G-code motion is outstanding. Changes are validated before a scan; the grid uses the footprint times `(1-overlap)`.

## Verification

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python tests/desktop_smoke.py
```

The desktop smoke test opens Qt, loads the local WASM model, zeroes the synthetic sensor, runs a two-cell scan, verifies captured output, and exits. It never selects real hardware. Unit tests cover serial acknowledgements versus motion completion, fragmented reports, alarms, limits, stale feedback, stop latching, grid order, clearance and target capture.

## Sources and attribution

- [Golan Levin / Creative Inquiry viewer](https://github.com/CreativeInquiry/gelsight-mini-browser-tool), vendored at `e1a864253d92f411691726a33bed7af32b9e1d5f`. Local changes: the desktop bridge, one reconstruction result hook, and local bridge script tags. Original headers, technical documentation and model assets are preserved.
- [ArtFrame real-time reference supplied by the user](https://github.com/golanlevin/DrawingWithMachines/tree/141ff0ba6bf7753a33bacf1823cceb1fe8771e1a/realtime/artframe_realtime).
- [GelSight Robotics SDK](https://github.com/gelsightinc/gsrobotics), the source family of the bundled geometry model.
- [Yuan et al., GelSight geometry and force](https://www.mdpi.com/1424-8220/17/12/2762): geometry reconstruction and learned force inference are distinct calibration problems.
- [CANFNet: pixelwise contact and normal-force estimation](https://niklasfunk.com/publication/canfnet-gelsight-preprint/): an avenue for upgrading to learned spatial force maps.
- [FeelAnyForce](https://arxiv.org/abs/2410.02048): force regression trained with labeled indentations, with adaptation across sensors. Its published performance is not a performance claim for this application.

SPDX-License-Identifier: GPL-3.0-or-later. See `LICENSE`, `THIRD_PARTY_NOTICES.md` and the vendored technical documentation. This app retains the upstream viewer's GPL distribution intent; bundled runtimes retain their own notices.

## Windows Sensel Morph pressure

The native application now includes a pressure-only Windows COM adapter, pressure preview/export, explicit tare, qualified force feedback, and registered XY pad boundaries. See [Morph Windows setup](morph-windows.md). Machine homing and Z clearance/floor remain separate from pad-edge registration. Hardware behavior is not yet bench-validated.
## Offline tactile reconstruction

In the ArtFrame grid window, use **Collection → New collection** for a fresh capture matrix, or **Collection → Reconstruct collection** to export an archive, panoramas, cell meshes, and scan-textured models. The same reconstruction runs offline from the saved files. [Collection and reconstruction guide](collection-reconstruction.md)


### Row video capture

Open `GelSight Row Video Recorder.cmd` for the separate manual row acquisition app.
It requests the largest configured camera mode (3280 × 2464) and records the entire
frame the camera actually delivers; the actual dimensions appear while recording.
Calibrate the untouched gel in Live sensors first.

1. Record a row, moving in the same direction for every row.
2. Click **Stop recording**, wait for video finalization, then **Confirm row — next row below**.
   You can instead discard the pending take and record that row again. Discarded videos
   remain on disk but are excluded from processing.
3. Record and confirm subsequent rows below the first.
4. Click **Post-process confirmed rows** when ready. Stopping or confirming never starts processing.

Sessions live under `captures/row-videos/`. `rows.json` records confirmed row order.
Post-processing uses FFmpeg (`ffmpeg` must be on PATH) to extract full-size PNGs at
24 fps into each take's `frames` folder, runs the existing normal/depth/wrinkle and
GelSLAM mesh pipeline, then generates all-pairs cell comparisons and an HTML viewer.
Existing model files and the sibling GelSLAM setup are used; mesh failures are
reported separately while map and comparison generation can continue.
Click **Open comparison results** to view the report. Full-resolution extraction and
all-pairs comparison can require considerable disk space and processing time.
Frame columns are temporal samples, not measured spatial positions; use the same
scan direction for each row. Sampling at 24 fps does not guarantee 24 distinct camera
exposures per second when the camera or encoder runs slower.

## Height and normal exports

### Native-resolution 3D meshes

The live viewer uses a 320×240 reconstruction grid (its fast mode runs the normal
model at 160×120 first). The old OBJ exporter wrote that preview grid. Increasing
texture dimensions or subdividing that OBJ cannot recover lost source detail.

Native grid captures now automatically save `mesh-native.ply` and `mesh.json` at
the full contact-ROI resolution, directly from floating-point `geometry.npz`.
Collection reconstruction also writes `native-cells/<capture>/mesh-native.ply`.
Its stitched GLB/STL and `cells/*.stl` remain reduced illustrative previews; the
native per-capture meshes preserve all input samples without imposing uncertain
registration or filling unobserved regions.

Open `Native Mesh Export.cmd` to export an existing capture or entire collection.
Alternatively, choose **Collection → Export native-resolution meshes…** in the
grid remote. The full-sensor option retains every sensor pixel, including the
region outside the normal contact ROI. For a 3280×2464 source, that is 8,081,920
vertices and 16,152,354 triangles. A 2624×1971 ROI has 5,171,904 vertices. Binary PLY
is streamed in row chunks, keeping XYZ float32, UVs and sensor RGB per vertex.
Use a plain gray material when inspecting shape; sensor RGB includes lighting.
These files are open surfaces in solver units, not calibrated mm or closed solids.

For a fresh full-resolution reconstruction, select **Reconstruct again from
original RGB + matching untouched reference**. This runs the Mini normal model
on every original pixel and integrates at the original dimensions. It requires
an aligned `rgb.png`/`untouched.png` pair; it never silently enlarges a preview or
substitutes an unrelated blank. Calibration/crop details are retained in the
sidecar. High pixel density alone does not establish optical accuracy.

```powershell
.venv/Scripts/python.exe -m tactile_atlas.mesh_export CAPTURE_FOLDER NEW_OUTPUT --full-sensor
# To reconstruct from the original RGB instead of using saved float depth:
.venv/Scripts/python.exe -m tactile_atlas.mesh_export CAPTURE_FOLDER NEW_OUTPUT --full-sensor --reconstruct-rgb
```

Add `--batch` for a collection. Full-sensor meshes are roughly 395 MB each, so a
31-capture collection needs about 12 GB plus maps. No camera or machine is opened.
The standalone browser ZIP is labeled **Preview ZIP · 320×240 mesh**; use the
native exporter for dense geometry. Existing imported 320×240 meshes retain their
original evidence; they need matching original RGB/reference data to be rebuilt.

### 3000 × 2000 texture maps

Native grid captures now include `maps-3000x2000/heightmap.png` (16-bit grayscale),
`normal.png` (OpenGL tangent RGB), and `maps.json` with height decoding, source
resolution, and surface extent. `geometry.npz` remains the original floating-point
measurement; `depth.png` remains a false-color preview. The embedded viewer's ZIP
export also adds `heightmap_3000x2000.png` and `normal_3000x2000.png`, with provenance
in `metadata.json`. Its existing 320×240 depth/mesh files remain available for
round-trip loading. Texture resampling does not add measured detail or change
the mesh footprint. Normal textures are linear data, not sRGB.

To regenerate maps for the four imported scans and the 31 archived inspector
captures, run `.venv/Scripts/python.exe -m tools.export_surface_maps`; see
`hand-landscape/README.md` for scale and profile diagnostics.

### Manual grid capture and live wrinkles

Open `Manual Grid Capture.cmd` (or `Live Wrinkles.cmd`). The adapter list also has
**Manual grid / real sensors • no ArtFrame**. This mode opens the real GelSight
and optional Morph, without opening an ArtFrame port. Calibrate the untouched gel,
click a cell, and press Enter to save it. `8/2/4/6` select adjacent cells; `+`
advances in route order. `7` starts a route that waits at each cell, and `0` ends
it. `9/3` change only the nominal Z annotation. Nothing moves a physical machine.
Manual captures are stored under the collection's `manual/` folder and explicitly
marked `position_measured: false`. The normal hardware and simulator modes remain.

The separate **Wrinkles** window shares the same camera stream. RGB, normals and
relative-depth edge evidence run at no more than 320×240 and 5 fps, with threshold,
prominence and extent controls. These are candidate edges/valleys, not a trained
wrinkle diagnosis. Preview analysis does not establish calibrated wrinkle depth.
Use **Export saved full-resolution maps** in that window, or the collection menu,
to copy original `rgb.png`, `depth.png`, `normals.png`, float `geometry.npz`, blank
and metadata. No preview screenshot, enlargement or downsampling is exported.
The delivered sensor size is recorded in `capture.json`; a low-resolution source
cannot acquire extra detail by exporting it at a larger size.

### Incremental mesh updates

Choose **Update changed mesh cells** or enable **Update mesh after each capture**.
The persistent result is `COLLECTION/incremental/SOURCE/surface.gltf`. Keep its
`chunks/` folder alongside it: the standard glTF references immutable geometry
buffers there. `incremental.json` records placements/dependencies, and
`last-update.json` lists the processed/reused cells and rebuilt sections.

Each successful update also writes **`surface-upload.glb`** in that same folder:
one file containing the current mesh sections and embedded textures, ready for
the Three.js viewer's **Upload mesh** control. Choose **Source up axis → Z up**.
The filename stays the same as new cells arrive; re-upload it in the viewer to
see the updated collection. Packaging copies cached geometry and texture buffers
without resampling. Nothing is repackaged when the scene is unchanged, unless
the GLB is missing. Export uses an atomic replacement so a failed write leaves
the previous complete upload file intact.

```powershell
.venv/Scripts/python.exe -m tactile_atlas.incremental CAPTURES OUTPUT_CACHE
```

The first update builds the cache. Later updates hash RGB, float geometry and
metadata, analyze only new/changed cells, match their immediate 3×3 neighborhood,
and rebuild only affected mesh sections plus a finite Gaussian transition margin.
Unchanged geometry buffers and per-cell results are reused; the small scene
manifest is refreshed. Existing placements stay fixed. New cells use verified
neighbor translations when available and nominal grid placement otherwise; this
does not invent overlap evidence for hand-positioned captures. Boundary samples
and normals share world coordinates, so adjacent mesh sections meet consistently.

This incremental path creates a bounded-resolution textured preview mesh with
relative relief and per-cell wrinkle overlays. It does not rerun TouchNet, native
dense meshes, global alignment, model warping or the full panorama. Those remain
available through the existing full-reconstruction/export commands. Changing
processing parameters/code invalidates affected cached work. Updates run in a
separate process; only one writer can use a cache at a time. Old immutable chunks
remain available for interrupted runs and may occupy space after many recaptures.
