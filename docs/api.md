# API and file formats

[Overview](../README.md) · [State maps](architecture.md) · [HTTP routes](#hosted-http-api)

The Python APIs run in the checkout. The desktop programs exchange files. Only the optional hosted library exposes HTTP endpoints. Serving the viewer with `http.server` provides static files only.

## Command line

Run these from the root with the [environment installed](../README.md#build-a-surface-from-scratch). In PowerShell, set `$py = ".\.venv\Scripts\python.exe"` first. The demo must exist for the next three examples.

~~~powershell
& $py -m tactile_atlas.mesh_export outputs/demo/cells/0001 outputs/reexport
& $py -m tactile_atlas.incremental outputs/demo/cells outputs/demo/scene
& $py -m tactile_atlas.reconstruct outputs/demo/cells outputs/overview
~~~

| Module | Inputs | Output and repeat behavior |
| --- | --- | --- |
| `tools.demo_surface` | One output root | Creates a synthetic cell, native export and assembled scene. Use a fresh directory. |
| `tactile_atlas.mesh_export` | Source cell and new destination | PLY, metadata and maps. `--batch` reads immediate child folders with `capture.json`. `--no-maps` skips textures. `--full-sensor` includes margins. |
| `tactile_atlas.reconstruct` | Cell collection and new output folder | Global reconstruction and coverage reports. Optional `--model`, `--texture`, `--up` and `--mm-per-solver-unit` control alignment or display scaling. |
| `tactile_atlas.incremental` | Cell collection and persistent output folder | Reuses cached results. Produces `surface.gltf` with dependencies, `surface-upload.glb` and `last-update.json`. One writer at a time. |
| `tactile_atlas.grid_remote --manual` | Camera and operator-assigned cells | Saves grid captures without stage motion. |

### Bridge a robot snapshot to a native mesh

1. Keep the timestamped PNG and JSON from Play together. Copy the image to `inputs/pair/rgb.png`. Preserve the sidecar separately for traceability.
2. Supply `inputs/pair/untouched.png` from the same sensor, resolution, framing and optical settings without contact. A resized or unrelated blank can bias the entire field.
3. Run the command below. The exporter checks equal dimensions. It cannot establish that the blank came from the same setup.

~~~powershell
& $py -m tactile_atlas.mesh_export inputs/pair outputs/contact --reconstruct-rgb
~~~

This creates `geometry-native.npz`, a PLY and maps. For a collection, prefer native grid capture. The single-pair command does not assign a cell. To import the pair yourself, create a separate cell directory with `rgb.png`, `geometry.npz` containing the reconstructed arrays and `capture.json` with the correct grid index and ROI. Verify orientation and placement against known contacts. DexArm XYZ and rail coordinates alone do not define the grid transform.

## Python interfaces

| Entry point | Contract and errors |
| --- | --- |
| [native_fields](../tactile_atlas/native_gel.py)`(rgb, blank, weights, regularization)` | Matching H × W × 3 RGB arrays, model weights location and regularization parameter. Returns depth and normals. Use the exporter for loading the bundled model. |
| [export_capture](../tactile_atlas/mesh_export.py)`(source, destination, *, full_sensor=False, reconstruct_rgb=False, maps=True)` | Returns mesh metadata including `grid_size`, `vertices`, `triangles` and `source_roi`. Existing destination raises `FileExistsError`. Missing RGB or mismatched dimensions raise `ValueError`. |
| [export_maps](../tactile_atlas/map_export.py)`(field, folder, *, span, units, source, size=(3000, 2000))` | Float height field, physical or solver span in X/Y, unit and provenance strings, width and height. Returns decoding metadata. |
| [update](../tactile_atlas/incremental.py)`(source, output, *, scale=…, thresholds=…)` | Pass `Path` objects. Returns update statistics including `upload_mesh`. Invalid cells or nonfinite fields raise `ValueError`. A live update lock raises `RuntimeError`. |

~~~python
from pathlib import Path
from tactile_atlas.mesh_export import export_capture
from tactile_atlas.incremental import update

cells = Path("outputs/demo/cells")
info = export_capture(cells / "0001", Path("outputs/inspection"))
assert info["vertices"] == 240 * 180
scene = Path("outputs/demo/scene")
print(scene / update(cells, scene)["upload_mesh"])
~~~

### Native cell and surface contract

| Artifact | Required interpretation |
| --- | --- |
| `capture.json` | `cell` is a zero-based integer pair [column, row] inside the configured grid. `position` contains stage or nominal coordinates. `position_measured` documents the distinction. Optional `cell_roi_xywh` is [left, top, width, height] in source pixels. `calibration` is a JSON-encoded settings string when present. |
| `rgb.png` and `untouched.png` | Contact image and untouched reference at matching resolution. Native grid acquisition saves both. |
| `geometry.npz` | `depth` is H × W. `normals` is H × W × 3. Values must be finite and match RGB dimensions for assembly. Native capture also saves `untouched_rgb`. Preview `depth.png` is false color. |
| `mesh-native.ply` and `mesh.json` | Binary little-endian open surface with XYZ, UV and RGB. X points right, Y up, Z follows height. Each W × H grid has W·H vertices and 2·(W−1)·(H−1) faces. |
| `maps-3000x2000/heightmap.png` | Grayscale uint16. Read without reducing to eight bits, then recover height with `sample * scale + offset` from `maps.json`. Flat fields have zero scale. |
| `maps-3000x2000/normal.png` | Linear RGB, OpenGL tangent convention, +U right and +V up. Remap channels from [0,255] to [−1,1]. Normals derive from the float field before height quantization. |
| `surface-upload.glb` | Portable assembled scene. Use this for the browser. Keep the PLY separately for native-resolution inspection. |

For incremental builds, the last folder in sorted order for a duplicate cell wins. The cache fingerprints `capture.json`, `rgb.png` and `geometry.npz` together with processing settings. Keep one intentional source per cell. Export manifests may contain local paths.

## DexArm controller

The desktop application owns the serial connection. The following are internal Python interfaces inside `dexarm/`. Use the [operator workflow](../dexarm/README.md) for live operation.

| Interface | Effect |
| --- | --- |
| [Recording](../dexarm/recording.py)`(directory, simulated=False, include_rail=False)` | `append(position, port, cartesian=None, rail_mm=None)` writes a temporary JSON file then replaces the autosave. Combined recordings require a known rail coordinate. |
| [validate_program](../dexarm/playback.py)`(document, simulated=False, *, check_motion_limits=True)` | Validates structure, device, mode, units and coordinates. Returns normalized points or raises `RobotError`. Saved command strings are informational. |
| [plan_program](../dexarm/workspace_limits.py)`(document, simulated=False, *, start=None, start_rail=None)` | Produces a review copy with fitted points and any required transit moves. The application supplies current state. |
| [StepPlayback](../dexarm/step_playback.py)`(arm, document, simulated=False)` | Prepares controller state and groups transit points through each target. `advance()` can move hardware and returns `(completed, total)` after success. A failed group does not increment the count. |
| [GelsightCamera.capture](../dexarm/gelsight_capture.py)`(directory, metadata, not_before=0., timeout=3., cancelled=…)` | Requires a later camera frame than both the request and monotonic cutoff. Writes a PNG and same-stem JSON, returns the image path. Stale frames, cancellation and disconnection raise `CaptureError`. |

A recording has `schema_version: 2`, `device: "Rotrics DexArm"`, a Boolean `simulated` flag, `cartesian_units: "mm"`, `include_rail`, `playback_order: "arm_then_rail"` and a nonempty `points` array. Combined programs use `rail_reference: "homed_zero_mm"`. Each target needs finite `cartesian.x`, `y` and `z`. `rail_mm` is numeric for combined programs and null otherwise. Encoder ticks are stored separately. Generated `transit_waypoint` rows belong to the next recorded target.

## Hosted HTTP API

Base path `/api` on the hosted origin. The [route handlers](../sites/touch-landscapes/app/api) require a signed-in visitor through the platform's trusted identity gateway. There is no public API key. Use the signed-in same-origin browser session. Deploy behind a gateway that strips client-supplied identity headers. D1 binding `DB` stores records and layouts. R2 binding `BUCKET` stores image bytes.

| Request | Success | Common failures |
| --- | --- | --- |
| `GET /api/captures` | 200 JSON `{items:[…]}`, newest first, up to 500 records for the current owner | 401 signed out, 503 missing DB |
| `POST /api/captures` | 201 `{id,duplicate:false}` or 200 `{id,duplicate:true}` for identical original bytes under the same owner | 400 invalid form or metadata, 403 foreign Origin, 409 quota, 413 size, 503 missing storage |
| `GET /api/captures/{id}/image` | 200 binary preview. Append `?original=1` for the original. Any presence of `original` selects the original. | 401 signed out, 404 invalid ID, missing file or different owner |
| `GET /api/layout` | 200 saved layout or JSON `null` | 401 signed out |
| `POST /api/layout` | 200 `{"saved":true}`, replacing this owner's current layout | 400 invalid points or grid, 403 foreign Origin, 413 declared body over 150,000 bytes |

All endpoints can return 401. Capture list and upload errors use `{"error":"…" }`. Image and layout handlers can return plain text. Inspect status and content type before parsing a response. The image and layout handlers assume configured storage. A missing binding or malformed layout JSON can surface as a server error.

### Upload format

Send multipart form data with `original` (≤20 MiB), `preview` (≤1 MiB), and `metadata` as a JSON string. The declared request length is limited to 22 MiB. Both files need PNG, JPEG or WebP signatures. The server checks the quota before checking duplicates. IDs combine a 32-character owner hash prefix, a dash and the 64-character SHA-256 digest of the original, in lowercase hexadecimal.

| Metadata key | Validation |
| --- | --- |
| `label` | Nonblank string of at most 120 characters, trimmed on save |
| `category` | `unlabelled`, `knuckles`, `finger joints`, `forehead`, `elbows` or `knees` |
| `width`, `height` | Integer dimensions ≥8, product ≤100,000,000 |
| `featureVersion` | `spatial-gradient-v1` |
| `descriptor` | 128 finite numbers in [0,1], Euclidean norm 0.99–1.01. The [browser extractor](../sites/touch-landscapes/public/texture-features.js) uses a 4 × 4 grid of eight-bin gradient histograms. |

List items expose `id`, `label`, `category`, `created`, `width`, `height`, `descriptor`, `feature_version`, `image` and `original`. Note the snake-case version field on reads. The desktop descriptor uses a different representation.

### Layout example

Send JSON with up to 500 `points`. Each point has a string `id` of at most 100 characters and finite `x`, `y` coordinates. If supplied, the grid must have the same length. Use actual capture IDs when saving. The server recognizes `browser-exact-assignment` and `shufflesnap-0.4.0`, storing other methods as null. It also stores `perplexity` and supplies `featureVersion`.

~~~json
{
  "points": [{"id":"example-id","x":0.26,"y":-0.41}],
  "grid": [{"id":"example-id","x":0,"y":0}],
  "method": "browser-exact-assignment",
  "perplexity": 5
}
~~~

Read-only example for the signed-in browser console on the hosted site.

~~~js
const response = await fetch("/api/captures");
if (!response.ok) throw new Error(await response.text());
const { items } = await response.json();
console.table(items.map(({ label, width, height }) => ({ label, width, height })));
~~~

There are no delete, motion or camera-control endpoints. For a local write/read test with synthetic data see [Contributing](../CONTRIBUTING.md).
