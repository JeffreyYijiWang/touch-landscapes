# Touch Landscapes

Turn a tactile impression into a surface you can walk across. Teach a DexArm where to pause, capture GelSight images, reconstruct a height field, then inspect a crease from ground level in a browser.

[Feature guide and state maps](docs/architecture.md) · [API and file formats](docs/api.md) · [DexArm operator guide](dexarm/README.md) · [Workstation guide](docs/workstation.md) · [Contributing](CONTRIBUTING.md)

## Walk the demo in a minute

Clone this repository and serve the included synthetic surface. All viewer dependencies are local. You need Python 3 and a WebGL-capable browser. No hardware, account or package installation is needed for this preview.

~~~sh
git clone https://github.com/JeffreyYijiWang/touch-landscapes.git
cd touch-landscapes
python -m http.server 5188 --bind 127.0.0.1 --directory sites/touch-landscapes/public
~~~

Open [the landscape](http://127.0.0.1:5188/landscape/). Double-click the surface to start walking. Use **WASD** to move, drag to look around, **Space** to jump and **Esc** to inspect. Try loading your own GLB with the mesh picker. Stop the server with **Ctrl+C**.

The sample contains a winding channel and fine ridges defined by a mathematical function. It lets you check the mesh and viewer before involving the sensor. Historical hand scans, recordings, personal images and their archive pages' supporting data are excluded.

## Pipeline

~~~mermaid
flowchart TD
    A[Teach a DexArm route] --> B[Step to one target]
    B --> C[Save RGB and pose]
    C -. Manual pairing with a matching blank .-> D[Contact RGB and untouched RGB]
    E[Manual or ArtFrame grid capture] --> D
    D --> F[Estimate slopes and integrate height]
    F --> G[Float depth per cell]
    H[Synthetic demo] --> G
    G --> I[Native PLY and 3000 x 2000 maps]
    G --> J[Assemble placed cells]
    J --> K[GLB scene]
    K --> L[Inspect and walk in Three.js]
    M[Local OBJ, STL or glTF] --> L
~~~

The **manual pairing** matters. A robot snapshot gives you an image and a pose. Reconstructing from that image requires an untouched frame from the same setup. Combining cells also requires placement metadata. The [API guide](docs/api.md) explains both handoffs.

## Build a surface from scratch

From the repository root in Windows PowerShell, use Python 3.12 with Tk support. The desktop package also supports Python 3.10 and later. Keep the checkout intact so the viewer and model weights are available.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,touch-library]" -r dexarm/requirements.txt
.\.venv\Scripts\python.exe -m tools.demo_surface outputs/demo
~~~

Use a fresh output directory for each demo run. The fixture exercises export and assembly, starting from known heights. It produces the following files under `outputs/demo/`.

| File | What to check |
| --- | --- |
| `cells/0001/geometry.npz` | The source is a 240 × 180 floating-point field. |
| `native/mesh-native.ply` | A geometry editor should report 43,200 vertices and 85,562 triangles. |
| `native/maps-3000x2000/` | Height is 16-bit. Both height and normal maps are 3000 × 2000. Keep `maps.json` with them. |
| `scene/surface-upload.glb` | Open this file in the browser viewer to walk the assembled surface. |

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Learn the controller without moving a machine | From `dexarm/` run `..\.venv\Scripts\python.exe app.py --demo`. See [Teach & Play](dexarm/README.md). |
| Capture repeatable poses | In Teach, **Enter** saves a point. In Play, **Space** or **0** advances one target and **Enter** captures a fresh image. |
| Capture a grid without a robot | Launch `Manual Grid Capture.cmd`. Follow the [grid workflow](docs/scan-workflow.md) and save a clean reference. |
| Preview calibration and stage motion | Run `.\.venv\Scripts\python.exe -m tactile_atlas.app` in simulator mode. See [workstation controls](docs/workstation.md). |
| Check seams and rebuild a collection | Use the [overlap tools](docs/wrinkle-overlap.md) and [collection workflow](docs/collection-reconstruction.md). |
| Compare textures | Use the [desktop Touch Library](docs/touch-library.md) or the [optional hosted atlas](sites/touch-landscapes/PROJECT.md). |

**Physical operation** requires a clear arm and rail path, a present operator and verified homing. One playback step can include multiple transit moves. The browser and hosted API cannot drive the robot. Review the [state map](docs/architecture.md#robot-state-map) before connecting hardware.

**Measurement limits**. Height is relative unless independently calibrated. Larger textures sample the same field more densely. Lighting, simulated pores and world scale affect the appearance. Use a neutral material and the native mesh to evaluate actual geometry.

## Development and distribution

See [testing and reviews](CONTRIBUTING.md), [privacy and deployment](SECURITY.md), the [GPL license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). This repository distributes source code and a synthetic dataset. Publishing the source does not deploy the hosted service.
