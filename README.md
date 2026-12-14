# Touch Landscapes

**What would it feel like to walk through a wrinkle in your finger?**

I built Touch Landscapes to explore that question. A GelSight sensor records the impression a surface leaves in soft gel. My software turns that impression into a 3D landscape you can explore in a browser. From above, a crease looks like a line. Down inside it, you have to decide whether to follow the bend or climb over the ridge.

![A winding channel cuts diagonally between two banks of fine ripples in the Touch Landscapes viewer.](docs/figures/crease.jpg)

*A close-up from the Three.js viewer with height exaggerated 4×. The public demo uses a synthetic crease so anyone can explore it without a sensor or a personal skin scan.*

[Walk the demo](#walk-the-demo-in-a-minute) · [How I made it](#how-i-made-it) · [Pipeline](#pipeline) · [API](docs/api.md) · [State maps](docs/architecture.md)

## How I made it

### Teaching the robot where to pause

A single touch covers a small patch. To revisit a series of patches, I built a Python desktop controller for a Rotrics DexArm on a sliding rail. I can guide the arm by hand, move the carriage with buttons and save each pose. The rail extends the area I can reach without moving the whole setup.

In **Teach**, I press **Enter** to save the arm and rail position. In **Play**, **Space** or **0** takes the robot to the next recorded target, including any intermediate moves. It waits there. I can inspect the contact and press **Enter** to save a fresh GelSight frame with its pose. If the image looks wrong, I can take another before moving on.

![The DexArm slides left from its right-hand home. A second diagram shows the camera looking down at flat gel and at gel pressed against a ridge.](docs/figures/capture.svg)

*The rail gives each pose a reference point. An untouched image gives each contact a lighting reference. The robot controller saves the pose and contact image together. I pair the untouched frame separately.*

### Turning color into height

Inside the sensor, light reaches the gel from different directions. When the gel bends around a surface, the camera sees a change in color. I use the GelSight Mini model to estimate which way the surface tilts at each pixel. The reconstruction software subtracts the tilt estimated from the untouched gel, then combines the remaining slopes into a continuous height field.

I keep those heights as floating-point numbers. Each sample becomes a vertex, and neighboring vertices form triangles. For larger collections, I use the grid position and matching details in overlapping patches to place the pieces. I can inspect one patch at its original resolution or open a lighter, assembled scene in the browser.

![A top view of the synthetic height field with a line from A to B beside a profile through the same samples. Mesh vertices follow the height trace into the central crease.](docs/figures/profile.png)

*The dark band on the left is the dip on the right. I compared all 43,200 source heights with the native mesh. Every value matched. The graph shows every fourth vertex along one slice. This checks the export step, while real sensor accuracy depends on calibration and contact.*

### Making a wrinkle feel like terrain

I built the viewer in Three.js so I could switch between looking at an object and standing on it. Making everything 100 times bigger leaves the slopes just as shallow. I added a separate **Height exaggeration** control so I could deepen a fold while keeping its width fixed.

| Looking down | Looking along the crease |
| --- | --- |
| ![The demo opens on a rectangular plane with a ridged patch near the left edge.](docs/figures/orbit.jpg) | ![At ground level the near bank hides the far side of the channel.](docs/figures/ground.jpg) |
| The rippled patch is near the left edge. | At 4× height, the bank blocks the view around the bend. |

Try following the channel, then turn across it. A normal map changes how the light catches a ripple. A ridge made of triangles can hide the ground behind it and lift the camera as you climb. That difference is what interests me about turning a familiar texture into a place.

## Walk the demo in a minute

Clone this repository and serve the included synthetic surface. All viewer dependencies are local. You need Python 3 and a WebGL-capable browser. No hardware, account or package installation is needed for this preview.

~~~sh
git clone https://github.com/JeffreyYijiWang/touch-landscapes.git
cd touch-landscapes
python -m http.server 5188 --bind 127.0.0.1 --directory sites/touch-landscapes/public
~~~

1. Open [the landscape](http://127.0.0.1:5188/landscape/) and find the rippled patch on the left. Turn off **Gentle orbit** to keep the view still.
2. Set **Height exaggeration** to **4×** and double-click near the dark groove to walk there.
3. Move with **WASD**, drag to look around and press **Space** to jump. Press **Esc** to return to the overview.
4. Try **1×** height from the same spot. Look for the moment the far bank comes back into view.

Use the mesh picker to explore your own GLB, glTF, OBJ or STL. Stop the server with **Ctrl+C**. The [demo generator](tools/demo_surface.py) defines the sample mathematically. Historical scans, recordings and personal images stay out of the public repository.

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

The [API guide](docs/api.md#bridge-a-robot-snapshot-to-a-native-mesh) explains how to pair a robot snapshot with a matching reference. To work without a robot, use [manual grid capture](docs/scan-workflow.md). The synthetic demo starts with known heights and exercises the mesh export and assembly stages.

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
