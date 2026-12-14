# From contact to terrain

[Start here](../README.md) · [API and file contracts](api.md) · [Operator guide](../dexarm/README.md)

The project asks whether a small crease can become a navigable channel. Three independent decisions shape the result. Acquisition determines what the sensor observed. Reconstruction determines what becomes geometry. The viewer determines the scale and lighting under which a person explores it.

## Features and purpose

| Feature | What it does | Why it matters | Implementation |
| --- | --- | --- | --- |
| Setup and homing | Verifies the serial device, establishes the arm reference and checks the rail separately. | The same rail number only means the same location after a valid home. | [Serial controller](../dexarm/dexarm.py) |
| Teach & Play | Records encoders, Cartesian coordinates and optional rail position while hand guiding or jogging. Writes each point immediately. | Preserves the sampling sequence across sessions and allows review before motion. | [Recording](../dexarm/recording.py) |
| Position Visual and Diagnostics | Shows arm extension and estimated carriage location, retains error evidence. | Helps distinguish a pose problem from a rail reference or communication problem. | [Position view](../dexarm/position_view.py), [diagnostic log](../dexarm/diagnostic_log.py) |
| Play tabs and fitting | Opens independent snapshots, selects recorded targets, fits endpoints and checks connecting segments from the current pose. Adds transit points where possible. | A reachable endpoint alone cannot establish a reachable path. The operator can review the proposed route without losing original samples. | [Planner](../dexarm/workspace_limits.py), [step execution](../dexarm/step_playback.py) |
| Camera trigger | Requests a frame after motion has settled and saves a pose sidecar. | A capture failure can be retried at the same target. | [Camera](../dexarm/gelsight_capture.py) |
| Manual grid and ArtFrame | Assigns captures to indexed cells manually or using a separate positioning stage. The simulator exercises the workflow offline. | Establishes where adjacent contacts belong. A manual cell location is an estimate. | [Grid remote](../tactile_atlas/grid_remote.py), [model grid](model-grid.md) |
| Live calibration and pressure | Shows RGB, depth, normals and mesh. Optional Morph pressure feedback is a separate input. | Lets the operator spot a drifting blank or an inconsistent contact before saving. | [Workstation](workstation.md), [Morph](morph-windows.md) |
| Native export | Estimates slopes from RGB and pixel coordinates, subtracts the reference slopes and integrates the residual. Exports PLY, height and normal maps. | Keeps the original sample grid available for comparing a wrinkle to its reconstruction. | [Reconstruction](../tactile_atlas/native_gel.py), [export](../tactile_atlas/mesh_export.py) |
| Wrinkle analysis | Compares color, normals and depth. Alignment tools show overlapping regions and matching evidence. | Helps identify a lighting edge or a seam before treating it as a real fold. | [Feature lab](rgb-feature-lab.md), [alignment](wrinkle-overlap.md) |
| Video and row recording | Stores time sequences for offline frame selection when the recorder dependencies are available. | Lets you revisit variable contact during a sweep. A video frame still needs reference and placement information. | [Scan workflow](scan-workflow.md) |
| Full reconstruction | Uses feature correspondences and registration evidence to place cells and produce an overview. | Helps detect poor overlap and compare a global alignment against the nominal grid. | [Collection guide](collection-reconstruction.md) |
| Incremental assembly | Caches cell results, retains prior placements and rebuilds affected mesh chunks. | Lets you inspect new cells quickly without realigning the entire scene. | [Incremental builder](../tactile_atlas/incremental.py) |
| Landscape | Loads a mesh, supports orbit, walking, flipping, scaling, material controls and STL export. Special archive modes support streamed geometry. | Tests whether shape alone occludes the ground behind a ridge. | [Viewer](../sites/touch-landscapes/public/landscape/landscape.js) |
| Texture libraries | Search and arrange similar images locally or in a hosted, owner-scoped atlas. | Finds contacts worth comparing. Nearby thumbnails indicate visual similarity, independent of physical location. | [Local library](touch-library.md), [hosted library](api.md#hosted-http-api) |

## Robot state map

This map describes the operator workflow. The controller tracks arm home, rail home, connection and playback independently. An arm-only route can proceed without rail verification.

~~~mermaid
stateDiagram-v2
    [*] --> Disconnected
    Disconnected --> Connected : identity verified
    Connected --> ArmReady : arm home completed
    ArmReady --> Ready : arm only
    ArmReady --> RailCheck : combined route
    RailCheck --> Ready : positive home status
    RailCheck --> Pending : complete sequence and acknowledgement only
    Pending --> Ready : operator observed right end and backoff
    RailCheck --> Blocked : missing stages or negative result
    Ready --> Teaching : start recording
    Teaching --> Guiding : support and release arm
    Guiding --> Teaching : hold and check position
    Teaching --> Ready : finish and hold
    Ready --> Waiting : prepare validated snapshot
    Ready --> Ready : invalid plan rejected
    Waiting --> Moving : Space or 0
    Moving --> Waiting : target completed
    Waiting --> Capturing : Enter
    Capturing --> Waiting : frame saved or retry needed
    Waiting --> Ready : end playback
    Moving --> Blocked : motion error or stop
    Blocked --> Disconnected : resolve fault and reconnect
~~~

Rail zero is at the **right-hand end**. Positive rail travel moves left. The displayed position is a controller estimate. Confirm an acknowledgement-only home solely after observing the carriage reach the end and back off. A twitch in the middle is a failed physical check. A disconnect invalidates the session. After emergency stop, follow the controller's power-cycle prompt and establish home again.

The current application bounds are X −300…300, Y 100…400, Z −127…167 and rail 0…1000 mm. The tool-specific workspace and firmware can be more restrictive. The planner checks the route against its model. It cannot see obstacles. Review every added segment and any adjusted target with the path clear.

## What one keypress does

~~~mermaid
flowchart TD
    A[Prepared snapshot at rest] --> B{Input}
    B -->|Space or 0| C{Target remaining?}
    C -->|No| D[End playback or review]
    C -->|Yes| E[Run transit points and arm move]
    E -->|Accepted| F[Move rail if required]
    F -->|Completed| G[Commit target index]
    G --> A
    E -->|Rejected| H[Stop and inspect diagnostics]
    F -->|Fault| H
    B -->|Enter| I[Wait for a fresh settled frame]
    I -->|Fresh| J[Write PNG and pose JSON]
    I -->|Timeout| K[Keep current target]
    J --> A
    K --> A
~~~

The controller discards held-key repeats and busy-time input. In Teach, Enter saves a waypoint. In the browser, Space jumps. Keep focus on the intended application.

## Capture and reconstruction state map

~~~mermaid
stateDiagram-v2
    [*] --> Preview
    Preview --> Referencing : untouched sensor
    Referencing --> Preview : settings or resolution changed
    Referencing --> Calibrated : reference complete
    Calibrated --> Acquired : fresh contact frame
    Acquired --> Calibrated : invalid frame or pair
    Acquired --> Reconstructed : subtract slopes and integrate
    Reconstructed --> Stored : publish cell directory
    Stored --> Calibrated : next cell
    Stored --> Native : export samples and maps
    Stored --> Assembled : place and fuse cells
    Assembled --> Assembled : incremental update
    Assembled --> Viewing : load GLB
    Native --> [*]
    Viewing --> [*]
~~~

The DexArm camera path ends at RGB plus pose. It joins this workflow only after you pair the image with a matching reference. The synthetic demo begins at the reconstructed field.

## Resolution, registration and rendering

1. **Preview.** The live browser reconstruction can use reduced inference for responsiveness. Its 50-frame zeroing and the native eight-frame blank average serve different paths.
2. **Native geometry.** The native solver integrates slopes by a regularized cosine transform with a zero mean. Its relative units follow a nominal 320 × 240 cell scale. The saved field retains the delivered sensor dimensions. The default native ROI trims roughly 10% on each side. For 3280 × 2464 input, the ROI is 2624 × 1971. Full-sensor export keeps all 8,081,920 samples.
3. **Assembly.** Incremental processing resizes each ROI to 320 × 240 for local analysis. Its chunks are 168 samples wide with a 36-sample halo for neighboring data. A full rebuild can reconsider alignment. Keep native PLY files for inspecting individual samples. Check coverage before interpreting a filled gap as a contact.
4. **Materials.** A normal map affects shading. Displacement affects triangles, walking raycasts and exported geometry. The 3000 × 2000 maps preserve the source UV extent. Use the documented span to set proportions in a material editor.
5. **Comparison.** Inspect one profile in floating-point depth and the corresponding PLY row. If both show a broad dome, compare a flat sample made with the same setup. If only the rendered surface looks stepped, disable material detail and check height decoding and mesh density. Compare 1×, 3× and 6× vertical relief at a fixed world scale. Record those settings as artistic choices. Archive terrain derived from optical contrast is illustrative.

## System boundaries

The desktop programs exchange files. Serial access lives in the DexArm controller and the separate stage driver. The browser reads a scene or a locally selected mesh. The optional hosted API stores images, descriptors and layouts. There is no browser-to-robot motion channel. This separation lets the same scene be reviewed on a computer without the acquisition hardware.
