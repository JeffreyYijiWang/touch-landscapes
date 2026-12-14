# Wrinkles as landscape

> Archive workflow. These examples require separately provided assets. Use the [public demo](../README.md) for a self-contained first run.

This separate viewer uses the same 31 archived cells as the public overlap
inspector. Rebuild its assets with `.venv/Scripts/python.exe tools/bake_wrinkle_landscape.py`.
Package both viewers with `.venv/Scripts/python.exe tools/package_touch_site.py`.
Serve the website's `public` folder over HTTP and open `/wrinkle-landscape/`.

The bake uses the report's supported poses, which retain machine XY where no
alignment is accepted. It does not turn provisional candidate links into facts.
The report records blank-reference availability for all 31 captures; this flag does not mean the captures themselves are blank. The visible relief is an exploratory optical interpretation.

Collection-median RGB and normal maps suppress stationary sensor structure.
Local changes in RGB and normal orientation form a scalar optical response.
That response creates exaggerated shallow grooves in arbitrary display units.
Depth PNGs are not used as calibrated wrinkle depth. Unobserved gaps ease to a
flat, dark substrate. The median reference is not an untouched calibration.

A coarse grid carries broad relief. A tangent-space normal map bakes the
remaining high-frequency response, with original RGB baked into the same UVs.
The GLB embeds both maps and can be downloaded from the viewer. The manifest
records dimensions, triangles, source report SHA, placements, and limitations.

Both viewers default to 100 times the previous 300-unit span; the eye height
stays fixed for an immersive close-up. Cell selection descends into a capture.
WASD/arrows move, Space jumps, Shift accelerates, Escape restores orbit.
Default auto supersampling increases to 2× in a close-up, bounded by an 8 MP
render budget and GPU texture limits. Trilinear mipmaps and maximum available
anisotropic filtering apply to baked textures. These reduce aliasing; they do
not add measured detail. Normal-mapped grooves do not change collision geometry.

## Real geometry modes

Rebuild the new geometry with `.venv/Scripts/python.exe tools/bake_displaced_geometry.py`.
The default wrinkle field now has 314,880 actual displaced triangles. The separate
hand mode subdivides the saved hand twice to 311,392 triangles, preserves its UV
color textures, and projects the wrinkle field through the existing machine XY
coordinates. Only top-facing hand vertices receive displacement. This is an
approximate projection, not verified anatomical registration.

The 0–100× displacement slider updates CPU vertex positions from immutable base
positions and delta vectors. Normals, bounding volumes, picking and walking
raycasts all use the updated geometry. Residual normal textures are removed from
these modes so displacement is not double-counted. World scale remains separate.
The 100× preset is exactly 100 times the 1× displacement and may self-intersect.
Export current geometry writes a binary STL in display-world units; it is not a
watertight or dimensionally calibrated printing model. The earlier lightweight
normal-map view remains available as a comparison mode.

Use Walkable side → Underside or Flip side to rotate the entire model 180 degrees.
If walking, the camera returns to the same source footprint on the new visible side.
Cell boundaries, picking, displacement and STL export follow the rotation.
This reveals the back of the existing surface; it does not reconstruct a missing palm.
