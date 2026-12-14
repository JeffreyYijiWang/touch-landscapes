# Skin as landscape

> Archive workflow. These examples require separately provided assets. Use the [public demo](../README.md) for a self-contained first run.

For native-resolution geometry, use `Native Mesh Export.cmd` in the repository
root. It writes every original floating-point depth sample to binary PLY, with
no 320×240 preview reduction. The offline pipeline accepts saved native captures
or reruns the Mini model on an aligned original RGB/untouched pair. These dense
PLY files are intended for a mesh editor that supports large indexed meshes;
the browser's historical four scan modes still preserve their original 320×240
source grids. Their subdivision controls do not replace native reconstruction.

3000 × 2000 texture exports (2026-12-07)
--------------------------------------
Run `.venv/Scripts/python.exe -m tools.export_surface_maps` from the repository root.
It writes `outputs/surface-maps-3000x2000`: one `heightmap.png` (16-bit grayscale),
`normal.png` (OpenGL tangent RGB, imported as linear data), and `maps.json` for
each of the four imported scans and 31 native captures. Height decoding is
`uint16 * scale + offset` using the sidecar; heights retain signed solver units,
not calibrated millimetres. Original floating-point sources are retained.

Textures include the complete source UV extent. Apply them to the span in the
sidecar; a 3000:2000 texture must not redefine the physical mesh aspect ratio.
Normals are computed from the resampled float height with that span, so changing
pixel density does not change slope. These are full-height normals for a flat
surface; do not layer them at full strength over an already displaced mesh,
which would count the same relief twice. The existing lightweight landscape
uses its separate residual normal bake instead.

The imported maps interpolate the original triangle planes, preserving the
original shape and broad curvature. A profile comparison includes a broad-trend
and 1×/3×/6× residual preview; those artistic changes are not applied to exports.
Additional pixels are not additional measured detail. A flat-object control is
still needed to distinguish calibration bias from finger curvature and pressure.
These solver-height exports do not replace the older artistic optical-bandpass
terrain or change its appearance. Rebuild this folder's web assets separately if
needed; no hosted site is published by this command.

Serve this folder with `python -m http.server 5187 --bind 127.0.0.1` and open
`http://127.0.0.1:5187`. ES modules need HTTP; do not double-click the HTML file.

The default hand is a chromatic face subset of the existing `original-scan-tactile-normal.glb`: saturated warm faces are retained to remove most of the tray background. Original UV texture and normals are preserved. The untextured normalized OBJ is also included as a fallback asset.
OBJ/STL/GLB/glTF uploads remain in the browser. Select companion MTL, BIN and
texture files together. Draco-compressed glTF is not supported; export an
uncompressed GLB. Mesh size is limited to 512 MB; available GPU memory may impose
a lower practical limit. Original triangles are retained, not subdivided or
claimed as newly measured detail.

- Orbit: drag and scroll. Five seconds of inactivity starts sinusoidal movement.
- Walk: WASD/arrows, drag to look, Space to jump, Shift for speed, Esc to orbit.
- Double-click the mesh to choose a starting position.
- The top-facing surface is sampled with raycasts. This is a terrain explorer,
  not a general rigid-body collision simulation; overhangs are not walkable.
- Set the source up axis and rotate heading when importing a differently aligned model.
- Color textures use existing UVs, or projected UVs if absent. Supersampling and
  anisotropic filtering improve display quality. Pores and scattering are artistic
  shader approximations, not recovered skin microstructure or measured translucency.

Three.js 0.180.0 is vendored under its MIT license. The site packaging script copies
only the loaders and modules actually required.

The default world scale is 100× the original viewer. Hand-mode eye height stays fixed.
Both baked color and normal textures use maximum available anisotropy and trilinear mipmaps.
Auto render quality requests 2× samples close-up, bounded by 8 MP and GPU limits.
The separate `wrinkle-landscape` folder contains the current 31-cell optical relief.

Use Walkable side → Underside or Flip side to rotate the entire model 180 degrees.
If walking, the camera returns to the same source footprint on the new visible side.
Cell boundaries, picking, displacement and STL export follow the rotation.
This reveals the back of the existing surface; it does not reconstruct a missing palm.


Single-cell ultra terrain
-------------------------
Choose Surface mode → Single cell · ultra terrain in either viewer, or open
`/landscape/?surface=cell&cell=11&scale=1000`. All 31 inspector captures are available.
The selected original capture is cropped with its saved ROI, corrected with its
paired untouched RGB reference, and processed with an optical bandpass. Height is
an artistic response, not calibrated skin depth. Source RGB is 3280×2464; the
served ROI texture is 2048×1538 and the uint16 response field is 1024×769.

Each cell is split into 8×8 tiles. The initial mesh has 21,120 triangles including
seam skirts. A module worker builds 44- or 88-segment tiles; camera distance and
frustum choose detail, while the tile under the walker remains detailed. Coarse
geometry stays visible during generation. One request is in flight; stale results
are discarded and distant high-detail buffers are disposed. Switching cells
terminates the old worker. The full cell is 991,232 surface triangles / 1,036,288
with skirts. This density interpolates the capture, not new measured detail.

World scale supports 100×, 1,000× and 10,000×. Walking eye height is adjustable;
its cell-mode default scales with the world for a readable landscape viewpoint.
Collision interpolates the currently displayed tile triangles without scanning
one million faces on every step. Both upper and flipped sides work. Detail
coverage → Entire cell prepares all 64 tiles asynchronously; wait for 64/64 before
Export loaded geometry · STL to export the full-resolution mesh. STL is a surface,
not a closed printable solid. The 100× hand mode remains separately selectable.

Rebuild cell inputs with `.venv/Scripts/python.exe tools/bake_cell_terrain.py`.
Package viewers with `tools/package_touch_site.py`. Worker and geometry math tests
are in `sites/touch-landscapes/tests/cell-terrain.test.mjs`.


Four supplied GelSight OBJ modes (2026-12-03)
-------------------------------------------
The 12:12:33, 12:12:06, 12:11:53 and 12:10:52 exports each retain their original
320×240 grid (76,800 vertices; 152,482 faces). The packager validates every vertex
XY and every triangle against the original OBJ. Z is stored as float64 from OBJ
text, with no baseline subtraction, filtering, normal integration or remeshing.
Original OBJ and full-resolution capture PNG bytes are also retained unchanged.
Texture UVs use the saved crop rectangle. Only sanitized geometric provenance is
published; camera device identifiers and the original metadata dump stay local.

Uniform world scale is applied directly to these original coordinates: 100× and
1,000× mean all three original axes multiply by that amount. The generic height/displacement controls and procedural pores remain disabled.
The dedicated Z wrinkle depth slider now optionally exaggerates source Z from
0.1× to 100×; its default and reset value, 1×, retain original depth. Changing it
preserves XY and the camera footprint, updates walking collision and STL export,
and applies immediately to both existing and asynchronously arriving patches.
The viewer recenters and orients the mesh; those rigid transforms preserve shape.

100× subdivision splits each original edge into ten segments, respecting the
original diagonal. 1,000× adds an exact ten-triangle coplanar refinement to each of
those faces (three corner centroid fans plus one central midpoint triangle).
No smoothing, new bumps, skirts or guessed detail are introduced. Floating-point
render buffers introduce only their usual numerical rounding.

The whole original surface stays loaded. A worker refines nearby visible patches,
prioritizing the patch under the walker, with a 1,500,000 live-triangle budget.
The fully subdivided equivalents would be 15,248,200 and 152,482,000 triangles;
those are not all allocated at once. Collision uses the exact original triangle
planes, so moving between subdivision levels does not alter the walking surface.
STL export saves the currently loaded mixture; original OBJ download remains exact.
Rebuild inputs with `tools/package_gelsight_meshes.py`.

Whole-surface mesh sampling: the four imported scans offer 320×240 (native), 639×479, 1277×957 (default), and 2553×1913 grids. These use 1, 2, 4, or 8 segments along each original grid edge; all triangles remain on the original planes. The largest whole-surface target is 9,758,848 triangles. A worker fills patches progressively while walking remains available; nearby refinement can use up to one million extra triangles above the whole-surface target (at least the original 1.5M budget). The status reports ready patches and actual loaded faces. These are interpolated mesh samples, not additional measured depth or inferred image displacement. Wait for every patch to be ready before exporting the entire dense surface. Original OBJ download remains unchanged.


Smooth surface and skin shader: imported scans default to an optional tensor-product cubic B-spline surface, evaluated on at least the 4× grid with analytic smooth normals. This is an artistic approximation of the original grid, not higher-resolution measurement. The spline uses convex weights, avoiding height overshoot outside the source range. Smooth tiles use the same sample spacing and switch together only when all worker results are ready, avoiding gaps between curved edges at different detail levels. Walking interpolates the actual displayed triangles, including underside and Z scaling. Original triangle mode and original OBJ download remain available. STL names identify smooth versus original geometry.

The shader adds a seeded, periodic 512×512 pore normal texture with adjustable strength and frequency and a new-seed button. It uses linear magnification, trilinear mipmapping, hardware-supported anisotropic filtering, and non-color normal data. A derivative tangent frame layers pores after any captured normal map, before PBR illumination; the same perturbed normal feeds the existing backlight/scattering approximation. This is not volumetric or measured subsurface transport. Neutral warm skin optionally replaces captured RGB to avoid double-lighting the captured illumination. Normal shading is not written into STL geometry.
