# Model-guided grid

In the grid remote, choose **Load model / height plan**. Import a mesh (OBJ, STL, FBX, PLY, glTF/GLB or DAE), a grayscale height image, or a previously exported `plan.json`. Mesh and image imports also write the offline exports to a new folder under `height_plans`.

**7** visits the first cell. At each cell **Enter** captures the calibrated sensor images and **+** advances one cell. Each advance lifts to machine Z60 at 350 mm/min, travels in XY at 350 mm/min, and descends at 5 mm/min. After the last cell, **+** retracts and ends the route. **0** cancels. The clearance-only run remains available through **Clear model**.

New exports deskew the footprint before sampling. The long side of its minimum-area rectangle is aligned with machine Y and its centerline is placed at X55 mm. Meshes use the entire projected footprint, including scanned supports. Height images use pixels above the minimum height when they span an area. The top-view dashed line marks X55, and `plan.json` records the yaw correction. Reload a regenerated plan in the grid remote to use the new cell targets.

To generate the outputs offline, run from the project directory:

```powershell
.venv/Scripts/python.exe -m tactile_atlas.model_grid '~/Downloads/sample.obj' height_plans/sample --up y
```

Mesh auto-orientation treats the shortest bounding-box axis as up and the longest remaining axis as machine Y. You can override the up direction with `--up x`, `y`, `z`, `-x`, `-y`, or `-z`. Height images use brightness as elevation. Each axis is scaled independently to fit 110 × 225 × 60 mm. Inspect the six views and verify orientation, machine zero and scale against the fixed object before hardware use. These relative heights do not measure contact force.

The per-cell target is the highest mesh point intersecting the 10 × 14 mm probe footprint. Uncovered cells stay at Z60. The export includes the normalized mesh, cell CSV and JSON plan, height array (0.5 mm XY samples; missing values are NaN), two six-view PNGs (top, front, rear, left, right and isometric), twelve 5 mm elevation masks, and a vector contour SVG. Array rows increase with machine Y and columns with X.

The Morph fixed-pattern calibration JSON in `calibrations/` was retrieved from [CreativeInquiry's pinned upstream file](https://github.com/CreativeInquiry/Sensel-Morph-Liberation/blob/486b2804ec51c7cab3da2f648e4f40588ac5f1e3/python/tools/calibration_2044B8374E33.json). It contains serial-specific dark, gain and coverage maps for 185 × 105 sensels. It is distinct from a measured force qualification.
