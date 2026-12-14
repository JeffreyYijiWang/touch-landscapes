# Wrinkle overlap ensemble

Open `RGB Feature Lab.cmd` and choose **Wrinkle ensemble (6 methods + RootSIFT)**.
Use neighbor radius **0** to search all captured cell pairs. Enable **Exclude
stationary camera-pattern matches** to remove correspondences within 8 pixels
of the same sensor coordinate before RANSAC. This also excludes genuinely
near-identical acquisitions, so disable it only for manual comparison.

The six fields are enhanced RGB, median-subtracted optical response, multiscale
black-hat valleys, optical Hessian valleys, oriented Gabor response, and distance
to Canny curves. RootSIFT compares local descriptors of those fields. All methods
derive from the same exposure; their agreement is not independent verification.
An additional tracker uses phase correlation over five rotation seeds, then
Lucas–Kanade point tracking with forward/backward checks, patch-error limits,
rigid RANSAC and an overlap-wide correlation check. It can recover candidate
links when descriptors alone fail, but periodic ridge patterns remain ambiguous.
Depth files are not read and depth is not interpreted as metric wrinkle height.
The collection median is an estimated background, not the captured blank, and
can remove repeated skin features as well as sensor patterns.

The controls for contrast, gamma, SIFT sensitivity, descriptor ratio, minimum
inliers, inlier fraction, fit tolerance, feature count, and Canny thresholds
apply to the ensemble. The preview shows enhanced RGB, dark valleys, and optical
Hessian valleys. Starting settings: ratio 0.88, 6 inliers, fraction 0.25,
4 px fit tolerance, 1600 features, all-pair radius 0. More permissive settings
generate hypotheses, not more trustworthy overlap.
The **Wrinkle discovery preset** raises the ratio to 0.93, lowers minimum
inliers to 5 and fraction to 0.15, and uses 5 px fitting tolerance. The 800-feature
budget bounds all-pair runtime. This preset is deliberately more permissive;
inspect matched points and cycle conflicts before accepting its proposals.

Each result saves the full pair candidates, image correspondences, rigid
transforms, image-area overlap, graph coverage, and connected components in
`report.json`. Isolated cells count as components. A maximum-evidence spanning
forest is built using actual nonstationary matches only. The desired target is
at most three components, preferably one; no synthetic edges are added to meet
it. Existing collections and original study reports are preserved.

`wrinkle-graph.png` shows thumbnails with component-colored borders and forest
edges. It uses an index layout, not physical placement. `index.html` shows all
candidate links, matched points, and the translated/rotated candidate assembly.
`panorama-preview.png` is an exploratory mosaic; it must not be treated as a
validated reconstruction. Non-tree links are checked against forest poses;
closure errors over 12 working-resolution pixels are flagged as cycle conflicts.
A tree has no cycles, so low tree residuals alone cannot prove a correct match.

After trying several settings, **Combine wrinkle study runs** retains the best
candidate per pair across those runs. It checks that the captured cells match,
records the winning settings per edge, and rebuilds the forest. A rerun is not
counted as independent verification. This can retain complementary links that
would be lost by replacing one settings run with another.

Run separately:

```powershell
.venv/Scripts/python.exe -m tactile_atlas.wrinkle_overlap <overlap-study-folder> <new-output-folder>
```

Add `--settings path.json` to load a saved FeatureSettings dictionary. The native
app can use the same ensemble through its existing Run button and save folders.
To add tracking to an already saved six-field ensemble without rerunning SIFT,
use `--flow-refine` with that result folder as the source and a new output folder.

References: [RootSIFT, Arandjelovic and Zisserman (2012)](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/),
[OpenCV descriptor matching, ratio filtering and geometric checks](https://docs.opencv.org/4.x/d5/d6f/tutorial_feature_flann_matcher.html).
Tracking references: [Lucas–Kanade API](https://docs.opencv.org/3.4.10/dc/d6b/group__video__track.html)
and [phase correlation](https://docs.opencv.org/doc/doxygen/html/d7/df3/group__imgproc__motion.html).
The application is an adaptation of those techniques, not a trained wrinkle
classifier or a reproduction of published tactile accuracy results.
