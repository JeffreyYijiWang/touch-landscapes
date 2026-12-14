# Local touch library and wrinkle contours

Launch `Touch Library.cmd`. This opens the native library and a shared GelSight
sensor window. Use one camera-owning application at a time. The library does
not connect to or move the ArtFrame. All images, metadata, descriptors, maps and
exports are stored under `captures/touch-library`; nothing is uploaded.

1. With the gel clear, press **Calibrate untouched gel** in Live sensors and
   wait for **Blank saved**. The full native reference is retained.
2. Press the subject against the gel and click **Capture live touch** in the
   library. It requires a fresh calibrated frame, saves the native-resolution
   RGB and paired blank, searches for similar textures, and exports an SVG.
3. Alternatively use **Import image + find similar**. Imported images without
   a paired blank use estimated smooth illumination subtraction. Imported raw
   images are retained at their original size; analysis uses a maximum side of
   1024 pixels. A folder import reads image files directly inside that folder.
4. Add a label such as "knuckle" or "palm". These are user labels, not predictions.
   Double-click a saved image or t-SNE thumbnail to use it as the query.
5. In **Printable SVG**, adjust strength thresholds, contour levels, smoothing,
   line simplification, minimum line length and print width; regenerate to save
   a new version. SVG, white-background PNG and settings JSON are saved together.

Retrieval uses normalized spatial gradient histograms, wrinkle-strength
distribution and spatial-frequency descriptors. Smaller cosine distance means
closer texture in this handcrafted descriptor space. It is not a probability,
anatomical classifier, validated skin diagnosis or geometrically verified match.
The current study's 31 archived cells seed the library. They are 560 x 400 working
images, not newly captured native frames. New live captures preserve the actual
delivered resolution.

t-SNE provides an exploratory map of at most the first 1000 local records, with
PCA preprocessing and a fixed random seed. It is rebuilt when the collection
changes. Map positions have no physical units and can move between runs with
different collections. Nearest-neighbor retrieval uses the full descriptors,
not distances on the t-SNE map. Every record remains searchable even if omitted
from the bounded display. Reimporting identical pixels and the same blank is
deduplicated. The SQLite database records the source path and processing version.

The response field combines optical dark valleys and edges. Its level lines are
**equal wrinkle-strength contours**, not true pressure isobars or measured-height
contours. `contourpy` traces the field; Shapely clips and simplifies each line in
millimetres. SVG groups retain their strength level. Width defaults to 100 mm;
height follows image aspect ratio. These are artistic print dimensions, not a
calibrated physical scale for the skin. Exports do not issue plotter commands.
Very dense contours may benefit from fewer levels or a larger minimum line length.

The live status file reports stream freshness and the saved reference path.
The `--calibrate-clear-gel` CLI flag is only for an explicitly confirmed untouched
startup reference; normal launch does not automatically calibrate.

Method references: [scikit-learn t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html),
[Shapely simplification](https://shapely.readthedocs.io/en/stable/reference/shapely.simplify.html).
