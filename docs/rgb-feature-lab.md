# RGB feature controls and texture export

Open **RGB Feature Lab.cmd**. Local contrast and gamma update the preview immediately.
Click **Run RGB matching** to recompute the graph with the current settings.
Each run saves its settings and results in a separate folder under the collection's
rgb-feature-lab directory.

- Lower feature sensitivity detects weaker SIFT features.
- A higher descriptor ratio accepts more ambiguous descriptor candidates.
- Alignment tolerance controls the allowed pixel residual.
- Minimum matching points and inlier fraction control how much evidence a fit needs.
- Neighbor radius 0 tests every cell against every other cell.
- Canny mode detects SIFT features on the thresholded edge image.
- Collection-median subtraction suppresses recurring camera patterns and may also suppress repeated skin texture.
- Stationary-pattern exclusion rejects fits whose matched points stay close to their original camera coordinates.
- Machine XY shows recorded placement. Candidate assembly follows the strongest available image fits.

These runs use RGB only. They produce exploratory image correspondences and do not measure wrinkle depth.
Graph coverage counts unique cells with at least one nonzero-overlap feature link.
The panorama made by candidate assembly may contain false alignments.

The texture-waves module wraps the largest connected observed panorama patch on an authored bean.
Its geometry is independent of tactile depth. The patch receives CLAHE lightness enhancement.
Gray texels indicate missing observations.

Run another wave export with:

    .venv/Scripts/python.exe -m tactile_atlas.texture_waves PATH_TO_RECONSTRUCTION OUTPUT_FOLDER --fraction .01 .05

The NPZ archives store retained 2D real Fourier coefficients and their indices.
For each color channel, these encode weighted sinusoidal waves at different frequencies and phases.
Retaining fewer coefficients is lossy. A larger archive may exceed the original PNG size.
The JSON report includes error over observed pixels as well as the entire image.

To reconstruct an archive in Python:

    from pathlib import Path
    from PIL import Image
    from tactile_atlas.texture_waves import decode_waves
    pixels = decode_waves(Path("fourier-01percent.npz").read_bytes())
    Image.fromarray(pixels).save("reconstructed.png")

The Fourier transform convention follows NumPy.
https://numpy.org/doc/stable/reference/routines.fft.html
CLAHE follows OpenCV.
https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html
