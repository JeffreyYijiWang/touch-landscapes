# Third-party components

The embedded viewer comes from CreativeInquiry/gelsight-mini-browser-tool at commit `e1a864253d92f411691726a33bed7af32b9e1d5f`, authored by Golan Levin (2026). Its README and technical information specify GPL-3.0-or-later distribution and identify the model artifacts as derived from GelSight Robotics. Those documents and original source comments are retained under `vendor/gelsight/`.

The bundled p5.js file retains its header and embedded dependency notices. The custom OpenCV.js runtime/WASM is redistributed from the same upstream repository; its implementation/build details are in upstream `opencv-build/`. The MLP WASM runtime and its C source/build script are retained. Model weights are for geometry reconstruction, not Newton-force prediction.

`qwebchannel.js` is extracted from the installed PySide6 6.12 Qt resource. Its copyright and SPDX license header are preserved; this distribution uses its GPL-3.0 option. PySide6/Qt, OpenCV and NumPy are installed Python dependencies and retain their respective licenses. A packaged executable also includes their runtime components and associated notices.

Local modifications: `atlas-bridge.js` supplies native camera input, a four-panel layout, normal-map rendering, bounded frame delivery and typed-array results. It enables the upstream half-resolution inference path for native camera frames and caps display rendering at 15 fps/pixel density 1. `sketch.js` calls the result hook after reconstruction; `index.html` loads the Qt bridge and adapter. The rest of the vendored viewer remains upstream source.
# Sensel pressure decoder

Pressure decoder and interpolation subset from JeffreyYijiWang/Sensel-Morph-Liberation,
commit 486b2804ec51c7cab3da2f648e4f40588ac5f1e3, originally Creative Inquiry.
MIT license retained in vendor/sensel/LICENSE. Native Windows serial transport
and force/edge controls are implemented in tactile_atlas/morph.py.

## Landscape and texture library

The browser bundles Three.js under the [MIT license](sites/touch-landscapes/public/landscape/vendor/LICENSE).
Andrej Karpathy's tsnejs is distributed under MIT as stated in its
[upstream README](sites/touch-landscapes/public/vendor/tsne-Readme.md).
The site also includes [shadcn styles and license](sites/touch-landscapes/vendor/shadcn-tailwind-4.13.0.LICENSE.md).
See the [site notes](sites/touch-landscapes/PROJECT.md) for research and application credits.
