# Touch Landscapes

Optional hosted deployment with a Vinext/Cloudflare Worker backend. Static HTML
experiences live in `public/`. D1 holds per-user capture metadata, versioned
128-dimensional descriptors and layouts; R2 holds original images and previews.
Every API read/write requires the Sites visitor identity and filters on its owner.
The website has no serial port or hardware control connection.

## Public checkout

Start with the [synthetic demo](../../README.md). The default landscape runs locally.
The archive pages below need the original scan collection and baked assets, which
are excluded from this repository. The library API requires a trusted identity
gateway and storage bindings. See the [API contract](../../docs/api.md).

## Pages

- `/process.html`: actual archived channels, interactive thresholds, diagrams and methodology.
- `/inspector/index.html`: existing evidence with 1.5-second rigid transform playback.
- `/landscape/index.html`: separate Three.js landscape, sourced from `../../hand-landscape`.
- `/atlas.html`: image upload, body-region labels, nearest texture search, t-SNE,
  image/descriptor interpolation and grid arrangement.

The atlas supports 500 captures, 20 MB originals and 100 MP decoded images.
Analysis uses a 256×192 copy; saved originals retain their uploaded pixels.
Feature version `spatial-gradient-v1` is a 4×4 spatial, 8-bin unsigned gradient
histogram. It is not the desktop library's descriptor and not a CNN. No metric
depth is used for matching. Interpolation is a crossfade plus normalized descriptor
interpolation, not a learned generative model.

## Kyle McDonald / megalap

The upstream `megalap` repository now redirects to `kylemcdonald/shufflesnap`.
The installed Windows package is `shufflesnap==0.4.0`. It arranges an existing
embedding into a non-overlapping grid; t-SNE remains a separate operation.

1. In the online atlas, export collection metadata after generating t-SNE.
2. `python tools/atlas_grid.py touch-atlas-metadata.json atlas-grid.json`
3. Import `atlas-grid.json` in the atlas. It saves to your online layout record.

The Python package runs locally, not inside the Cloudflare Worker. The browser's
immediate grid mode uses a separately implemented exact linear assignment for
the bounded collection. The UI names which solver produced the active grid.

## Development

`npm run dev -- --port 5186`. For local API testing use the supplied local Sites
sign-in flow. `npm run build` builds the Worker and static assets. Drizzle schema
migrations are committed and applied by Sites at publication. Generate new schema
changes with `npm run db:generate`; never edit an applied migration.

Refresh the local landscape copy with `../../.venv/Scripts/python.exe ../../tools/package_touch_site.py`.

## Attribution

Three.js: MIT, version 0.180.0. t-SNE implementation: Andrej Karpathy's tsnejs,
MIT as declared in its upstream Readme. t-SNE: van der Maaten and Hinton (2008).
Image-map precedents: ml4a ImageTSNEViewer and Kyle McDonald. ShuffleSnap: Kyle
McDonald, MIT. Research links appear on the process page. Historical captures
are from this project's hand collection; no other body-region examples are invented.
