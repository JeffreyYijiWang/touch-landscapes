"""Refresh site assets from the maintained local viewer and landscape sources."""
from pathlib import Path
import shutil

root=Path(__file__).resolve().parents[1]
site=root/'sites/touch-landscapes'
land=root/'hand-landscape'
dest=site/'public/landscape'
dest.mkdir(parents=True,exist_ok=True)
for name in ['index.html','landscape.js','landscape-settings.js','skin-shader.js','displacement.js','cell-terrain.js','cell-terrain-core.js','cell-terrain-worker.js','preserved-mesh.js','preserved-mesh-core.js','preserved-mesh-worker.js']:
    shutil.copyfile(land/name,dest/name)
shutil.copytree(land/'assets',dest/'assets',dirs_exist_ok=True)
wrinkle=root/'wrinkle-landscape'
shutil.copytree(wrinkle,site/'public/wrinkle-landscape',dirs_exist_ok=True)
vendor=site/'node_modules/three'
files=['build/three.module.js','build/three.core.js','LICENSE',
       'examples/jsm/controls/OrbitControls.js',
       'examples/jsm/loaders/OBJLoader.js','examples/jsm/loaders/MTLLoader.js',
       'examples/jsm/loaders/STLLoader.js','examples/jsm/loaders/GLTFLoader.js',
       'examples/jsm/utils/BufferGeometryUtils.js','examples/jsm/exporters/STLExporter.js']
for path in files:
    output=dest/'vendor'/path;output.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(vendor/path,output)
download=site/'public/downloads';download.mkdir(exist_ok=True)
shutil.copyfile(root/'tools/atlas_grid.py',download/'atlas_grid.py')
(download/'requirements.txt').write_text('numpy>=1.21\nshufflesnap==0.4.0\n')
print('Landscape source, dependencies and grid processor packaged.')
