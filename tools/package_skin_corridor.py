"""Package verified desktop builds, omitting optional debug symbols."""
from pathlib import Path
import zipfile, json

root=Path(__file__).resolve().parents[1]
out=root/'skin-corridor-shared'
assert (out/'build-validation.json').exists(), 'Run native validation first'
builds={
    'Unity':(root/'unity-hand-landscape/Builds/SkinCorridorUnity','SkinCorridorUnity.exe'),
    'Unreal':(root/'unreal-skin-corridor/Builds/Windows','SkinCorridor.exe'),
}
common='''SKIN CORRIDOR — A/B COMPARISON

Extract the entire ZIP into a writable folder. Keep the executable and its
companion folders together. This is a Windows x64 desktop comparison, not
a Quest APK or an Apple Vision Pro app.

1: procedural shader A. 2: real relief B.
Tab / Escape: show controls and release mouse; Tab again to walk.
WASD + mouse: move and look. Right mouse held: advance. Space: jump.
O: overhead. R: raking light. Home: ground. P: reference camera replay.
F9: screenshot. The reference replay bypasses collision; walking does not.

First loading / geometry changes can take several seconds to build collision.
UI is drawn on the screen after the scene. Capture shape comes from GelSight;
its depth is uncalibrated. Procedural flakes and vertical exaggeration are
artistic estimates, not measured SEM or AFM relief. See Reference/README.md.
'''
result={}
for engine,(folder,exe) in builds.items():
    assert (folder/exe).is_file()
    extra=('Unity: use the on-screen sliders, then Apply geometry / collision changes.\n' if engine=='Unity' else
           'Unreal: [ ] height; , . width; - = density; K L roughness; N M display scale.\nUse the console commands stat unit / stat gpu to inspect hardware timings.\n')
    (folder/'START-HERE.txt').write_text(common+'\nRun '+exe+'\n'+extra,encoding='utf-8')
    archive=out/f'SkinCorridor-{engine}-Windows.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for file in sorted(folder.rglob('*')):
            if file.is_file() and file.suffix.lower()!='.pdb' and not any('DoNotShip' in p for p in file.parts):
                z.write(file,file.relative_to(folder))
        for name in ['README.md','manifest.json','Flakes.hlsl','flake_height_linear16.png','flake_height_float32.raw','micro_normal_opengl.png','micro_normal_directx.png','validation.json','build-validation.json']:
            z.write(out/name,'Reference/'+name)
        for file in sorted((out/f'{engine.lower()}-views').glob('*.png')):
            z.write(file,'Reference/Views/'+file.name)
        z.write(out/'engine-comparison.png','Reference/engine-comparison.png')
    with zipfile.ZipFile(archive,'r') as verified:
        bad=verified.testzip()
        assert bad is None, f'ZIP integrity check failed: {bad}'
    result[engine]={'zip':str(archive.relative_to(root)),'bytes':archive.stat().st_size}
(out/'packages.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
