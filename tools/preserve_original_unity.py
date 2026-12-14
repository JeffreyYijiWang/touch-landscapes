"""Preserve the pre-corridor Unity executable without recompiling its assets."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'unity-hand-landscape/Builds/Windows'
destination = ROOT / 'unity-hand-landscape/Builds/OriginalUnity'
archive = ROOT / 'skin-corridor-shared/TouchLandscapes-Original-Windows.zip'
assert (source / 'TouchLandscapes.exe').is_file()
assert (source / 'TouchLandscapes_Data/Managed/Assembly-CSharp.dll').is_file()

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

records = {}
for original in sorted(source.rglob('*')):
    if not original.is_file():
        continue
    relative = original.relative_to(source)
    copied = destination / relative
    expected = digest(original)
    if copied.exists():
        assert digest(copied) == expected, f'Refusing to replace a different existing file: {copied}'
    else:
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, copied)
    assert digest(copied) == expected, f'Copy verification failed: {relative}'
    records[relative.as_posix()] = expected

readme = '''TOUCH LANDSCAPES — ORIGINAL UNITY VERSION

Run TouchLandscapes.exe. Keep TouchLandscapes_Data and the other companion
folders beside it. Extract the entire ZIP before launching.

This is an exact copy of the existing Windows build from before the separate
Skin Corridor shader/flake comparison was added. Its original rendering and
features are preserved; it has not been recompiled with the new shaders.

Includes the four GelSight scan modes and full-hand landscape, detail and
underside modes, scale/depth controls, original skin appearance and focus
controls, mouse-directed walking, and screen-space desktop controls.

WASD + mouse: move/look. Space: jump. Tab/Escape: controls / release mouse.
The separate SkinCorridorUnity app remains a different build.

This package is a Windows desktop executable, not a Quest APK or visionOS app.
ORIGINAL-BUILD-HASHES.json verifies every preserved file against the original.
'''
(destination / 'START-HERE.txt').write_text(readme, encoding='utf-8')
manifest = {'source': source.relative_to(ROOT).as_posix(),
            'description': 'Exact pre-corridor Windows build; no recompilation',
            'files_sha256': records}
(destination / 'ORIGINAL-BUILD-HASHES.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as package:
    for item in sorted(destination.rglob('*')):
        if item.is_file():
            package.write(item, item.relative_to(destination))
with zipfile.ZipFile(archive, 'r') as package:
    assert package.testzip() is None, 'Archive integrity check failed'
print(json.dumps({'copied_and_verified_files': len(records), 'executable': str(destination / 'TouchLandscapes.exe'),
                  'zip': str(archive), 'zip_bytes': archive.stat().st_size}))
