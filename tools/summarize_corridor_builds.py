"""Check native smoke-test evidence and assemble the A/B review figure."""
from pathlib import Path
import hashlib, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

root=Path(__file__).resolve().parents[1]
out=root/'skin-corridor-shared'
logs={
    'Unity':root/'unity-hand-landscape/corridor-player-release.log',
    'Unreal':root/'unreal-skin-corridor/corridor-player-final.log',
}
runtime_binaries={
    'Unity':root/'unity-hand-landscape/Builds/SkinCorridorUnity/SkinCorridorUnity_Data/Managed/Assembly-CSharp.dll',
    'Unreal':root/'unreal-skin-corridor/Builds/Windows/SkinCorridor/Binaries/Win64/SkinCorridor.exe',
}
checks={}
for engine,log in logs.items():
    assert log.stat().st_mtime>=runtime_binaries[engine].stat().st_mtime, f'{engine}: smoke test predates final binary'
    text=log.read_text(errors='replace')
    assert 'CORRIDOR_EXPORT_COMPLETE' in text, f'{engine}: incomplete native export'
    assert 'CORRIDOR_COLLISION_OK A base terrain' in text, f'{engine}: no A collision result'
    assert 'CORRIDOR_COLLISION_OK B lifted flake' in text, f'{engine}: no B collision result'
    assert 'CORRIDOR_COLLISION_CHECK_FAILED' not in text, f'{engine}: collision failed'
    assert 'Fast Midphase' not in text, f'{engine}: unsupported dense collision accelerator'
    assert 'Missing corridor material' not in text and 'Missing shared terrain' not in text
    folder=out/f'{engine.lower()}-views'
    for mode in ['A','B']:
        for view in ['Overhead','Raking','Ground']:
            image=mpimg.imread(folder/f'{mode}-{view}.png')
            assert image.shape[0]>=720 and image.shape[1]>=1280
            assert image[:,:,:3].std()>.02, f'{engine}: blank capture'
    checks[engine]={'native_screenshots':6,'collision_A':'base terrain','collision_B':'lifted flake','log':str(log.relative_to(root))}

shared=(out/'terrain.bytes').read_bytes()
staged=root/'unreal-skin-corridor/Builds/Windows/SkinCorridor/Content/SkinData/terrain.bytes'
assert staged.read_bytes()==shared,'Packaged Unreal terrain differs from shared export'
assert (root/'unity-hand-landscape/Assets/Resources/Corridor/terrain.bytes').read_bytes()==shared
checks['terrain_sha256']=hashlib.sha256(shared).hexdigest()
checks['platform']='Windows x64 desktop; not a headset validation'
checks['source_depth']='Uncalibrated GelSight; procedural flake heights artistic'
(out/'build-validation.json').write_text(json.dumps(checks,indent=2))

fig,axes=plt.subplots(2,2,figsize=(18,12),layout='constrained',facecolor='white')
for row,engine in enumerate(['Unity','Unreal']):
    for col,mode in enumerate(['A','B']):
        ax=axes[row,col]
        ax.imshow(mpimg.imread(out/f'{engine.lower()}-views/{mode}-Raking.png'))
        ax.set_title(f'{engine} — {mode}: '+('procedural shading' if mode=='A' else 'geometry + collision'),fontsize=16)
        ax.axis('off')
fig.savefig(out/'engine-comparison.png',dpi=120)
print(json.dumps(checks))
