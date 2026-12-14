"""Validate shared exports and make a technical map preview (no engine required)."""
from pathlib import Path
import json, struct
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bake_skin_corridor import flakes

root=Path(__file__).resolve().parents[1]
out=root/'skin-corridor-shared'
blob=(out/'terrain.bytes').read_bytes()
cols,rows,sx,sz=struct.unpack('<IIff',blob[:16])
base=np.frombuffer(blob,dtype='<f4',offset=16).reshape(rows,cols)
relief=np.fromfile(out/'flake_height_float32.raw',dtype='<f4').reshape(rows,cols)
encoded=np.asarray(Image.open(out/'flake_height_linear16.png'),dtype=float)/65535
manifest=json.loads((out/'manifest.json').read_text())
assert (cols,rows)==(769,1025)
assert np.isfinite(base).all() and base.min()>=0 and base.max()<=5.01
assert np.max(np.abs(encoded-relief))<2/65535, '16-bit height scale mismatch'
assert len(manifest['path'])>20
x,z=np.meshgrid(np.linspace(-sx/2,sx/2,cols),np.linspace(-sz/2,sz/2,rows))
assert np.max(np.abs(flakes(x,z)-relief))<1e-6
gl=np.asarray(Image.open(out/'micro_normal_opengl.png'),dtype=int)
dx=np.asarray(Image.open(out/'micro_normal_directx.png'),dtype=int)
assert np.array_equal(gl[:,:,0],dx[:,:,0]) and np.array_equal(gl[:,:,2],dx[:,:,2])
assert np.max(np.abs(gl[:,:,1]+dx[:,:,1]-255))<=1
assert all(-sx/2<=p['x']<=sx/2 and -sz/2<=p['z']<=sz/2 for p in manifest['path'])
fig,axs=plt.subplots(1,3,figsize=(15,8),layout='constrained')
im=axs[0].imshow(base,origin='lower',extent=(-20,20,-30,30),cmap='copper')
axs[0].plot([p['x'] for p in manifest['path']],[p['z'] for p in manifest['path']],c='cyan',lw=1,label='Reference flythrough')
axs[0].scatter([manifest['hero']['x']],[manifest['hero']['z']],c='white',marker='*',s=80,label='Lifted flake')
axs[0].legend(loc='lower right',fontsize=8);axs[0].set_title('GelSight base / relative display height')
fig.colorbar(im,ax=axs[0],label='Display meters (not measured skin depth)',shrink=.6)
im=axs[1].imshow(relief,origin='lower',extent=(-20,20,-30,30),cmap='magma');axs[1].set_title('Procedural flake height / artistic')
fig.colorbar(im,ax=axs[1],label='Display meters',shrink=.6)
axs[2].imshow(gl.astype(np.uint8),origin='lower',extent=(0,4,0,4));axs[2].set_title('Fine-detail OpenGL normal / 4 m tile')
for ax in axs:ax.set_xlabel('Display X (m)');ax.set_ylabel('Display Z (m)')
fig.savefig(out/'map-preview.png',dpi=140)
report={'checks':'passed','grid':[cols,rows],'base_triangles':(cols-1)*(rows-1)*2,'path_points':len(manifest['path']),'height_encoding_max_error_m':float(np.max(np.abs(encoded-relief))),'nominal_width_um':40,'display_m_per_um':.1,'nominal_lift_um_artistic':.4,'vertical_exaggeration':20}
(out/'validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
