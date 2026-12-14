"""Package our cached glTF sections without resampling geometry or textures."""
import json
from pathlib import Path
import shutil
import struct
import tempfile


def export_glb(scene_path, destination):
    scene_path, destination = Path(scene_path), Path(destination)
    scene = json.loads(scene_path.read_text(encoding='utf8'))
    buffers, offsets, length = [], [], 0
    for buffer in scene.get('buffers', []):
        path = scene_path.parent / buffer['uri']
        size = buffer['byteLength']
        if path.stat().st_size != size:
            raise ValueError(f'Unexpected buffer size: {path}')
        length += -length % 4
        offsets.append(length)
        buffers.append((path, size))
        length += size
    for view in scene.get('bufferViews', []):
        view['byteOffset'] = view.get('byteOffset', 0) + offsets[view['buffer']]
        view['buffer'] = 0
    scene['buffers'] = [{'byteLength': length}]
    metadata = json.dumps(scene, separators=(',', ':'), allow_nan=False).encode('utf8')
    metadata += b' ' * (-len(metadata) % 4)
    binary_length = length + (-length % 4)
    total = 12 + 8 + len(metadata) + 8 + binary_length
    if total >= 2**32:
        raise ValueError('This scene exceeds the 4 GB GLB limit; use surface.gltf with its chunks.')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.glb.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(struct.pack('<III', 0x46546c67, 2, total))
            stream.write(struct.pack('<II', len(metadata), 0x4e4f534a))
            stream.write(metadata)
            stream.write(struct.pack('<II', binary_length, 0x004e4942))
            written = 0
            for (path, size), offset in zip(buffers, offsets):
                stream.write(b'\0' * (offset - written))
                with path.open('rb') as source:
                    shutil.copyfileobj(source, stream, length=1024*1024)
                written = offset + size
            stream.write(b'\0' * (binary_length - written))
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
