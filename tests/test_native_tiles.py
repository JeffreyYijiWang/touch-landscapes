import hashlib
import json

import numpy as np
from PIL import Image

from tactile_atlas.native_tiles import export,windows
from tactile_atlas.touchnet import cnn_gradients


def test_reassemble_nonmultiple_size_without_resampling(tmp_path):
    source=np.random.default_rng(7).integers(0,256,(243,647,3),dtype=np.uint8)
    path=tmp_path/'source.png'
    Image.fromarray(source).save(path)
    export(path,tmp_path/'pack')
    folder=tmp_path/'pack'/'source'
    manifest=json.loads((folder/'tiles.json').read_text())
    assert manifest['decoded_sha256']==hashlib.sha256(source).hexdigest()
    restored=np.empty_like(source)
    for tile in manifest['tiles']:
        x,y,w,h=tile['source_xywh']
        img=np.array(Image.open(folder/tile['file']))
        assert img.shape==(240,320,3)
        restored[y:y+h,x:x+w]=img[:h,:w]
        assert np.array_equal(img[-1,-1],source[y+h-1,x+w-1])
    assert np.array_equal(restored,source)
    assert list(windows(3400,2400))[-1]==(3200,2160,200,240)
    assert list(windows(3280,2464))[-1]==(3200,2400,80,64)


def test_xy_features_advance_in_camera_coordinates():
    class Net:
        def setInput(self,data):
            self.data=data
        def forward(self):
            return self.data[:,3:]
    net=Net()
    rgb=np.zeros((240,320,3),np.uint8)
    a=cnn_gradients(net,rgb,rgb,origin=(0,0),roi=(0,0,640,480))
    b=cnn_gradients(net,rgb,rgb,origin=(320,240),roi=(0,0,640,480))
    assert b[0,0,0]==a[0,0,-1]+.5
    assert b[1,0,0]==a[1,-1,0]+.5
