"""Export Kota et al.'s released GS Mini checkpoint for offline OpenCV inference."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np


def convert(checkpoint, output):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import torch

    if hashlib.md5(checkpoint.read_bytes()).hexdigest() != 'b0e1fad707b918c431f3de3061568bcc':
        raise ValueError('Expected the GS Mini checkpoint from Zenodo 18462608')
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    nodes, params = [], []
    previous = 'input'
    for i in range(1,10):
        layer = f'conv{i}'
        w,b = (state[f'{layer}.{k}'].numpy() for k in ('weight','bias'))
        if i<9:
            bn = f'bn{i}.'
            gain = state[bn+'weight'].numpy()/np.sqrt(state[bn+'running_var'].numpy()+1e-5)
            w = w*gain[:,None,None,None]
            b = (b-state[bn+'running_mean'].numpy())*gain+state[bn+'bias'].numpy()
        names = [layer+'_weight',layer+'_bias']
        params.extend(numpy_helper.from_array(val,name) for name,val in zip(names,(w,b)))
        kernel = w.shape[-1]
        nodes.append(helper.make_node('Conv',[previous,*names],[layer],kernel_shape=[kernel]*2,
                                      pads=[kernel//2]*4))
        previous = layer
        if i<9:
            previous = f'relu{i}'
            nodes.append(helper.make_node('Relu',[layer],[previous]))
    def tensor(name,channels):
        return helper.make_tensor_value_info(name,TensorProto.FLOAT,[1,channels,'h','w'])
    graph = helper.make_graph(nodes,'TouchNet GS Mini',[tensor('input',5)],[tensor(previous,2)],params)
    model = helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)])
    onnx.checker.check_model(model)
    onnx.save(model,str(output))


def cnn_gradients(net, rgb, blank, *, origin=(0,0), roi=None):
    if rgb.shape!=blank.shape or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('TouchNet needs corresponding RGB contact and blank images of the same size')
    h,w = rgb.shape[:2]
    y,x = np.indices((h,w),dtype=np.float32)+1
    if roi is not None:
        rx,ry,rw,rh = roi
        x = (x-.5+origin[0]-rx)*(320/rw)+.5
        y = (y-.5+origin[1]-ry)*(240/rh)+.5
    diff = (rgb.astype(np.float32)-blank.astype(np.float32))/255
    blob = np.concatenate((diff.transpose(2,0,1),x[None],y[None]))[None]
    net.setInput(np.ascontiguousarray(blob))
    return net.forward()[0]


def cnn_height(net,rgb,blank):
    return integrate_gradients(*cnn_gradients(net,rgb,blank))


def integrate_gradients(gx,gy):
    h,w = gx.shape
    # Dirichlet Poisson solve by odd extension (sine basis). Match the upstream
    # positive indentation convention. Units depend on the calibration sensor.
    rhs = gx[1:-1,1:-1]-gx[1:-1,:-2]+gy[1:-1,1:-1]-gy[:-2,1:-1]
    odd = np.zeros((2*(h-1),2*(w-1)),np.float32)
    odd[1:h-1,1:w-1] = rhs
    odd[h:,1:w-1] = -rhs[::-1]
    odd[:,w:] = -odd[:,1:w-1][:,::-1]
    fy,fx = np.ogrid[:odd.shape[0],:odd.shape[1]//2+1]
    eigen = 2*np.cos(2*np.pi*fx/odd.shape[1])+2*np.cos(2*np.pi*fy/odd.shape[0])-4
    eigen[0,0] = 1
    spectrum = np.fft.rfft2(odd)
    spectrum /= eigen
    height = -np.fft.irfft2(spectrum,s=odd.shape,axes=(0,1))[:h,:w]
    return np.maximum(height,0).astype(np.float32)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    convert(args.checkpoint,args.output)

