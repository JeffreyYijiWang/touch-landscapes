"""Run inside the sibling GelSLAM environment to use its own camera preprocessing."""
import json
from pathlib import Path
import sys
import cv2
import yaml
from gs_sdk.gs_device import resize_crop

def prepare(folder,config):
    cfg=yaml.safe_load(config.read_text())['device_config']
    size=(cfg['imgw'],cfg['imgh'])
    blank=cv2.imread(str(folder/'untouched.png'))
    meta=json.loads((folder/'recording.json').read_text())
    x,y,w,h=meta['crop_xywh']
    if blank.shape[1::-1]!=(cfg['raw_imgw'],cfg['raw_imgh']):
        raise ValueError('Recorded sensor dimensions differ from the GelSLAM calibration')
    path=folder/'gelslam-replay/gelsight.avi'
    video=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'FFV1'),30,size)
    if not video.isOpened():raise OSError(path)
    try:
        untouched=resize_crop(blank,*size)
        for _ in range(10):video.write(untouched)
        source=cv2.VideoCapture(str(folder/'recording.mkv'))
        frames=0
        try:
            while True:
                ok,image=source.read()
                if not ok:break
                raw=blank.copy()
                raw[y:y+h,x:x+w]=image
                video.write(resize_crop(raw,*size))
                frames+=1
        finally:
            source.release()
        if not frames:
            raise ValueError('Recording contains no decodable frames')
    finally:
        video.release()

if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
