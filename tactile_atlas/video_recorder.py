"""Calibrated GelSight video capture and offline frame reconstruction."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
import hashlib
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QWidget,QVBoxLayout,QPushButton,QLabel,QFileDialog

from .native_gel import native_fields,cell_roi,contact_mask
from .native_tiles import windows,extract
from .touchnet import cnn_gradients,integrate_gradients
from .wrinkles import analyze

ROOT=Path(__file__).resolve().parents[1]
SLAM=ROOT.parent/'gelslam_real_time_reconstruction'
CONFIG=SLAM/'src/gelslam/config/config.yaml'
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)


def png(path,array):
    if not cv2.imwrite(str(path),array):
        raise OSError(f'Could not write {path}')


class Recording:
    def __init__(self,folder,frame,regularization,config,full_frame=False):
        self.ffmpeg=shutil.which('ffmpeg')
        if not self.ffmpeg:
            raise RuntimeError('FFmpeg is required')
        self.folder=folder
        folder.mkdir(parents=True)
        h,w=frame.native_rgb.shape[:2]
        self.w,self.h=(w,h) if full_frame else (min(3240,w),min(2380,h))
        self.x,self.y=(w-self.w)//2,(h-self.h)//2
        self.shape=frame.native_rgb.shape
        png(folder/'untouched.png',frame.native_blank[:,:,::-1])
        self.meta=dict(source_wh=[w,h],crop_xywh=[self.x,self.y,self.w,self.h],fps=30,
                       calibration=frame.signature,blank_reference_id=frame.blank_reference_id,
                       regularization=regularization,gelslam_config=str(config),
                       blank_noise_dn=float(getattr(frame,'blank_noise',3.)))
        self.write_meta()
        self.queue=queue.Queue(maxsize=4)
        self.lock=threading.Lock()
        self.start=time.monotonic()
        self.end=None
        self.dropped=0
        self.first=frame.native_rgb

    def write_meta(self):
        (self.folder/'recording.json').write_text(json.dumps(self.meta,indent=2),encoding='utf8')

    def receive(self,rgb):
        with self.lock:
            if self.end is not None:
                return
            if rgb.shape!=self.shape:
                self.end=time.monotonic()
                return
            try:
                self.queue.put_nowait((time.monotonic(),rgb))
            except queue.Full:
                self.dropped+=1

    def stop(self):
        with self.lock:
            if self.end is None:
                self.end=time.monotonic()

    def encode(self):
        cmd=[self.ffmpeg,'-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size',
             f'{self.w}x{self.h}','-framerate','30','-i','pipe:0','-c:v','ffv1','-level','3',
             '-pix_fmt','bgr0',str(self.folder/'recording.mkv')]
        count=0
        received=1
        def crop(rgb):
            return np.ascontiguousarray(rgb[self.y:self.y+self.h,self.x:self.x+self.w])
        current=crop(self.first)
        with (self.folder/'encoder.log').open('wb') as log, subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log,creationflags=FLAGS) as proc:
            try:
                while True:
                    try:
                        stamp,rgb=self.queue.get(timeout=.04)
                    except queue.Empty:
                        stamp=self.end if self.end is not None else time.monotonic()
                        rgb=None
                    target=max(1,math.ceil((stamp-self.start)*30))
                    while count<target:
                        proc.stdin.write(current.data)
                        count+=1
                    if rgb is not None:
                        current=crop(rgb)
                        received+=1
                    elif self.end is not None and self.queue.empty() and count>=math.ceil((self.end-self.start)*30):
                        break
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f'Encoding failed. See {self.folder}/encoder.log')
        self.meta.update(frames=count,received_camera_frames=received,queue_drops=self.dropped,duration_s=(self.end-self.start))
        self.write_meta()


def mesh(folder,meta):
    runner=SLAM/'native_realtime/run_windows.ps1'
    env=runner.parent/'.runtime/env/python.exe'
    config=Path(meta['gelslam_config'])
    replay=folder/'gelslam-replay'
    replay.mkdir(exist_ok=True)
    target=folder/'mesh'
    if target.exists():
        target=folder/('mesh-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    with (folder/'gelslam.log').open('wb') as log:
        subprocess.run([str(env),str(Path(__file__).with_name('video_replay.py')),str(folder),str(config)],
                       check=True,stdout=log,stderr=subprocess.STDOUT,creationflags=FLAGS)
        subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(runner),
                        '--mode','replay','--data-dir',str(replay),'--config',str(config),'--headless',
                        '--output-dir',str(target)],check=True,stdout=log,stderr=subprocess.STDOUT,creationflags=FLAGS)
        if not (target/'reconstructed_mesh.ply').is_file():
            raise OSError('GelSLAM completed without a mesh')


def recover_frames(folder):
    """Decode complete timeline frames, retaining partial progress and sharing identical PNGs."""
    frames=folder/'frames'
    frames.mkdir(exist_ok=True)
    meta=json.loads((folder/'recording.json').read_text())
    w,h=meta['crop_xywh'][2:]
    seen={}
    count=0
    cmd=['ffmpeg','-nostdin','-v','error','-i',str(folder/'recording.mkv'),'-map','0:v:0',
         '-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1']
    with (folder/'frame-recovery.log').open('wb') as log, subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log,creationflags=FLAGS) as dec:
        try:
            while True:
                raw=dec.stdout.read(w*h*3)
                if len(raw)!=w*h*3:break
                count+=1
                digest=hashlib.sha256(raw).digest()
                dst=frames/f'{count:08d}.png'
                if not dst.exists():
                    if digest in seen:
                        try:
                            os.link(seen[digest],dst)
                            continue
                        except OSError:
                            pass
                    if shutil.disk_usage(folder).free < 512*1024**2 + len(raw):
                        raise OSError(f'Frame recovery paused for disk space at {dst.name}')
                    tmp=dst.with_suffix('.part.png')
                    png(tmp,np.frombuffer(raw,np.uint8).reshape(h,w,3))
                    tmp.replace(dst)
                seen[digest]=dst
        finally:
            dec.stdout.close()
            if dec.poll() is None and sys.exc_info()[0] is not None:dec.terminate()
        code=dec.wait()
    if not count or code:
        raise RuntimeError(f'Decoder returned {code} after {count} frames; see frame-recovery.log')
    (folder/'frame-recovery.json').write_text(json.dumps(dict(frames=count,distinct_pixel_arrays=len(seen)),indent=2))
    return frames


def process(folder, frames=None):
    meta=json.loads((folder/'recording.json').read_text())
    frames=recover_frames(folder) if frames is None else frames
    mesh_error=''
    if not any(folder.glob('mesh*/reconstructed_mesh.ply')):
        try:
            mesh(folder,meta)
        except (OSError,subprocess.CalledProcessError) as e:
            mesh_error=str(e)
    blank=cv2.cvtColor(cv2.imread(str(folder/'untouched.png')),cv2.COLOR_BGR2RGB)
    x,y,w,h=meta['crop_xywh']
    network=cv2.dnn.readNetFromONNX(str(ROOT/'research/py3dcal/gsmini.onnx'))
    roi=cell_roi(blank.shape)
    for name in ('normals','depth','wrinkles'):
        (folder/name).mkdir(exist_ok=True)
    previous=None
    for path in sorted(frames.glob('*.png')):
        maskpath=folder/'wrinkles'/path.name
        digest=hashlib.sha256(path.read_bytes()).digest()
        products=[folder/'normals'/path.name,folder/'depth'/f'{path.stem}.npy',folder/'depth'/path.name,maskpath]
        if maskpath.exists():
            previous=(digest,products) if all(p.exists() for p in products) else None
            continue
        if previous and previous[0]==digest:
            for src,dst in zip(previous[1],products):
                if not dst.exists():
                    try:
                        os.link(src,dst)
                    except OSError:
                        shutil.copyfile(src,dst)
            continue
        if shutil.disk_usage(folder).free < 512*1024**2+w*h*16:
            raise OSError(f'Map processing paused for disk space at {path.name}')
        raw=cv2.imread(str(path))
        rgb=blank.copy()
        rgb[y:y+h,x:x+w]=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
        depth,normals=native_fields(rgb,blank,ROOT/'vendor/gelsight/gelsight_p5/models/nnmini_mlp_weights.bin',meta['regularization'])
        np.save(folder/'depth'/f'{path.stem}.npy',depth[y:y+h,x:x+w])
        z=depth[y:y+h,x:x+w]
        lo,hi=np.percentile(z,[1,99])
        png(folder/'depth'/path.name,np.uint16(np.clip((z-lo)/max(hi-lo,1e-8),0,1)*65535))
        png(folder/'normals'/path.name,np.uint8((normals[y:y+h,x:x+w,::-1].clip(-1,1)+1)*127.5))
        gx,gy=np.empty((2,h,w),np.float32)
        source=rgb[y:y+h,x:x+w]
        ref=blank[y:y+h,x:x+w]
        for box in windows(w,h):
            a,b,c,d=box
            slopes=cnn_gradients(network,extract(source,box),extract(ref,box),origin=(x+a,y+b),roi=roi)
            gx[b:b+d,a:a+c],gy[b:b+d,a:a+c]=slopes[:,:d,:c]
        height=integrate_gradients(gx*(320/roi[2]),gy*(240/roi[3]))
        contact=contact_mask(source,ref,meta.get('blank_noise_dn',3.))
        mask,_=analyze(height,14*w/roi[2],10*h/roi[3],contact)
        temp=maskpath.with_suffix('.tmp.png')
        png(temp,mask.astype(np.uint8)*255)
        temp.replace(maskpath)
        previous=digest,products
    return 'Maps complete. '+('GelSLAM: '+mesh_error if mesh_error else 'GelSLAM mesh saved.')


class RecorderWindow(QWidget):
    def __init__(self,sensors):
        super().__init__()
        self.setWindowTitle('GelSight video recorder')
        self.sensors=sensors
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.rec=self.job=None
        self.config=CONFIG
        layout=QVBoxLayout(self)
        self.status=QLabel('Calibrate the untouched gel in Live sensors.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        for label,callback in [('Calibrate untouched gel',sensors.calibrate),('Choose GelSLAM calibration YAML',self.choose),
                               ('Start recording',self.start_recording),('Stop and process',self.stop_recording)]:
            b=QPushButton(label)
            b.clicked.connect(callback)
            layout.addWidget(b)
            if label.startswith('Start'): self.start_button=b
            if label.startswith('Stop'): self.stop_button=b
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(150)
        self.tick()

    def choose(self):
        name,_=QFileDialog.getOpenFileName(self,'GelSLAM sensor calibration',str(self.config.parent),'YAML (*.yaml *.yml)')
        if name:self.config=Path(name)

    def ready(self):
        f=self.sensors.latest
        return f is not None and f.calibrated and f.native_blank is not None and f.native_rgb is not None and time.monotonic()-f.stamp<2

    def start_recording(self):
        if self.job or not self.ready():return
        try:
            folder=ROOT/'captures/videos'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            self.rec=Recording(folder,self.sensors.latest,self.sensors.regularization.value()*.0005,self.config)
            self.revision=self.sensors.revision
            self.folder=folder
            self.sensors.record_sink=self.rec.receive
            self.job=self.pool.submit(self.finish_session,self.rec)
            self.status.setText(f'Recording to {folder}')
        except Exception as e:
            self.status.setText(str(e))

    @staticmethod
    def finish_session(recording):
        recording.encode()
        return process(recording.folder)

    def stop_recording(self):
        if self.rec:
            self.sensors.record_sink=None
            self.rec.stop()
            self.status.setText('Finalizing video…')

    def tick(self):
        if self.rec and self.rec.end is None and (self.sensors.revision!=self.revision or
                self.sensors.blank_folder is None or self.sensors.blank_folder.name!=self.rec.meta['blank_reference_id']):
            self.stop_recording()
        if self.job and self.job.done():
            try:
                result=self.job.result()
                self.rec=self.job=self.sensors.record_sink=None
                self.status.setText(result)
            except Exception as e:
                self.rec=self.job=self.sensors.record_sink=None
                self.status.setText(str(e))
        self.start_button.setEnabled(not self.job and self.ready())
        self.stop_button.setEnabled(bool(self.rec and self.rec.end is None))
        if self.rec and self.rec.end is not None:
            self.status.setText(f'Finalizing and processing offline in {self.folder}')

    def closeEvent(self,event):
        if self.rec and self.rec.end is None:self.stop_recording()
        event.accept()


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--process',type=Path,help='Resume offline work on an existing recording')
    args=p.parse_args()
    if args.process:
        print(process(args.process.resolve()))
        return
    from PySide6.QtWidgets import QApplication
    from .grid_views import SensorWindow
    app=QApplication(sys.argv)
    sensors=SensorWindow()
    window=RecorderWindow(sensors)
    sensors.set_machine(None)
    sensors.show()
    window.show()
    app.aboutToQuit.connect(window.stop_recording)
    app.aboutToQuit.connect(sensors.shutdown)
    app.exec()


if __name__=='__main__':
    main()
