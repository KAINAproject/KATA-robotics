"""Rebuild time-matched display clouds separately from the RGB-only model."""
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag2 import Reader
from kaina_policy.integrations.table_geometry import estimate_frame,rotation_from_camera
from kaina_policy.foreground_pointcloud import depth_rays
from prepare import D,read,digest,Ros2CdrCodec

DEPTH='/camera/center/depth/image_raw'
COLOR='/camera/center/rgb'
META='/kaina/camera/frame_metadata'
MOUNT=Path('/reference/d435_mount.json')
SITE=Path('site')


def streams(c,stamps,codec):
    path=Path('/recordings')/c['session']/'manifest.json'
    cal=None
    if path.exists():
        session=read(path)
        cal=session['cameras']['d435']['calibration']
        pitch=session['runtime_config']['foxglove']['robot_visualization']['cameras']['d435']['down_deg']
        if pitch!=read(MOUNT)['camera']['downDeg']: raise ValueError((path,pitch))
    data={DEPTH:{},COLOR:{}}
    for filename,_ in c['segments']:
        with Reader(Path(filename).parent) as r:
            channels=[ch for ch in r.connections if ch.topic in data or (ch.topic==META and not cal)]
            for ch,t,raw in r.messages(channels,start=int(stamps.min())-50000000,stop=int(stamps.max())+50000001):
                if ch.topic==META:
                    if not cal:
                        msg=json.loads(codec.typestore.deserialize_cdr(raw,ch.msgtype).data)
                        if msg['camera']=='d435':cal=msg['calibration']
                else:
                    data[ch.topic][t]=raw
    return cal,data


def export(c,codec,mount):
    folder=SITE/c['key']
    folder.mkdir(parents=True,exist_ok=True)
    with np.load(D/(c['key']+'.npz')) as a:
        stamps,images=a['stamp'],a['rgb']
    with np.load(D/(c['ref']+'.npz')) as a:
        cv2.imwrite(str(folder/'ref.jpg'),a['rgb'][-1,:,:,::-1])
    cal,data=streams(c,stamps,codec)
    scene=dict(mount=mount.tolist(),table=None,mount_sha256=digest(MOUNT),calibration=cal,
               capture='native v4 fixed mount + recorded color-aligned D435; 50 ms cutoff',frames=[])
    rays=depth_rays(cal,stride=8) if cal else None
    attempts=0
    for i,t in enumerate(stamps):
        cv2.imwrite(str(folder/f'{i}.jpg'),images[i,:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,85])
        entry=dict(depth=False,ns=str(t))
        scene['frames'].append(entry)
        if not cal or not all(data.values()):continue
        td,tr=[min(data[key],key=lambda u:abs(u-int(t))) for key in (DEPTH,COLOR)]
        entry.update(depth_ms=(td-int(t))/1e6,rgb_ms=(tr-int(t))/1e6)
        if max(abs(td-t),abs(tr-t),abs(td-tr))>50000000:continue
        msg=codec.typestore.deserialize_cdr(data[DEPTH][td],'sensor_msgs/msg/Image')
        assert not msg.is_bigendian and msg.encoding.lower() in ('16uc1','mono16')
        assert cal.get('recorded_depth_alignment','color')=='color'
        img=codec.deserialize_compressed_image(data[COLOR][tr])['data']
        rgb=cv2.imdecode(np.frombuffer(img,np.uint8),cv2.IMREAD_COLOR)
        z=np.ndarray((msg.height,msg.width),dtype='<u2',buffer=msg.data,strides=(msg.step,2))[::8,::8]*cal['depth_scale']
        valid=(z>.15)&(z<1.2)&np.isfinite(rays).all(-1)
        points=(rays[valid]*z[valid,None])@mount[:3,:3].T+mount[:3,3]
        keep=np.linspace(0,len(points)-1,min(4096,len(points)),dtype=int)
        packed=np.empty(len(keep),dtype=[('xyz','<i2',(3,)),('rgb','u1',(3,))])
        packed['xyz']=np.rint(points[keep]*1000)
        packed['rgb']=rgb[::8,::8,::-1][valid][keep]
        packed.tofile(folder/f'{i}.bin')
        entry['depth']=bool(len(keep))
        if scene['table'] is None and attempts<5:
            attempts+=1
            try:
                est=estimate_frame(dict(width=msg.width,height=msg.height,depth_step=msg.step,
                         depth_z16=bytes(msg.data),calibration=cal,data=img),mount)
                scene.update(table=np.asarray(est['robot_from_table']).tolist(),table_frame=i)
            except ValueError:
                pass
    (folder/'scene.json').write_text(json.dumps(scene))
    print(c['key'],sum(f['depth'] for f in scene['frames']),len(stamps),bool(scene['table']))


if __name__=='__main__':
    cv2.setNumThreads(1)
    codec=Ros2CdrCodec()
    camera=read(MOUNT)['camera']
    mount=np.eye(4)
    mount[:3,:3]=rotation_from_camera(camera)
    mount[:3,3]=camera['position']
    for c in read(D/'manifest.json')['clips']:
        if c['split']=='test' and not (SITE/c['key']/'scene.json').exists():
            export(c,codec,mount)
