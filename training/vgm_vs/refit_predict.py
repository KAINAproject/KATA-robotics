"""Offline RGB and optional palm pose inference for the VGM-VS refit."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from features import D, WEIGHTS, encode, omega
from prepare import read, checked
from refit import REV, TRAIN, descriptors, groups
from dual import ComparisonHead
from spatial import patches


class RecordedServo:
    def __init__(self):
        cfg=read(TRAIN/'selection.json')
        checked(WEIGHTS,cfg['weights_sha'])
        self.prior=read(TRAIN/'prior.json')
        checked(TRAIN/'selection.json',self.prior['selection_sha256'])
        self.encoder=omega()
        self.hook=[None]
        self.encoder.camera_head.camera_branch.register_forward_pre_hook(
            lambda _,x:self.hook.__setitem__(0,x[0].detach()))
        self.refs=groups(read(D/'manifest.json'))
        self.ref=None

    def select(self,ref):
        if self.ref==ref:return
        c,=[c for c in self.refs[ref] if c['key']==ref and c['split']=='train']
        with np.load(checked(D/(ref+'.npz'),c['sha256'])) as a:
            self.image=a['rgb'][-1]
        self.model=ComparisonHead(ref)
        self.ref=ref

    @torch.no_grad()
    def infer(self,rgb,palm=None):
        if rgb.shape[1:]!=(288,512,3) or rgb.dtype!=np.uint8:
            raise ValueError('Expected a batch of 512x288 RGB uint8 images')
        if palm is not None and palm.shape!=(len(rgb),4,4):
            raise ValueError('One native v4 palm transform per image is required')
        pair=np.stack([np.broadcast_to(self.image,rgb.shape),rgb],axis=1)
        z=torch.cat([encode(self.encoder,pair[i:i+8],self.hook)[0] for i in range(0,len(rgb),8)])
        p=torch.cat([patches(self.encoder.aggregator,rgb[i:i+16]) for i in range(0,len(rgb),16)])
        return self.model.predict(descriptors(z,p),palm)

def check(servo):
    results={}
    for ref,clips in servo.refs.items():
        c=next(c for c in clips if c['split']=='test')
        servo.select(ref)
        with np.load(D/(c['key']+'.npz')) as d:
            current=d['palm'][:16]
            out=servo.infer(d['rgb'][:16],current)
        info={'count':len(current)}
        with np.load(REV/'open_loop'/(c['key']+'.npz')) as recorded:
            for name,delta in out.items():
                p=current@delta
                q=recorded[name][:len(p)]
                pos=np.linalg.norm(p[:,:3,3]-q[:,:3,3],axis=1)*1000
                rot=Rotation.from_matrix(p[:,:3,:3]@q[:,:3,:3].transpose(0,2,1)).magnitude()*180/np.pi
                info[name]=dict(max_mm=float(pos.max()),max_deg=float(rot.max()))
        identity=servo.infer(servo.image[None])['rgb'][0]
        info['same_image_mm']=float(np.linalg.norm(identity[:3,3])*1000)
        results[c['key']]=info
        print(c['key'],info)
    (REV/'rgb-replay.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--ref')
    p.add_argument('--image',type=Path)
    p.add_argument('--palm',type=Path,help='Optional JSON 4x4 unscaled native-v4 palm pose, metres')
    args=p.parse_args()
    if args.check:
        check(RecordedServo())
    else:
        if not args.ref or not args.image:p.error('Provide --image and --ref')
        servo=RecordedServo()
        servo.select(args.ref)
        rgb=cv2.resize(cv2.imread(str(args.image)),(512,288),interpolation=cv2.INTER_AREA)[:,:,::-1]
        pose=np.array(read(args.palm),float)[None] if args.palm else None
        print(json.dumps({k:v[0].tolist() for k,v in servo.infer(rgb[None],pose).items()}))
