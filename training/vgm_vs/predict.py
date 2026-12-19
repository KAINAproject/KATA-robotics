"""Offline pair inference. Outputs current-palm-from-target; no robot integration."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from features import D, WEIGHTS, OUT, omega, encode
from prepare import checked, read
from train import GROUPS, MODELS, BATCH, restore


class WristServo:
    def __init__(self):
        config=read(OUT/'config.json')
        checked(WEIGHTS,config['sha256'])
        self.encoder=omega()
        self.hook=[None]
        self.encoder.camera_head.camera_branch.register_forward_pre_hook(
            lambda _,x:self.hook.__setitem__(0,x[0].detach()))
        self.name=None

    def select(self,name):
        if name!=self.name:
            assert read(MODELS/(name+'.json'))['config']['encoder']==read(OUT/'config.json')
            self.model,self.full=restore(name)
            self.name=name

    @torch.no_grad()
    def predict(self,ref,current):
        if ref.shape!=(288,512,3) or current.ndim!=4 or current.shape[1:]!=ref.shape:
            raise ValueError('Expected 512x288 RGB images')
        images=np.stack([np.broadcast_to(ref,current.shape),current],axis=1)
        # Match the encoder and head batch sizes used in the recording report.
        chunks=[encode(self.encoder,images[i:i+8],self.hook) for i in range(0,len(images),8)]
        features=torch.cat([chunk[int(self.full)] for chunk in chunks]).cuda()
        mats=np.tile(np.eye(4),(len(images),1,1))
        mats[:,:3]=torch.cat([self.model(x) for x in features.split(BATCH)]).cpu().numpy()
        return mats


def validate(servo,clips):
    checks={}
    for group in GROUPS:
        servo.select(group)
        for source in GROUPS[group]:
            c=next(v for v in clips if v['source']==source and v['split']=='test')
            with np.load(D/(c['ref']+'.npz')) as ref, np.load(D/(c['key']+'.npz')) as raw:
                pred=servo.predict(ref['rgb'][-1],raw['rgb'][:BATCH])
            with np.load(Path('open_loop')/(c['key']+'.npz')) as saved:
                diff=np.abs(saved['delta'][:BATCH]-pred).max()
                np.testing.assert_allclose(pred,saved['delta'][:BATCH],atol=1e-5)
            checks[c['key']]=float(diff)
            print(c['key'],diff)
    Path('rgb-check.json').write_text(json.dumps(checks,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--ref',help='Key of a training reference, e.g. chasen-1006')
    parser.add_argument('--image',type=Path,help='Current RGB JPEG in the mounted run directory')
    args=parser.parse_args()
    clips=read(D/'manifest.json')['clips']
    if args.check:
        validate(WristServo(),clips)
    else:
        if not args.image or not args.ref:parser.error('Provide --ref and --image')
        c,=[v for v in clips if v['ref']==v['key']==args.ref and v['split']=='train']
        group,=[g for g,sources in GROUPS.items() if c['source'] in sources]
        servo=WristServo()
        servo.select(group)
        rgb=cv2.resize(cv2.imread(str(args.image)),(512,288),interpolation=cv2.INTER_AREA)[:,:,::-1]
        with np.load(checked(D/(args.ref+'.npz'),c['sha256'])) as a:
            delta=servo.predict(a['rgb'][-1],rgb[None])[0]
        print(json.dumps(dict(group=group,reference=args.ref,current_palm_from_target_m=delta.tolist())))
