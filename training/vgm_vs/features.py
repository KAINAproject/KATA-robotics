"""Frozen VGGT-Omega RGB pair encoder. No test-time target state, depth or future image."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from vggt_omega.models import VGGTOmega
from prepare import D, SOURCES, digest

WEIGHTS=Path('weights/vggt_omega_1b_512.pt')
SIZE=(144,256)
OUT=Path('features')
SEED=156


def omega():
    with torch.device('meta'):
        model=VGGTOmega(enable_depth=False)
    sd=torch.load(WEIGHTS,map_location='cpu',weights_only=True,mmap=True)
    model.load_state_dict({k:v for k,v in sd.items() if not k.startswith('dense_head.')},strict=True,assign=True)
    model=model.eval().requires_grad_(False).cuda()
    model.aggregator.bfloat16()
    return model


def pairs(d,ref,clip):
    n=clip['count']
    rng=np.random.default_rng(SEED+clip['id'])
    current=d['rgb']
    views=np.broadcast_to(ref[-1:],current.shape)
    ix=np.arange(n)
    goal=np.repeat(d['goal'][None],n,axis=0)
    if clip['split']=='train':
        # Include varying viewpoints and an explicit no-motion example.
        i=rng.choice(n,max(1,n//6),replace=False)
        j=rng.integers(n,size=len(i))
        j[-1]=i[-1]
        views=np.concatenate([views,current[j]])
        goal=np.concatenate([goal,d['palm'][j]])
        ix=np.r_[ix,i]
    return np.stack([views,current[ix]],axis=1),np.linalg.inv(d['palm'][ix])@goal


@torch.no_grad()
def encode(model,images,hook):
    x=torch.from_numpy(images).cuda().flatten(0,1).permute(0,3,1,2).float()/255
    x=F.interpolate(x,size=SIZE,mode='area').reshape(-1,2,3,*SIZE).contiguous()
    out=model(x)
    return hook[0].cpu(),out['camera_and_register_tokens'].cpu().bfloat16()


def main():
    OUT.mkdir(exist_ok=True)
    model=omega()
    hook=[None]
    model.camera_head.camera_branch.register_forward_pre_hook(lambda _,inp:hook.__setitem__(0,inp[0].detach()))
    config=dict(sha256=digest(WEIGHTS),resolution=SIZE,seed=SEED,order=['train_reference','current'],
                source=digest(Path(__file__)),preprocess='RGB 0..1 area, entire unrectified frame')
    config_id=hashlib.sha256(json.dumps(config).encode()).hexdigest()
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    tic=time.time()
    for name in SOURCES:
        file=D/(name+'.json')
        while not file.exists():
            if time.time()-tic>1800:
                raise TimeoutError(name)
            time.sleep(2)
        clips=json.loads(file.read_text())
        refs={c['key']:c for c in clips if c['split']=='train'}
        for c in clips:
            key=c['key']
            dest=OUT/(key+'.pt')
            origin=[config_id,c['sha256'],refs[c['ref']]['sha256']]
            if dest.is_file():
                assert torch.load(dest,weights_only=True)['origin']==origin
                continue
            with np.load(D/(key+'.npz')) as d, np.load(D/(c['ref']+'.npz')) as ref:
                images,delta=pairs(d,ref['rgb'],c)
            z,tokens=zip(*(encode(model,images[i:i+8],hook) for i in range(0,len(images),8)))
            z=torch.cat(z)
            assert torch.isfinite(z).all()
            torch.save(dict(z=z,tokens=torch.cat(tokens),target=torch.from_numpy(delta).float(),origin=origin),
                       dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').rename(dest)
            print(key,len(images),round(time.time()-tic,2))
        (OUT/(name+'.done')).write_text(digest(file))


if __name__=='__main__':
    main()
