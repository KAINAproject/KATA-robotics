"""Cache spatial VGGT-Omega wrist descriptors; no depth or target state used."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from features import omega, D, OUT, WEIGHTS
from prepare import read, digest, checked

REV=Path('refit')
CACHE=REV/'spatial'


@torch.no_grad()
def patches(encoder, frames):
    img=torch.from_numpy(frames).cuda().permute(0,3,1,2).float()/255.
    img=F.interpolate(img,(224,400),mode='area')
    rgb=F.interpolate(img,(36,64),mode='area')
    img=(img-encoder._resnet_mean.view(1,3,1,1))/encoder._resnet_std.view(1,3,1,1)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        tokens=encoder.patch_embed(img.contiguous())['x_norm_patchtokens']
    p=tokens.float().view(len(img),14,25,-1)
    p=F.normalize(p,dim=-1).permute(0,3,1,2)
    return torch.cat([F.adaptive_avg_pool2d(p,(7,12)).flatten(1),rgb.flatten(1)],1).half().cpu()


def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    cfg=read(OUT/'config.json')
    checked(WEIGHTS,cfg['sha256'])
    encoder=omega().aggregator
    m=read(D/'manifest.json')
    tic=time.time()
    for c in sorted(m['clips'],key=lambda x:x['split']=='test'):
        path=CACHE/(c['key']+'.pt')
        if path.exists():continue
        with np.load(checked(D/(c['key']+'.npz'),c['sha256'])) as a:
            images=a['rgb']
        data=torch.cat([patches(encoder,images[i:i+16]) for i in range(0,len(images),16)])
        assert len(data)==c['count'] and torch.isfinite(data).all()
        torch.save(dict(data=data,origin=c['sha256'],encoder=cfg['sha256']),path.with_suffix('.tmp'))
        path.with_suffix('.tmp').rename(path)
        print(c['key'],c['split'],len(data),round(time.time()-tic,1))
    (CACHE/'config.json').write_text(json.dumps(dict(sha256=digest(Path(__file__)),
        dataset=digest(D/'manifest.json'),encoder=cfg['sha256'],shape=[224,400],pool=[7,12])))


if __name__=='__main__':
    main()
