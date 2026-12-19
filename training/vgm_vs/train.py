"""Supervised metric adaptation of VGGT-Omega's camera head + EE-from-camera."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from vggt_omega.models.heads import CameraHead
from vggt_omega.utils.rotation import quat_to_mat

from features import OUT, WEIGHTS, SEED
from prepare import D, digest, read

GROUPS={'chasen':['chasen','pickup-chasen'],'chakin':['chakin'],'kettle':['kettle'],
        'right-bowl':['right-cup','tall-tea-bowl','flat-tea-bowl'],
        'left-bowl':['left-cup','left-bowl-approach']}
MODELS=Path('models')
BATCH=64
STAGES=[('branch',60,0.00014),('head',12,0.000005)]


class Servo(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.device('meta'):
            self.head=CameraHead()
        sd=torch.load(WEIGHTS,map_location='cpu',mmap=True,weights_only=True)
        self.head.load_state_dict({k.removeprefix('camera_head.'):v for k,v in sd.items()
                                   if k.startswith('camera_head.')},assign=True,strict=True)
        # Quaternion (xyzw), translation in 10 cm units. Initialized at identity.
        self.extrinsic=nn.Parameter(torch.tensor([0.,0.,0.,1.,0.,0.,0.]))

    def forward(self,x):
        if x.ndim==3:
            y=self.head.camera_branch(x)
        else:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=self.head([x],x.shape[2])
        # Avoid TF32 rounding of the small SE(3) products during export.
        y=y.float() if self.training else y.double()
        # Omega returns camera-from-world. Pair order is goal, current.
        r=quat_to_mat(y[...,3:7])
        t=y[...,:3,None]*.10
        rc=r[:,1]@r[:,0].mT
        tc=t[:,1]-rc@t[:,0]
        a=quat_to_mat(self.extrinsic[:4].to(y))
        b=self.extrinsic[4:,None].to(y)*.10
        re=a@rc@a.mT
        te=a@tc+b-re@b
        return torch.cat((re,te),dim=-1)


def files_for(names):
    clips=[]
    for name in names:
        done=OUT/(name+'.done')
        start=time.time()
        while not done.exists():
            if time.time()-start>1800: raise TimeoutError(name)
            time.sleep(2)
        p=D/(name+'.json')
        assert done.read_text()==digest(p)
        clips.extend(read(p))
    return clips


def tensors(clips,split):
    xx=[]
    refs={c['key']:c['sha256'] for c in clips if c['split']=='train'}
    for c in clips:
        if c['split']!=split: continue
        f=torch.load(OUT/(c['key']+'.pt'),map_location='cpu',weights_only=True)
        assert f['origin'][1:]==[c['sha256'],refs[c['ref']]]
        assert (len(f['z'])==c['count'] or split=='train')
        xx.append(f)
    return tuple(torch.cat([i[k] for i in xx]).cuda() for k in ('z','tokens','target'))


def errors(pred,gt):
    pos=torch.linalg.vector_norm(pred[:,:,3]-gt[:,:3,3],dim=1)
    # Frobenius norm gives the sign-invariant quaternion loss 1 - dot(q1,q2)^2.
    rot2=(pred[:,:,:3]-gt[:,:3,:3]).square().sum((1,2))/8
    return pos,rot2


@torch.no_grad()
def evaluate(model,x,gt):
    pred=torch.cat([model(batch) for batch in x.split(BATCH)])
    pos,r2=errors(pred,gt)
    mm=1000*pos
    deg=torch.rad2deg(2*torch.asin(r2.clamp(0,1).sqrt()))
    return (mm.mean()+deg.mean()*2).item(),mm.mean().item(),deg.mean().item()


def train(name,clips):
    torch.manual_seed(SEED)
    model=Servo().cuda()
    tr=tensors(clips,'train')
    dv=tensors(clips,'dev')
    config=dict(schema='vgm-vs-kata-v1',group=name,seed=SEED,batch=BATCH,
                stages=STAGES,score='dev mean mm + 2 * mean deg',optimizer='AdamW',
                target='inverse(palm_at_wrist) @ measured_goal_SE3',units='m',
                train_pairs=len(tr[0]),dev_frames=len(dv[0]),encoder=read(OUT/'config.json'),
                git=os.environ['SOURCE_GIT'],dirty=int(os.environ['SOURCE_DIRTY']),
                image=os.environ['IMAGE_ID'],torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                train_sha=digest(Path(__file__)),splits={k:[c['key'] for c in clips if c['split']==k]
                for k in ('train','dev','test')},data={c['source']:digest(D/(c['source']+'.json')) for c in clips})
    path=MODELS/(name+'.pt')
    start=time.time()
    history=[]
    best=math.inf
    for stage,epochs,lr in STAGES:
        full=stage=='head'
        model.head.requires_grad_(full)
        model.head.camera_branch.requires_grad_()
        x,gt=tr[int(full)],tr[-1]
        opt=torch.optim.AdamW([{'params':[p for p in model.head.parameters() if p.requires_grad],'lr':lr},
                               {'params':[model.extrinsic],'lr':.003 if not full else .0003,'weight_decay':0.}],
                              weight_decay=.01,fused=True)
        for epoch in range(1,epochs+1):
            scale=min(1,epoch/3)*(.1+.9*(1+math.cos(math.pi*epoch/epochs))/2)
            for g in opt.param_groups:
                g['lr']=g.setdefault('base',g['lr'])*scale
            model.train()
            for ids in torch.randperm(len(x),device='cuda').split(BATCH):
                p,r2=errors(model(x[ids]),gt[ids])
                loss=((p/.15).square()+r2/.16).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            model.eval()
            score,mm,deg=evaluate(model,dv[int(full)],dv[-1])
            if not math.isfinite(score): raise ValueError('nonfinite loss')
            row=dict(stage=stage,epoch=epoch,score=score,dev_mm=mm,dev_deg=deg)
            history.append(row)
            if epoch==1 or epoch%5==0:
                print(name,stage,epoch,round(mm,2),round(deg,2),round(time.time()-start,1))
            if score<best:
                best=score
                selected=row
                weights={k:v.detach().clone() for k,v in model.state_dict().items()
                         if full or k=='extrinsic' or k.startswith('head.camera_branch.')}
        if not full:
            model.head.camera_branch.load_state_dict({k.split('camera_branch.')[1]:v for k,v in weights.items()
                                                      if k.startswith('head.camera_branch.')},strict=True)
            model.extrinsic.data.copy_(weights['extrinsic'])
    torch.save(dict(config=config,selected=selected,state=weights),path)
    (MODELS/(name+'.json')).write_text(json.dumps(dict(config=config,history=history,
                     selected=selected,sha256=digest(path)),indent=2))
    print('selected',name,selected)


def restore(name):
    path=MODELS/(name+'.pt')
    report=read(MODELS/(name+'.json'))
    assert digest(path)==report['sha256']
    d=torch.load(path,weights_only=True,map_location='cpu')
    assert d['selected']==report['selected']
    model=Servo().cuda()
    st=d['state']
    if d['selected']['stage']=='branch':
        assert set(st)=={k for k in model.state_dict() if k=='extrinsic' or k.startswith('head.camera_branch.')}
        st={**model.state_dict(),**st}
    model.load_state_dict(st,strict=True)
    return model.eval(),d['selected']['stage']=='head'


if __name__=='__main__':
    MODELS.mkdir(exist_ok=True)
    assert digest(WEIGHTS)==read(OUT/'config.json')['sha256']
    for name,names in GROUPS.items():
        clips=files_for(names)
        if not (MODELS/(name+'.json')).exists():
            train(name,clips)
