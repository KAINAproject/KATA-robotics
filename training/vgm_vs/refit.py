"""Reference-specific, zero-at-reference kernel heads on frozen VGGT-Omega features."""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from prepare import D, read, digest, checked
from features import OUT
from spatial import CACHE, REV

# Mixture of the camera pair, local spatial features, low-frequency color, and optional FK.
MIXES = {
    'camera': (.9,.1,0,0),
    'spatial': (.1,.75,.15,0),
    'color': (.1,.2,.7,0),
    'balanced': (.45,.4,.15,0),
    'state25': (.15,.4,.2,.25),
    'state60': (.1,.2,.1,.6),
    'add05': (.1,.75,.15,.05),
    'add25': (.1,.75,.15,.25),
    'add1': (.1,.75,.15,1.),
    'add5': (.1,.75,.15,5.),
    'state90': (.02,.05,.03,.9),
}
VARIANTS=['rgb','fusion']
SEED=156
TRAIN=REV/'models'
_MANIFEST=D/'manifest.json'


def features(clip):
    n=clip['count']
    name=clip['key']+'.pt'
    src=torch.load(OUT/name,weights_only=True,map_location='cpu')
    spatial=torch.load(CACHE/name,weights_only=True,map_location='cpu')
    assert src['origin'][1]==clip['sha256']==spatial['origin']
    assert spatial['encoder']==read(OUT/'config.json')['sha256']
    return descriptors(src['z'][:n],spatial['data'])


def descriptors(z,spatial):
    return [z.float().flatten(1),spatial[:,:-6912].float(),spatial[:,-6912:].float()]


def pose_descriptor(p):
    return torch.tensor(np.c_[p[:,:3,3]*10,p[:,:3,:3].reshape(len(p),9)*.85],dtype=torch.float32)


def batch(clips):
    data=[features(c) for c in clips]
    x=[torch.cat(col) for col in zip(*data)]
    palms=[]
    for c in clips:
        with np.load(D/(c['key']+'.npz')) as a:
            palms.append(a['palm'])
    curr=np.concatenate(palms)
    return x+[pose_descriptor(curr)],curr


def labels(clips,palm):
    ends=[]
    for c in clips:
        with np.load(D/(c['key']+'.npz')) as a:
            ends.append(np.broadcast_to(a['goal'],(c['count'],4,4)))
    mat=np.linalg.inv(palm)@np.concatenate(ends)
    return np.c_[mat[:,:3,3]*1000,Rotation.from_matrix(mat[:,:3,:3]).as_rotvec()]


def transforms(y):
    m=np.broadcast_to(np.eye(4),(len(y),4,4)).copy()
    m[:,:3,3]=y[:,:3]*.001
    m[:,:3,:3]=Rotation.from_rotvec(y[:,3:]).as_matrix()
    return m


def grams(x,probes,anchor,scales=None):
    # Project relative to the fixed training reference. No test-set statistics.
    mats=[]
    norms=[]
    for j,(a,b) in enumerate(zip(x,probes)):
        base=a[anchor].cuda()
        aa=a.cuda()-base
        bb=b.cuda()-base
        scale=aa.square().sum(1).mean().item() if scales is None else scales[j]
        scale=max(scale,1e-8)
        norms.append(scale)
        a2=aa.square().sum(1).double().cpu().numpy()/scale
        b2=bb.square().sum(1).double().cpu().numpy()/scale
        g=(bb@aa.T).double().cpu().numpy()/scale
        mats.append((g,b2[:,None],a2[None,:]))
    return mats,norms


def kernel(components,mix,width):
    # Project out the kernel vector at the anchor: k(anchor,x) is exactly zero.
    if mix.startswith('add'):
        # A separate linear term can still generalize when a new background
        # makes the visual RBF small. Its gain is selected on dev recordings.
        return kernel(components[:3],'spatial',width)+MIXES[mix][-1]*components[3][0]
    g,b,a=[sum(w*c[k] for w,c in zip(MIXES[mix],components) if w) for k in range(3)]
    if width==0:
        return g
    # Stable form of exp(-||x-y||²/w) - exp(-(||x||² + ||y||²)/w).
    return np.exp(-np.maximum(0,b+a-2*g)/width)-np.exp(-(b+a)/width)


def variants(mode):
    for mix,weights in MIXES.items():
        if bool(weights[3])!=(mode=='fusion'):continue
        for width in (0.,.5,2.,8.):
            for ridge in (.001,.03,.3):
                yield mix,width,ridge


def solve(train,y,mix,width,ridge):
    k=kernel(train,mix,width)
    # Increase weight near a demonstrated goal and limit influence of repeated far frames.
    weight=1+3*np.exp(-(np.linalg.norm(y[:,:3],axis=1)/25)**2)
    k.flat[::len(k)+1]+=ridge/weight
    return np.linalg.solve(k,y)


def score(y,gt):
    err=np.linalg.norm(y[:,:3]-gt[:,:3],axis=1)
    near=np.linalg.norm(gt[:,:3],axis=1)<=30
    deg=np.rad2deg((Rotation.from_rotvec(y[:,3:]).inv()*Rotation.from_rotvec(gt[:,3:])).magnitude())
    close=float(err[near].mean() if near.any() else err.mean())
    return np.array([err.mean(),close,np.quantile(err,.95),deg.mean()])


def rank(row):
    return float(row @ np.array([1,1.5,.25,1]))


def groups(manifest):
    routing=defaultdict(list)
    for c in manifest['clips']:
        routing[c['ref']].append(c)
    return routing


def train():
    torch.backends.cuda.matmul.allow_tf32=False
    TRAIN.mkdir(exist_ok=True,parents=True)
    manifest=read(_MANIFEST)
    checked(_MANIFEST,read(Path('open_loop/summary.json'))['dataset_sha256'])
    table={mode:defaultdict(list) for mode in VARIANTS}
    perref={}
    payload={}
    for ref,clips in groups(manifest).items():
        train_clips=[c for c in clips if c['split']=='train']
        dev=[c for c in clips if c['split']=='dev']
        assert train_clips[0]['key']==ref
        for c in train_clips+dev:
            checked(D/(c['key']+'.npz'),c['sha256'])
        anchor=train_clips[0]['count']-1
        x,p=batch(train_clips)
        y=labels(train_clips,p)
        base,scales=grams(x,x,anchor)
        payload[ref]=(base,y,train_clips,scales,anchor)
        if not dev:continue
        other,q=batch(dev)
        gt=labels(dev,q)
        probe,_=grams(x,other,anchor,scales)
        perref[ref]={}
        for mode in VARIANTS:
            local={}
            for params in variants(mode):
                coef=solve(base,y,*params)
                pred=kernel(probe,*params[:2])@coef
                metrics=score(pred,gt)
                table[mode][params].append(metrics)
                local[params]=metrics
            best=min(local,key=lambda k:rank(local[k]))
            perref[ref][mode]=dict(best=best,metrics=local[best].tolist())
            print(ref,mode,best,local[best].round(2))
    selection={}
    for mode in VARIANTS:
        stats={k:np.mean(a,0) for k,a in table[mode].items()}
        win=min(stats,key=lambda k:rank(stats[k]))
        selection[mode]=dict(params=win,avg_dev=stats[win].tolist(),candidates=[
            dict(params=k,dev=v.tolist(),score=rank(v)) for k,v in stats.items()])
        print('GLOBAL',mode,win,stats[win].round(2))
    report=dict(schema='kata-omega-reference-krr-v2',seed=SEED,metric_order=['mean_mm','near30_mm','p95_mm','mean_deg'],
                selection=selection,diagnostics=perref,train_sha256=digest(Path(__file__)),dataset_sha256=digest(_MANIFEST),
                source=os.environ['SOURCE_GIT'],image=os.environ['IMAGE_ID'],device=torch.cuda.get_device_name(),
                feature_sha=digest(Path('features/config.json')),weights_sha=read(OUT/'config.json')['sha256'],models={})
    for ref,(base,y,clips,scales,anchor) in payload.items():
        state=dict(train_keys=[c['key'] for c in clips],anchor=anchor,scales=scales,
                   backbone=report['weights_sha'],dataset=report['dataset_sha256'],heads={})
        for mode in VARIANTS:
            params=selection[mode]['params']
            coef=solve(base,y,*params)
            state['heads'][mode]=dict(params=params,coef=torch.tensor(coef))
            assert np.linalg.norm(kernel(base,*params[:2])[anchor]@coef)<1e-6
        path=TRAIN/(ref+'.pt')
        torch.save(state,path)
        report['models'][ref]=dict(sha256=digest(path),train_clips=len(clips),train_count=len(y))
    (TRAIN/'selection.json').write_text(json.dumps(report,indent=2))


class Head:
    def __init__(self,ref):
        report=read(TRAIN/'selection.json')
        checked(_MANIFEST,report['dataset_sha256'])
        self.state=torch.load(checked(TRAIN/(ref+'.pt'),report['models'][ref]['sha256']),weights_only=True)
        clips=[c for c in groups(read(_MANIFEST))[ref] if c['split']=='train']
        assert [c['key'] for c in clips]==self.state['train_keys']
        self.x,_=batch(clips)

    def predict(self,visual,current=None):
        torch.backends.cuda.matmul.allow_tf32=False
        obs=visual[:3]+([] if current is None else [pose_descriptor(current)])
        mats,_=grams(self.x,obs,self.state['anchor'],self.state['scales'])
        result={}
        for mode,model in self.state['heads'].items():
            if mode=='fusion' and current is None:continue
            mat=kernel(mats,*model['params'][:2])@model['coef'].numpy()
            result[mode]=transforms(mat)
        return result


if __name__=='__main__':
    train()
