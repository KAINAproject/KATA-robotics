"""Blend local errors with the distribution of training grasps for large deviations."""
from itertools import product
import json

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from refit import (D,TRAIN,Head,read,digest,groups,batch,grams,kernel,labels,solve,
                   transforms,_MANIFEST)
from pathlib import Path


def fit_prior(clips):
    # Equal weight per training demonstration, independent of approach duration.
    g=[]
    for c in clips:
        assert c['split']=='train'
        with np.load(D/(c['key']+'.npz')) as f:g.append(f['goal'])
    g=np.stack(g)
    r=Rotation.from_matrix(g[:,:3,:3]).mean().as_matrix()
    offsets=Rotation.from_matrix(g[:,:3,:3]@r.T).as_rotvec()
    return dict(center=g[:,:3,3].mean(0).tolist(),rotation=r.tolist(),
                std_mm=(g[:,:3,3].std(0)*1000).tolist(),std_deg=np.rad2deg(offsets.std(0)).tolist())


def blend(current,delta,prior,params):
    width,gain,anisotropic,angle=params
    proposals=current@delta
    offset=(proposals[:,:3,3]-prior['center'])*1000
    std=np.array(prior['std_mm'])
    if not anisotropic:std=np.full(3,np.linalg.norm(std)/np.sqrt(3))
    radius=np.sqrt(width**2+(std*gain)**2)
    # Per-component soft saturation of out-of-distribution goal displacements.
    # Small visual corrections are preserved around the demonstrated workspace.
    adapted=proposals.copy()
    adapted[:,:3,3]=prior['center']+.001*offset/(1+(offset/radius)**4)**.25
    center=np.array(prior['rotation'])
    rv=Rotation.from_matrix(proposals[:,:3,:3]@center.T).as_rotvec()
    limit=np.deg2rad(np.hypot(angle,2*np.asarray(prior['std_deg'])))
    adapted[:,:3,:3]=Rotation.from_rotvec(rv/(1+(rv/limit)**4)**.25).as_matrix()@center
    return np.linalg.inv(current)@adapted


def tune():
    torch.backends.cuda.matmul.allow_tf32=False
    selection=read(TRAIN/'selection.json')
    candidates=list(product((6,12,20,30,45),(1.,2.,3.),(False,True),(5,12,25)))
    errors={m:[] for m in ('rgb','fusion')}
    payload={}
    for ref,clips in groups(read(_MANIFEST)).items():
        tr=[c for c in clips if c['split']=='train']
        val=[c for c in clips if c['split']=='dev']
        payload[ref]=fit_prior(tr)
        if not val:continue
        obs,curr=batch(val)
        gt=curr@transforms(labels(val,curr))
        near=np.linalg.norm(gt[:,:3,3]-curr[:,:3,3],axis=1)<=.03
        if not near.any():continue
        for subset in ([tr,tr[:1]] if len(tr)>1 else [tr]):
            if len(subset)==len(tr):
                delta=Head(ref).predict(obs,curr)
            else:
                # Simulate a one-demonstration transfer using training and dev only.
                x,p=batch(subset)
                anchor=len(p)-1
                base,scales=grams(x,x,anchor)
                probe,_=grams(x,obs,anchor,scales)
                delta={}
                for mode in errors:
                    params=selection['selection'][mode]['params']
                    coef=solve(base,labels(subset,p),*params)
                    delta[mode]=transforms(kernel(probe,*params[:2])@coef)
            prior=fit_prior(subset)
            for mode in errors:
                scores=[]
                for params in candidates:
                    pred=curr@blend(curr,delta[mode],prior,params)
                    mm=1000*np.linalg.norm(pred[:,:3,3]-gt[:,:3,3],axis=1)
                    rot=np.rad2deg(Rotation.from_matrix(pred[:,:3,:3]@gt[:,:3,:3].transpose(0,2,1)).magnitude())
                    scores.append([mm.mean(),mm[near].mean(),np.quantile(mm,.95),rot.mean()])
                errors[mode].append(scores)
    options=[]
    for mode,values in errors.items():
        for p,v in zip(candidates,np.mean(values,axis=0)):
            options.append(dict(input=mode,params=p,dev=v.tolist(),score=float(v@[1.,1.5,.25,1.])))
    best=min(options,key=lambda v:v['score'])
    config=dict(selected=best,priors=payload,candidates=options,groups_evaluated=len(errors['rgb']),
                selection_sha256=digest(TRAIN/'selection.json'),code_sha256=digest(Path(__file__)))
    (TRAIN/'prior.json').write_text(json.dumps(config,indent=2))
    print('selected',best)


if __name__=='__main__':
    tune()
