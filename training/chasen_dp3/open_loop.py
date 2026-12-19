from pathlib import Path
import json, hashlib, csv
import numpy as np
import torch
from torch.nn.functional import normalize
from kata.trajectory.chasen_model import Policy
from sample import sample

root=Path('dataset')
out=Path('open_loop')
out.mkdir(exist_ok=True)
manifest=root/'manifest.json'
meta=json.loads(manifest.read_bytes())
models={}
kettle = meta['task'].endswith('kettle with left hand')
files = (['models/epoch5.pt','models/best.pt','models/epoch30.pt'] if kettle or meta.get('target') in ('chakin','caddy') else
         ['sadocompletev2.7/chasen-dp3-epoch5.pt','continued-30/best.pt','continued-30/last.pt'])
for file in files:
    ck=torch.load(file,weights_only=True,map_location='cpu')
    assert ck['config']['manifest_sha256']==hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert ck['config']['contract']==meta
    model=Policy()
    model.load_state_dict(ck['model'])
    models[ck['epoch']]=model.cuda().eval()
assert 5 in models and 30 in models
(out/'selection.json').write_text(json.dumps(dict(best=torch.load(files[1],weights_only=True,map_location='cpu')['epoch'],epochs=sorted(models))))
rows=[]
for r in meta['episodes']:
    if r['split']=='train': continue
    ep=r['episode']
    d=dict(np.load(root/f'{ep}.npz'))
    obs=[sample(d,i) for i in range(r['samples'])]
    x,y,m=[torch.as_tensor(np.stack([s[k] for s in obs]),device='cuda') for k in ('point_cloud','action','valid')]
    for epoch,net in models.items():
        # Same initial noise for every replan as in the service.
        with torch.random.fork_rng():
            torch.manual_seed(43)
            noise=torch.randn(1,16,21,device='cuda')
        @torch.no_grad()
        def decode(b):
            cond=net.encode(b)
            noisy=noise.expand(len(b),-1,-1)
            ticks=torch.linspace(99,0,10).round().long().tolist()
            for i,t in enumerate(ticks):
                clean=net.net(noisy,torch.full((len(b),),t,device='cuda'),global_cond=cond)
                eps=(noisy-net.alpha[t].sqrt()*clean)/(1-net.alpha[t]).sqrt()
                if t:
                    a=net.alpha[ticks[i+1]]
                    noisy=a.sqrt()*clean+(1-a).sqrt()*eps
            return clean*net.scale+net.mean
        pred=torch.cat([decode(b) for b in x.split(32)])
        def rot(v):
            a=normalize(v[...,3:6],dim=-1)
            c=normalize(torch.cross(a,v[...,6:9],dim=-1),dim=-1)
            return torch.stack([a,torch.cross(c,a,dim=-1),c],-1)
        angle=(((rot(pred)*rot(y)).sum((-1,-2))-1)/2).clamp(-1,1).acos().rad2deg()
        err=(pred-y)[...,:3].norm(dim=-1)*1000
        finger=(pred-y)[...,9:].abs().mean(-1)
        np.savez(out/f'{epoch}-{ep}.npz',pred=pred.cpu().numpy(),gt=y.cpu().numpy(),valid=m.cpu().numpy(),
                 mm=err.cpu().numpy(),deg=angle.cpu().numpy(),finger=finger.cpu().numpy())
        ycpu,pcpu,ecpu,acpu,fcpu=[v.cpu().numpy() for v in (y,pred,err,angle,finger)]
        for i,j in np.argwhere(m.cpu().numpy()):
            rows.append([r['split'],ep,epoch,i,j+1,int(d['timestamp_ns'][i+1]),int(d['timestamp_ns'][i+j+2]),
                         *ycpu[i,j,:3].tolist(),*pcpu[i,j,:3].tolist(),ecpu[i,j],acpu[i,j],fcpu[i,j]])
with open(out/'position_predictions.csv','w') as f:
    w=csv.writer(f);w.writerow('split episode epoch frame horizon obs_ns target_ns gt_x_m gt_y_m gt_z_m pred_x_m pred_y_m pred_z_m err_mm deg finger_mae_rad'.split());w.writerows(rows)
summary={}
for split in ['validation','test']:
    for epoch in models:
        group=[v for v in rows if v[0]==split and v[2]==epoch]
        a=np.array([v[-3:] for v in group])
        first=np.array([v[-3:] for v in group if v[4]==1])
        summary[f'{split}-{epoch}']=dict(n=len(a),observations=len(first),mean=a.mean(0).tolist(),p95=np.percentile(a,95,axis=0).tolist(),first=first.mean(0).tolist())
print(summary)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
