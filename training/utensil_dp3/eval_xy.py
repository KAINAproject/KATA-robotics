"""Matched DDIM inference with the same starting noise for every observation."""
import csv, sys
from train_xy import SOURCE, FOLDERS, TABLE, EEPolicy, XYPolicy, Policy, load, Path, torch, np, json, hashlib
from torch.nn.functional import normalize

@torch.inference_mode()
def predict(model,x):
    noise=torch.randn(1,16,21,device='cuda',generator=torch.Generator(device='cuda').manual_seed(43))
    parts=[]
    for b in x.split(32):
        cond=model.encode(b)
        y=noise.expand(len(b),-1,-1)
        ticks=torch.linspace(99,0,10).round().long().tolist()
        for i,t in enumerate(ticks):
            a=model.alpha[t]
            clean=model.net(y,torch.full((len(b),),t,device=y.device),global_cond=cond)
            if t:
                eps=(y-a.sqrt()*clean)/(1-a).sqrt()
                alpha=model.alpha[ticks[i+1]]
                y=alpha.sqrt()*clean+(1-alpha).sqrt()*eps
        parts.append(clean*model.scale+model.mean)
    return torch.cat(parts)

def rot(v):
    a=normalize(v[...,3:6],dim=-1)
    c=normalize(torch.cross(a,v[...,6:9],dim=-1),dim=-1)
    return torch.stack([a,torch.cross(c,a,dim=-1),c],-1)

def evaluate(name,variant):
    root=SOURCE/'runs'/FOLDERS[name]/'dataset'
    manifest=root/'manifest.json'
    task=json.loads((SOURCE/'library/tasks/sadocompletev2.8.json').read_bytes())
    rule=task[name+'_dp3']
    dest=Path(name)/variant
    dest.mkdir(exist_ok=True,parents=True)
    if variant=='original':
        file=SOURCE/'assets/sadocomplete'/rule['checkpoint']
        assert hashlib.sha256(file.read_bytes()).hexdigest()==rule['sha256']
        model=Policy()
    else:
        assert (dest/'complete').exists()
        file=dest/'best.pt'
        model=EEPolicy() if variant=='ee_xyz' else XYPolicy()
    ck=torch.load(file,map_location='cpu',weights_only=True)
    cfg=ck['config']
    assert cfg['manifest_sha256']==hashlib.sha256(manifest.read_bytes()).hexdigest()
    if variant!='original':
        assert cfg['target']==name and cfg['variant']==variant and cfg['table']==TABLE.tolist()
    model.load_state_dict(ck['model'],strict=True)
    model.cuda().eval()
    metrics=[]
    for split in ('validation','test'):
        (x,y,mask,ids),_=load(root,cfg['contract'],split,variant=='ee_xyz')
        if variant=='original': x=x[:,:-2].reshape(-1,2,1024,3)
        pred=predict(model,x)
        assert torch.isfinite(pred).all()
        check=model.predict(x[:1],torch.Generator(device='cuda').manual_seed(43))
        torch.testing.assert_close(check,predict(model,x[:1]))
        print("single vs batch xyz max mm",float((check-pred[:1])[...,:3].abs().max()*1000))
        e=(pred-y)[...,:3]*1000
        mm=e.norm(dim=-1)
        deg=(((rot(pred)*rot(y)).sum((-1,-2))-1)/2).clamp(-1,1).acos().rad2deg()
        finger=(pred-y)[...,9:].abs().mean(-1)
        for ep in ids.unique().tolist():
            a=ids==ep; valid=a & mask[:,3]
            v=mm[valid,3]
            metrics.append(dict(name=name,variant=variant,epoch=ck['epoch'],split=split,episode=ep,
                fourth_mm=v.mean().item(),n=len(v),last4_mm=v[-1].item(),final_mm=mm[a,0][-1].item(),
                bias_x=e[valid,3,0].mean().item(),all_mm=mm[a][mask[a]].mean().item(),
                deg=deg[a][mask[a]].mean().item(),finger=finger[a][mask[a]].mean().item()))
        np.savez_compressed(dest/f'{split}.npz',pred=pred.cpu().numpy(),gt=y.cpu().numpy(),valid=mask.cpu().numpy(),episode=ids.cpu().numpy())
        print(name,variant,ck['epoch'],split,round(mm[mask[:,3],3].mean().item(),3),flush=True)
    with (dest/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]))
        w.writeheader();w.writerows(metrics)

if __name__=='__main__':
    for name in FOLDERS:
        for variant in ('original','jitter','plain'):
            if variant!='original' and not (Path(name)/variant/'complete').exists():continue
            if not (Path(name)/variant/'metrics.csv').exists():evaluate(name,variant)
