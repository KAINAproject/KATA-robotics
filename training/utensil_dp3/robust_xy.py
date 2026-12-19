"""Sensitivity to auxiliary XY only. This does not simulate a new physical placement."""
from eval_xy import SOURCE,FOLDERS,load,Path,torch,np,json,XYPolicy,predict
import csv

@torch.inference_mode()
def check(name,variant):
    dest=Path(name)/variant
    ck=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
    model=XYPolicy()
    model.load_state_dict(ck['model'])
    model.cuda().eval()
    root=SOURCE/'runs'/FOLDERS[name]/'dataset'
    (x,y,m,ids),_=load(root,ck['config']['contract'],'test')
    # Keep the original object-relative clouds, output frame and DDIM noise fixed.
    valid=m[:,3]
    x=x[valid]; y=y[valid,3,:3]; ids=ids[valid]
    clean=predict(model,x)[:,3,:3]
    perturbations=[]
    for delta in [[.005,0],[-.005,0],[0,.005],[0,-.005]]:
        noisy=x.clone()
        noisy[:,-2:]+=x.new_tensor(delta)
        perturbations.append(predict(model,noisy)[:,3,:3])
    shift=(torch.stack(perturbations)-clean).norm(dim=2)*1000
    err=(torch.stack(perturbations)-y).norm(dim=2)*1000
    assert torch.isfinite(shift).all()
    rows=[]
    for i in ids.unique().tolist():
        idx=ids==i
        rows.append(dict(name=name,variant=variant,episode=i,n=int(idx.sum()),
                         displacement_mm=shift[:,idx].mean().item(),noisy_mm=err[:,idx].mean().item(),
                         clean_mm=(clean[idx]-y[idx]).norm(dim=1).mean().item()*1000))
    with (dest/'sensitivity.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    print(name,variant,'mean displacement mm',shift.mean().item())
if __name__=='__main__':
    for name in FOLDERS:
        for mode in ['jitter','plain']:
            dest=Path(name)/mode
            if (dest/'complete').exists() and not (dest/'sensitivity.csv').exists():check(name,mode)
