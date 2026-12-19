"""Offline chasen endpoint experiment. Run using scripts/train-vgm-vs runs/chasen-endpoint ../utensil_dp3/endpoint."""
from train_xy import SOURCE,FOLDERS,XYPolicy,load,TABLE,Path,torch,nn,np,json,hashlib
from eval_xy import predict
root=Path('dataset') if Path('dataset/manifest.json').exists() else SOURCE/'runs'/FOLDERS['chasen']/'dataset'
meta=json.loads((root/'manifest.json').read_bytes())
def data(split):
    (x,y,m,ids),pos=load(root,meta,split)
    left=torch.cat([torch.arange(int((ids==ep).sum()),0,-1,device=x.device) for ep in ids.unique_consecutive()])
    end=torch.stack([y[ids==ep][-1,0,:3] for ep in ids.unique_consecutive()])
    goal=end.repeat_interleave(ids.unique_consecutive(return_counts=True)[1],dim=0)
    terminal=left[:,None]==torch.arange(1,17,device=x.device)
    assert torch.equal(y[terminal][:,:3],goal[left<=16])
    return x,y,m,ids,left,goal,terminal,end,pos

class Endpoint(XYPolicy):
    def __init__(self):
        super().__init__()
        del self.net
        self.head=nn.Sequential(nn.Linear(512,128),nn.SiLU(),nn.Dropout(.15),nn.Linear(128,3))
    def forward(self,x):
        return self.head(self.encode(x))*self.scale[:3]+self.mean[:3]

def train(kind):
    torch.manual_seed(42)
    x,y,m,ids,left,goal,terminal,end,pos=data('train')
    vx,vy,vm,vi,vl,vg,vt,_,_=data('validation')
    vs=kind=='vs'
    model=(Endpoint() if vs else XYPolicy()).cuda()
    model.rng=torch.Generator(device='cuda').manual_seed(4321)
    model.center.copy_(torch.tensor(pos.mean(0)))
    model.spread.copy_(torch.tensor(pos.std(0).clip(min=.015)))
    model.mean.copy_(y[m].mean(0))
    model.scale.copy_(y[m].std(0).clamp_min(.001))
    if vs:
        model.mean[:3].copy_(end.mean(0))
        model.scale[:3].copy_(end.std(0).clamp_min(.001))
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.000015) if vs else None
    config=dict(kind=kind,table=TABLE.tolist(),seed=42,sigma=.005,drop=.2,epochs=30,endpoint_loss=0 if vs else 1,
                manifest=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    best=float('inf')
    with open(kind+'.jsonl','w') as log:
        for epoch in range(1,31):
            if not vs and epoch==6:
                torch.manual_seed(42)
                opt=torch.optim.AdamW(model.parameters(),lr=.00015)
                schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,25,eta_min=.000015)
            model.train()
            for idx in torch.randperm(len(x),device='cuda').split(32):
                if vs:
                    loss=((model(x[idx])-goal[idx])/.01).square().mean()
                else:
                    clean=(y[idx]-model.mean)/model.scale
                    t=torch.randint(100,(len(idx),),device='cuda')
                    a=model.alpha[t,None,None]
                    noisy=a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
                    pred=model.net(noisy,t,global_cond=model.encode(x[idx]))
                    diff=pred-clean
                    mask=terminal[idx]
                    # Endpoint XYZ loss in centimetres, once per actual terminal target.
                    xyz=diff[...,:3]*model.scale[:3]/.01
                    loss=diff.square()[m[idx]].mean()+(xyz.square()*mask[...,None]).sum()/(3*mask.sum().clamp_min(1))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if schedule:schedule.step()
            model.eval()
            with torch.inference_mode():
                if vs:
                    out=torch.cat([model(b) for b in vx.split(32)])
                    err=(out-vg).norm(dim=1)*1000
                else:
                    out=predict(model,vx)
                    err=(out[vt][:,:3]-vg[vl<=16]).norm(dim=1)*1000
                score=err[vl<=16].mean().item() if vs else err.mean().item()
                last4=err[vl==4].mean().item() if vs else err[vl[vl<=16]==4].mean().item()
            print(json.dumps(dict(epoch=epoch,val_end_mm=score,val_fourth_end_mm=last4)),file=log,flush=True)
            if epoch%5==0:print(kind,epoch,score,last4)
            if score<best:
                best=score
                torch.save(dict(config=config,model=model.state_dict(),epoch=epoch),kind+'.pt')
if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    import sys
    for kind in (sys.argv[1:] or ("vs","weighted")):train(kind)
