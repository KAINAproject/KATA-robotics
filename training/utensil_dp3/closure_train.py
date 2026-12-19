"""Offline one-shot closure. Train with scripts/train-vgm-vs runs/chasen-closure ../utensil_dp3/closure_train."""
import os, sys
from train_xy import Path, XYPolicy, TABLE, torch, nn, table_xy, json, np, hashlib, SOURCE
from eval_xy import rot

DATA = Path('dataset')
SEEDS = [43,44,45,46,47]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_data(meta, split):
    rows = [row for row in meta['episodes'] if row['split'] == split]
    assert len(rows) == (20 if split=='train' else 5)
    x,y,ids = [],[],[]
    for row in rows:
        p = DATA/f"{row['episode']}.npz"
        assert sha(p)==row['sha256']
        with np.load(p) as d:
            x.append(np.r_[d['cloud'].reshape(-1),table_xy(d['origin'])])
            y.append(d['action'])
            ids.append(row['episode'])
    return torch.tensor(np.stack(x),device='cuda'), torch.tensor(np.stack(y),device='cuda'), ids

class ClosureRegressor(XYPolicy):
    """A deterministic 16-point regression control for the diffusion model."""
    def __init__(self):
        super().__init__()
        del self.net
        self.head = nn.Sequential(nn.Linear(512,128),nn.SiLU(),nn.Dropout(.15),nn.Linear(128,16*21))
    def forward(self,x):
        return self.head(self.encode(x)).reshape(-1,16,21)

@torch.inference_mode()
def infer(model,x,kind,seed):
    if kind=='regression':
        return model(x)*model.scale+model.mean
    # Match the runtime noise exactly for each input, independent of batch size.
    cond = model.encode(x)
    y = torch.randn(1,16,21,device=x.device,generator=torch.Generator(device=x.device).manual_seed(seed)).expand(len(x),-1,-1)
    ticks = torch.linspace(99,0,10).round().long().tolist()
    for i,t in enumerate(ticks):
        a = model.alpha[t]
        clean = model.net(y,torch.full((len(x),),t,device=x.device),global_cond=cond)
        if t:
            nxt = model.alpha[ticks[i+1]]
            y = nxt.sqrt()*clean+(1-nxt).sqrt()*(y-a.sqrt()*clean)/(1-a).sqrt()
    return clean*model.scale+model.mean

def errors(y,p):
    pos = (y[...,:3]-p[...,:3]).norm(dim=-1)*1000
    R = rot(p).transpose(-2,-1)@rot(y)
    angle = torch.rad2deg(torch.acos(((R.diagonal(dim1=-1,dim2=-2).sum(-1)-1)/2).clamp(-1,1)))
    finger = torch.rad2deg((y[...,9:]-p[...,9:]).abs()).mean(-1)
    return torch.stack([pos,angle,finger],-1)

def finger_base(ids):
    return torch.tensor(np.stack([np.load(DATA/f'{i}.npz')['base'][9:] for i in ids]),device='cuda')[:,None,:]

def decode(pred, base, relative):
    if not relative:
        return pred
    out=pred.clone()
    out[...,9:]+=base
    return out

def train(meta,kind,relative=False):
    torch.manual_seed(42)
    x,y,ids = load_data(meta,'train')
    vx,vy,vi = load_data(meta,'validation')
    if relative:
        y[...,9:]-=finger_base(ids)
    vbase=finger_base(vi)
    model = (XYPolicy() if kind=='dp3' else ClosureRegressor()).cuda()
    model.rng = torch.Generator(device='cuda').manual_seed(4321)
    model.center.copy_(x[:,-2:].mean(0))
    model.spread.copy_(x[:,-2:].std(0,unbiased=False).clamp_min(.015))
    model.mean.copy_(y.mean((0,1)))
    floor = torch.tensor([.001]*3+[.003]*6+[.035]*12,device='cuda')
    model.scale.copy_(torch.maximum(y.std((0,1)),floor))
    clean = (y-model.mean)/model.scale
    epochs = 400 if kind=='dp3' else 200
    lr = .0003 if kind=='dp3' else .001
    opt = torch.optim.AdamW(model.parameters(),lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=lr*.05)
    config = dict(kind=kind,finger_target="delta_rad_from_start" if relative else "absolute_rad",contract=meta,train_ids=ids,val_ids=vi,manifest_sha256=sha(DATA/'manifest.json'),
        seed=42,aug_seed=4321,eval_seeds=SEEDS,table=TABLE.tolist(),sigma_m=.005,clip_sigma=2,drop=.20,
        epochs=epochs,lr=lr,batch=len(x),weights='raw',prediction='x0',ddim_steps=10 if kind=='dp3' else None,
        selection='every 10 epochs, mean across phase plus endpoint, mm/5 + deg/5 + finger MAE deg/10, seed 43',
        git=os.environ['SOURCE_GIT'],dirty=os.environ['SOURCE_DIRTY'],image=os.environ['IMAGE_ID'],
        torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(),
        scripts={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('train_xy.py'),
            Path(__file__).with_name('eval_xy.py'),SOURCE/'kata/trajectory/chasen_model.py')})
    best = float('inf')
    with Path(kind+'.jsonl').open('w') as fh:
        for epoch in range(1,epochs+1):
            model.train()
            if kind=='dp3':
                t=torch.randint(100,(len(x),),device='cuda')
                a=model.alpha[t,None,None]
                noisy=a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
                pred=model.net(noisy,t,global_cond=model.encode(x))
            else:
                pred=model(x)
            diff=nn.functional.smooth_l1_loss(pred,clean,reduction='none',beta=.5)
            loss=diff[...,:3].mean()+diff[...,3:9].mean()+diff[...,9:].mean()+diff[...,[15,16,18,19]].mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if epoch%10: continue
            model.eval()
            err=errors(vy,decode(infer(model,vx,kind,SEEDS[0]),vbase,relative))
            avg,last=err.mean((0,1)),err[:,-1].mean(0)
            score=float(((avg+last)/torch.tensor([5,5,10],device=x.device)).sum())
            entry=dict(epoch=epoch,train=float(loss.detach()),val=avg.tolist(),terminal=last.tolist(),score=score)
            print(json.dumps(entry),file=fh,flush=True)
            if score<best:
                best=score
                torch.save(dict(config=config,model=model.state_dict(),epoch=epoch),kind+'.pt')
            if epoch%100==0: print(kind,entry)
    ck=torch.load(kind+'.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model'],strict=True)
    print(kind,'best',ck['epoch'],best)
    for split in ['validation','test']:
        x,y,ids=load_data(meta,split)
        preds=torch.stack([infer(model,x,kind,seed) for seed in (SEEDS if kind=='dp3' else SEEDS[:1])])
        raw=preds
        preds=decode(preds,finger_base(ids),relative)
        assert torch.isfinite(preds).all()
        np.savez(f'{kind}-{split}.npz',ids=ids,target=y.cpu().numpy(),pred=preds.cpu().numpy(),raw=raw.cpu().numpy(),
                 epoch=ck['epoch'],checkpoint_sha256=sha(Path(kind+'.pt')))
    Path(kind+'-config.json').write_text(json.dumps({**config,'checkpoint_sha256':sha(Path(kind+'.pt')),
        'best_epoch':ck['epoch'],'norm':{k:getattr(model,k).tolist() for k in ('center','spread','mean','scale')}},indent=2))

if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    meta=json.loads((DATA/'manifest.json').read_bytes())
    assert meta['version']=='chasen-relative-closure-v1' and meta['horizon']==16
    for kind in ['dp3','regression']:
        train(meta,kind,relative="--relative" in sys.argv)
