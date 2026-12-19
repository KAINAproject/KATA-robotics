"""Offline experiment. ./scripts/train-vgm-vs runs/dp3-xy ../utensil_dp3/train_xy"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from kata.trajectory.chasen_model import Policy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'chasen_dp3'))
from sample import sample

SOURCE=Path('/source')
FOLDERS={'chakin':'chakin-dp3','chasen':'chasen-dp3-entry','caddy':'caddy-dp3','kettle':'yakan-dp3'}
TABLE=np.array(json.loads((SOURCE/'assets/reference/reference.json').read_bytes())['anchors']['table'])
def table_xy(origin):
    return ((origin-TABLE[:3,3])@TABLE[:3,:2]).astype('f')

class XYPolicy(Policy):
    """Only the conditioning vector uses table XY. Actions and points stay object-relative."""
    def __init__(self,sigma=.005,drop=.20):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.project=nn.Sequential(nn.Linear(2,32), nn.SiLU(), nn.Linear(32,512,bias=False))
        self.register_buffer('center',torch.zeros(2))
        self.register_buffer('spread',torch.ones(2))
        self.sigma,self.drop=sigma,drop
        self.rng=None

    def encode(self,x):
        features=super().encode(x[:,:-2].reshape(-1,2,1024,3))
        xy=x[:,-2:]
        if self.training and self.sigma:
            noise=torch.randn(xy.shape,device=x.device,generator=self.rng)
            xy=xy+self.sigma*noise.clamp(-2,2)
        signal=self.project(((xy-self.center)/self.spread).clamp(-3,3))
        if self.training and self.drop:
            signal=signal*(torch.rand((len(x),1),device=x.device,generator=self.rng)>=self.drop)
        return features+signal

class EEPolicy(XYPolicy):
    """Condition on the measured palm in the initial object frame."""
    def __init__(self):
        super().__init__(0., 0.)
        with torch.random.fork_rng(devices=[]):
            self.ee_project = nn.Sequential(nn.Linear(3,32), nn.SiLU(), nn.Linear(32,512,bias=False))
        self.register_buffer('ee_center', torch.zeros(3))
        self.register_buffer('ee_spread', torch.ones(3))

    def encode(self, x):
        xyz = (x[:, -3:] - self.ee_center) / self.ee_spread
        return super().encode(x[:, :-3]) + self.ee_project(xyz.clamp(-3, 3))


def load(root,meta,split,with_ee=False):
    samples=[]; positions=[]
    for row in meta['episodes']:
        if row['split']!=split: continue
        with np.load(root/f"{row['episode']}.npz") as data:
            d=dict(data)
        pos=table_xy(d['origin'])
        positions.append(pos)
        for i in range(row['samples']):
            s=sample(d,i)
            features = np.r_[s['point_cloud'].reshape(-1),pos]
            if with_ee:
                now = d['pairs'][i, 1]
                features = np.r_[features, d['action'][now, :3]]
            samples.append((features,s['action'],s['valid'],row['episode']))
    return [torch.as_tensor(np.stack(a),device='cuda') for a in zip(*samples)],np.stack(positions)

def train(name,mode):
    dest=Path(name)/mode
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete').exists():return
    torch.manual_seed(42)
    root=SOURCE/'runs'/FOLDERS[name]/'dataset'
    manifest=root/'manifest.json'
    meta=json.loads(manifest.read_bytes())
    (x,y,m,_),pos=load(root,meta,'train',mode=='ee_xyz')
    (vx,vy,vm,_),_=load(root,meta,'validation',mode=='ee_xyz')
    model=(EEPolicy() if mode=='ee_xyz' else XYPolicy() if mode=='jitter' else XYPolicy(0.,0.)).cuda()
    if mode=='ee_xyz':
        model.ee_center.copy_(x[:, -3:].mean(0))
        model.ee_spread.copy_(x[:, -3:].std(0).clamp_min(.001))
    model.rng=torch.Generator(device='cuda').manual_seed(4321)
    model.center.copy_(torch.tensor(pos.mean(0)))
    model.spread.copy_(torch.tensor(pos.std(0).clip(min=.015)))
    model.mean.copy_(y[m].mean(0))
    model.scale.copy_(y[m].std(0).clamp_min(.001))
    config=dict(target=name,variant=mode,table=TABLE.tolist(),sigma_m=model.sigma,drop=model.drop,clip_sigma=2,
                seed=42,aug_seed=4321,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),image=os.environ['IMAGE_ID'],
                contract=meta,epochs=30,lr=.0003,batch=32,chasen_restart=(name=='chasen'))
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    schedule=None if name=='chasen' else torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.000015)
    best=float('inf')
    print(name,mode,len(x),len(vx),pos.mean(0),pos.std(0))
    with (dest/'metrics.jsonl').open('w') as log:
        for epoch in range(1,31):
            if name=='chasen' and epoch==6:
                torch.manual_seed(42)
                opt=torch.optim.AdamW(model.parameters(),lr=.00015)
                schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,25,eta_min=.000015)
            model.train()
            for ids in torch.randperm(len(x),device='cuda').split(32):
                clean=(y[ids]-model.mean)/model.scale
                t=torch.randint(100,(len(ids),),device='cuda')
                a=model.alpha[t,None,None]
                noisy=a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
                pred=model.net(noisy,t,global_cond=model.encode(x[ids]))
                loss=(pred-clean).square()[m[ids]].mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if schedule:schedule.step()
            model.eval()
            with torch.random.fork_rng():
                torch.manual_seed(43)
                pred=torch.cat([model.predict(b) for b in vx.split(32)])
            e=(pred-vy)[:,:,:3].norm(dim=2)*1000
            val=e[vm].mean().item()
            end=e[vm.sum(1)==1,0].mean().item()
            score=val if name=='chasen' else .75*val+.25*end
            print(json.dumps(dict(epoch=epoch,val=val,end=end,score=score)),file=log,flush=True)
            if epoch%5==0:print(name,mode,epoch,round(val,2))
            if score<best and (name!='chasen' or epoch>5):
                best=score
                torch.save(dict(config=config,model=model.state_dict(),epoch=epoch),dest/'best.pt')
    (dest/'complete').write_text(str(best))

if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    for mode in ('jitter','plain'):
        for name in (sys.argv[1:] or FOLDERS):train(name,mode)
