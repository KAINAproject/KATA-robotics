"""Object-frame DP3 with shared PointNet and a conditional temporal U-Net."""
import os, json, hashlib
from pathlib import Path
import torch
from torch import nn
import numpy as np
from policies.wrist_dp import native_model
native_model.SOURCE=Path("/source/assets/upstream")
native_model.upstream()
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from sample import sample

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(3,64),nn.ReLU(),nn.Linear(64,128),nn.ReLU(),
                                   nn.Linear(128,256),nn.LayerNorm(256),nn.ReLU())
        self.net=ConditionalUnet1D(21,global_cond_dim=512,diffusion_step_embed_dim=64,
                down_dims=[64,128,256],kernel_size=3,n_groups=8,cond_predict_scale=True)
        self.register_buffer('mean',torch.zeros(21))
        self.register_buffer('scale',torch.ones(21))
        self.register_buffer('alpha',torch.cos((torch.arange(100)/99+.008)/1.008*torch.pi/2).square().clamp(.0001,.9999))

    def encode(self,x):
        return self.encoder(x*10).amax(2).flatten(1)

    @torch.no_grad()
    def predict(self,x):
        cond=self.encode(x)
        y=torch.randn(len(x),16,21,device=x.device)
        ticks=torch.linspace(99,0,10).round().long().tolist()
        for i,t in enumerate(ticks):
            clean=self.net(y,torch.full((len(x),),t,device=x.device),global_cond=cond)
            noise=(y-self.alpha[t].sqrt()*clean)/(1-self.alpha[t]).sqrt()
            if t:
                a=self.alpha[ticks[i+1]]
                y=a.sqrt()*clean+(1-a).sqrt()*noise
        return clean*self.scale+self.mean

def main():
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('high')
    root=Path('dataset')
    manifest=root/'manifest.json'
    meta=json.loads(manifest.read_bytes())
    assert meta['version']==3
    def load(split):
        samples=[]
        for row in meta['episodes']:
            if row['split']==split:
                d=dict(np.load(root/f"{row['episode']}.npz"))
                samples.extend(sample(d,i) for i in range(row['samples']))
        return [torch.as_tensor(np.stack([s[k] for s in samples]),device='cuda') for k in ('point_cloud','action','valid')]
    x,y,m=load('train')
    vx,vy,vm=load('validation')
    print(torch.cuda.get_device_name(),len(x),len(vx))
    net=Policy().cuda()
    net.mean.copy_(y[m].mean(0))
    net.scale.copy_(y[m].std(0).clamp_min(.001))
    base=Path('sadocompletev2.7/chasen-dp3-epoch5.pt')
    ck=torch.load(base,map_location='cpu',weights_only=True)
    assert ck['config']['contract']==meta and ck['epoch']==5
    net.load_state_dict(ck['model'])
    opt=torch.optim.AdamW(net.parameters(),lr=.00015)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,25,eta_min=.000015)
    config=dict(task='sadocompletev2.7',seed=42,epochs=30,batch=32,lr=.00015,base_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),optimizer_restart=True,horizon=16,ddim_steps=10,
                prediction='x0',dataset=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),git=os.environ['SOURCE_GIT'],
                image=os.environ['IMAGE_ID'],contract=meta)
    dest=Path('continued-30')
    dest.mkdir()
    (dest/'config.json').write_text(json.dumps(config,indent=2))
    best=float("inf")
    for epoch in range(6,31):
        net.train()
        losses=[]
        for ids in torch.randperm(len(x),device='cuda').split(32):
            clean=(y[ids]-net.mean)/net.scale
            t=torch.randint(100,(len(ids),),device='cuda')
            a=net.alpha[t,None,None]
            noisy=a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
            pred=net.net(noisy,t,global_cond=net.encode(x[ids]))
            loss=(pred-clean).square()[m[ids]].mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        schedule.step()
        net.eval()
        with torch.random.fork_rng():
            torch.manual_seed(43)
            pred=torch.cat([net.predict(b) for b in vx.split(32)])
        err=(pred-vy)[vm]
        stats=dict(epoch=epoch,train_loss=float(np.mean(losses)),val_xyz_mm=err[:,:3].norm(dim=1).mean().item()*1000,
                   val_finger_mae_rad=err[:,9:].abs().mean().item())
        print(stats)
        with open(dest/'metrics.jsonl','a') as f: print(json.dumps(stats),file=f)
        if stats['val_xyz_mm']<best:
            best=stats['val_xyz_mm']
            torch.save(dict(config=config,model=net.state_dict(),epoch=epoch),dest/'best.pt')
    torch.save(dict(config=config,model=net.state_dict(),epoch=epoch),dest/'last.pt')
    print('best',torch.load(dest/'best.pt',map_location='cpu',weights_only=True)['epoch'])

if __name__=='__main__':
    main()
