"""Object-frame DP3 with shared PointNet and a conditional temporal U-Net."""
import os, json, hashlib
from pathlib import Path
import torch
from kata.trajectory.chasen_model import Policy
import numpy as np
from sample import sample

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
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    config=dict(task='sadocompletev2.7',seed=42,epochs=30,batch=32,lr=.0003,horizon=16,ddim_steps=10,
                prediction='x0',dataset=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),git=os.environ['SOURCE_GIT'],
                image=os.environ['IMAGE_ID'],contract=meta)
    dest=Path('models')
    dest.mkdir()
    (dest/'config.json').write_text(json.dumps(config,indent=2))
    best=float('inf')
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.000015)
    for epoch in range(1,31):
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
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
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
        stats['last_mm']=(pred-vy)[vm.sum(1)==1,0,:3].norm(dim=1).mean().item()*1000
        stats['score']=.75*stats['val_xyz_mm']+.25*stats['last_mm']
        print(stats)
        with open(dest/'metrics.jsonl','a') as f: print(json.dumps(stats),file=f)
        record=dict(config=config,model=net.state_dict(),epoch=epoch)
        if epoch in [5,16,30]:
            torch.save(record,dest/f'epoch{epoch}.pt')
        if stats['score']<best:
            best=stats['score']
            torch.save(record,dest/'best.pt')
    print('best',torch.load(dest/'best.pt',weights_only=True,map_location='cpu')['epoch'])

if __name__=='__main__':
    main()
