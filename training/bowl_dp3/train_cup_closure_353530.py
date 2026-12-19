"""CupCatchReal, final palm and 16 remaining finger targets. Run via scripts/train-vgm-vs."""
import json, os
from pathlib import Path
from train import verify, sha
from train_xy import XYPolicy, TABLE, table_xy, np, torch, nn
from eval_xy import rot

class CupClosure(XYPolicy):
    def __init__(self):
        super().__init__()
        self.rng = torch.Generator(device='cuda').manual_seed(4321)
        self.state = nn.Sequential(nn.Linear(15, 64), nn.SiLU(), nn.Linear(64, 512, bias=False))
        self.register_buffer('state_mean', torch.zeros(15))
        self.register_buffer('state_std', torch.ones(15))

    def encode(self, x):
        state = (x[:, -15:] - self.state_mean) / self.state_std
        return super().encode(x[:, :-15]) + self.state(state.clamp(-5, 5))

    @torch.inference_mode()
    def decode(self, x, seed=43):
        noise = torch.randn(1,16,21,device=x.device,generator=torch.Generator(device=x.device).manual_seed(seed))
        ticks = torch.linspace(99,0,10).round().long().tolist()
        outputs = []
        for b in x.split(32):
            cond = self.encode(b)
            a = noise.expand(len(b),-1,-1)
            for j,t in enumerate(ticks):
                clean = self.net(a,torch.full((len(b),),t,device=x.device),global_cond=cond)
                if t:
                    eps = (a-self.alpha[t].sqrt()*clean)/(1-self.alpha[t]).sqrt()
                    alpha = self.alpha[ticks[j+1]]
                    a = alpha.sqrt()*clean+(1-alpha).sqrt()*eps
            outputs.append(clean*self.scale+self.mean)
        z = torch.cat(outputs)
        return z[:,:,:9].mean(1), z[:,:,9:]

def load_data(meta, labels, split):
    inputs, targets, ids, centers, times, starts, durations = [], [], [], [], [], [], []
    for r in meta['episodes']:
        if r['split'] != split:
            continue
        ep = r['episode']
        d = dict(np.load(f'dataset/{ep}.npz'))
        raw = dict(np.load(f'measured/{ep}.npz'))
        t = raw['t']
        q = raw['q'][:,26:38] if meta['hand']=='left' else raw['q'][:,7:19]
        end = r['grasp_ns']
        onset = labels[ep]['onset_ns']
        assert end == labels[ep]['grasp_ns'] == d['timestamp_ns'][-1]
        assert t[0] < onset-500000000 < onset < end <= t[-1] and np.all(np.diff(t)>0)
        assert np.max(np.diff(t[np.searchsorted(t,onset-500000000)-1:np.searchsorted(t,end)+1])) <= 50000000
        np.testing.assert_allclose(q[np.searchsorted(t,end)],d['action'][-1,9:],atol=1e-6)
        xy = table_xy(d['origin'])
        centers.append(xy)
        for pair in d['pairs']:
            i = pair[1]
            now = int(d['timestamp_ns'][i])
            assert now < end
            state = np.r_[d['action'][i,:3],d['action'][i,9:]]
            inputs.append(np.r_[d['point_cloud'][pair].reshape(-1),xy,state])
            start = max(now,onset-500000000)
            grid = np.arange(1,17)*(end-start)/16
            fingers = np.stack([np.interp(grid,t-start,col) for col in q.T],1)
            targets.append(np.c_[np.tile(d['action'][-1,:9],(16,1)),fingers])
            times.append(now)
            starts.append(onset)
            durations.append((end-start)*1e-9)
            ids.append(ep)
    x,y = [torch.tensor(np.stack(v),device='cuda',dtype=torch.float32) for v in (inputs,targets)]
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return x,y,np.array(ids),np.stack(centers),np.array(times),np.array(starts),np.array(durations)

def metrics(p,f,y):
    goal = y[:,0,:9]
    mm = (p[:,:3]-goal[:,:3]).norm(dim=1)*1000
    deg = torch.rad2deg(torch.acos((((rot(p)*rot(goal)).sum((-1,-2))-1)/2).clamp(-1,1)))
    err = torch.rad2deg((f-y[:,:,9:]).abs())
    return dict(mm=mm.mean().item(),rotation_deg=deg.mean().item(),finger_deg=err.mean().item(),
                closed_deg=err[:,-1].mean().item())

def evaluate(model,v,w,vi,t,onset,duration):
    p,f = model.decode(v)
    assert p.shape==(len(vi),9) and f.shape==(len(vi),16,12)
    assert torch.isfinite(p).all() and torch.isfinite(f).all()
    near = np.array([np.where((vi==ep)&(t<onset))[0][-1] for ep in np.unique(vi)])
    closing = t>=onset
    out = dict(validation=metrics(p,f,w),before_onset=metrics(p[near],f[near],w[near]),
               closing=metrics(p[closing],f[closing],w[closing]),
               episodes={str(i):metrics(p[vi==i],f[vi==i],w[vi==i]) for i in np.unique(vi)})
    np.savez_compressed('validation.npz',episode=vi,observation_ns=t,onset_ns=onset,
                        teacher_duration_s=duration,pose=p.cpu().numpy(),fingers=f.cpu().numpy(),
                        gt_pose=w[:,0,:9].cpu().numpy(),gt_fingers=w[:,:,9:].cpu().numpy())
    draws = [model.decode(v,s) for s in range(43,48)]
    out['seeds'] = {str(i+43):metrics(a,b,w) for i,(a,b) in enumerate(draws)}
    out['finger_draw_std_deg'] = torch.rad2deg(torch.stack([b for a,b in draws]).std(0)).mean().item()
    out['finger_ranges_deg'] = torch.rad2deg(f[:,-1]-f[:,0]).abs().mean().item()
    return out

if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(42)
    meta = json.load(open('dataset/manifest.json'))
    labels = {a[0]:a[3] for a in json.load(open('labels.json'))}
    cfg = verify()
    hand = meta['hand']
    assert cfg['split']['validation']==([14,15,31,32,49,50] if hand=='left' else [51,52,53,55,56,59])
    assert len(cfg['split']['train'])==30
    assert sha(Path('labels.json'))==meta['sources']['labels']
    cfg.update(hand=hand,seed=42,eval_seed=43,xy_seed=4321,epochs=30,batch=32,lr=[.0003,.00015,.000015],
               inputs=['initial_cloud','current_cloud','table_xy_m','cup_relative_ee_xyz_m','measured_fingers_rad'],
               table=TABLE.tolist(),action=meta['action'],horizon=16,fold='mean first nine over phase for final pose',
               phases='1/16 to 16/16 from max(observation,onset-0.5s) to first closed grasp; absolute measured rad',
               script=sha(Path(__file__)),image=os.environ['IMAGE_ID'],git=os.environ['SOURCE_GIT'],dirty=os.environ['SOURCE_DIRTY'],
               raw={str(i):sha(Path(f'measured/{i}.npz')) for i in labels},torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    x,y,ids,pos,*_ = load_data(meta,labels,'train')
    v,w,vi,_,t,onset,duration = load_data(meta,labels,'validation')
    print(hand,x.shape,y.shape,v.shape,w.shape)
    model = CupClosure().cuda()
    model.center.copy_(torch.tensor(pos.mean(0)))
    model.spread.copy_(torch.tensor(pos.std(0).clip(min=.015)))
    model.state_mean.copy_(x[:,-15:].mean(0))
    model.state_std.copy_(x[:,-15:].std(0).clamp_min(.001))
    model.mean.copy_(y.mean((0,1)))
    model.scale.copy_(y.std((0,1)).clamp_min(.001))
    avg = y.mean(0)
    base = metrics(avg[0,:9].expand(len(w),-1),avg[:,9:].expand(len(w),-1,-1),w)
    weights = dict(mm=.35, rotation_deg=.35, finger_deg=.30)
    coeff = torch.tensor(list(weights.values()), device=x.device)
    cfg.update(baseline=base, weights=weights, loss='per-group standardized MSE over 16 steps',
               selection='weighted validation errors relative to train mean predictor, closed_deg diagnostic only')
    Path('contract.json').write_text(json.dumps(cfg,indent=2))
    opt = torch.optim.AdamW(model.parameters(),lr=.0003)
    best = float('inf')
    with open('history.jsonl','w') as log:
        for epoch in range(1,31):
            if epoch==6:
                torch.manual_seed(42)
                opt = torch.optim.AdamW(model.parameters(),lr=.00015)
                schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,25,eta_min=.000015)
            model.train()
            totals = torch.zeros(3, device=x.device)
            for i in torch.randperm(len(x),device='cuda').split(32):
                clean = (y[i]-model.mean)/model.scale
                ticks = torch.randint(100,(len(i),),device='cuda')
                a = model.alpha[ticks,None,None]
                noisy = a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
                diff = model.net(noisy,ticks,global_cond=model.encode(x[i]))-clean
                components = torch.stack([part.square().mean() for part in diff.split([3,6,12],dim=-1)])
                loss = (coeff * components).sum()
                totals += components.detach() * len(i)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if epoch>=6:
                schedule.step()
            model.eval()
            stats = metrics(*model.decode(v),w)
            score = sum(weight * stats[k]/base[k] for k,weight in weights.items())
            weighted = totals * coeff
            stats['train_group_mse'] = dict(zip(('position','rotation','fingers'),(totals/len(x)).tolist()))
            stats['train_contribution'] = dict(zip(('position','rotation','fingers'),(weighted/weighted.sum()).tolist()))
            print(epoch,score,stats)
            print(json.dumps(dict(epoch=epoch,score=score,**stats)),file=log,flush=True)
            if score<best:
                best = score
                torch.save(dict(config=cfg,epoch=epoch,model=model.state_dict()),'closure.pt')
    ck = torch.load('closure.pt',weights_only=True)
    assert ck['config']==cfg and ck['epoch']==min(map(json.loads,open('history.jsonl')),key=lambda a:a['score'])['epoch']
    model.load_state_dict(ck['model'],strict=True)
    report = evaluate(model,v,w,vi,t,onset,duration)
    report.update(epoch=ck['epoch'],sha256=sha(Path('closure.pt')),baseline=base)
    Path('summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
