"""Train a ten-waypoint residual DP, giving the first executed point its own scale and selection score."""
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from policies.common.training_contract import sha256
from policies.wrist_dp.yakancatch_left_path import LeftPathDP
from training.wrist_dp.train_yakancatch_left_path import arrays, errors, load_data, read, write


def train(path):
    cfg = read(path)
    cfg.update(velocity_decay=.8, selection='first position mm + 1.5*rotation deg plus 0.15 times all-valid score')
    out = Path(cfg['run'])
    if (out/'path.pt').exists():
        receipt = read(out/'training.json')
        if (receipt['checkpoint_sha256'] == sha256(out/'path.pt') and receipt['config_sha256'] == sha256(path)
                and receipt['dataset_sha256'] == sha256(Path(cfg['dataset'])/'manifest.json')):
            print('using verified checkpoint', out/'path.pt', flush=True)
            return
        raise ValueError(f'Existing checkpoint or its training inputs differ: {out}')
    write(path, cfg)
    meta, data, splits = load_data(cfg)
    idx = torch.as_tensor(splits['train'], device='cuda')
    dev = splits['dev']
    torch.manual_seed(cfg['seed'])
    image, state, target, valid = arrays(data, 'cuda')
    model = LeftPathDP(cfg).cuda()
    residual = target - model.motion_prior(state)
    for name, samples, floor in [('image',image[idx].flatten(0,1),.015), ('state',state[idx].flatten(0,1),.01)]:
        getattr(model, name+'_mean').copy_(samples.mean(0))
        getattr(model, name+'_scale').copy_(samples.std(0).clamp_min(floor))
    for k in range(cfg['horizon']):
        real = residual[idx,k][valid[idx,k]]
        model.action_mean[k].copy_(real.mean(0))
        model.action_scale[k].copy_(real.std(0).clamp_min(.001))
    clean = (residual - model.action_mean) / model.action_scale
    after_end = np.cumsum(data['terminal'],axis=1)>0
    weights = valid.float() + .15 * torch.as_tensor(after_end & ~data['valid'],device='cuda')
    weights[:,0] *= 3.
    blank = torch.as_tensor(data['blank'], device='cuda')
    optim = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=cfg['epochs'],eta_min=.00003)
    best, history = float('inf'), []
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        for batch in idx[torch.randperm(len(idx),device='cuda')].split(cfg['batch_size']):
            drop = torch.rand(len(batch),1,1,device='cuda') < .25
            cond = model.condition(torch.where(drop,blank,image[batch]),state[batch])
            step = torch.randint(cfg['diffusion_steps'],(len(batch),),device='cuda')
            alpha = model.alpha[step,None,None]
            noisy = alpha.sqrt()*clean[batch] + (1-alpha).sqrt()*torch.randn_like(clean[batch])
            loss = F.smooth_l1_loss(model.denoise(noisy, step, cond),clean[batch],reduction='none',beta=.3).mean(-1)
            optim.zero_grad(set_to_none=True)
            ((loss*weights[batch]).sum()/weights[batch].sum()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4)
            optim.step()
        schedule.step()
        if epoch%4 and epoch != cfg['epochs']:
            continue
        model.eval()
        pred = torch.cat([model.sample(image[i],state[i]) for i in np.array_split(dev,4)]).cpu().numpy()
        pos,rot = errors(pred,data['target'][dev])
        mask = data['valid'][dev]
        def rmse(a):
            return float(np.sqrt(np.mean(a**2)))
        score = rmse(pos[:,0]) + 1.5*rmse(rot[:,0]) + .15*(pos[mask].mean()+1.5*rot[mask].mean())
        history.append(dict(epoch=epoch,score=float(score),first_position_rmse_mm=rmse(pos[:,0]),
                            first_rotation_rmse_deg=rmse(rot[:,0]),position_mm=float(pos[mask].mean()),rotation_deg=float(rot[mask].mean())))
        if score < best:
            best, best_epoch = score, epoch
            torch.save(dict(profile=cfg['profile'], weights=model.state_dict(),config=cfg,epoch=epoch),out/'selected.tmp')
        if epoch%12 == 0:
            print(history[-1],flush=True)
    (out/'selected.tmp').replace(out/'path.pt')
    selected=torch.load(out/'path.pt',map_location='cpu',weights_only=True)
    np.savez_compressed(out/'normalization.npz',**{k:v.numpy() for k,v in selected['weights'].items() if k.endswith(('_mean','_scale')) and '.' not in k})
    files = [Path(__file__),Path(cfg['preparer']),Path('policies/wrist_dp/yakancatch_left_path.py'),
             Path('/source/kata/cup_grasp_mask.py'),Path('training/wrist_dp/train_yakancatch_left_path.py')]
    write(out/'training.json',dict(config=cfg,config_sha256=sha256(path),epoch=best_epoch,history=history,
          checkpoint_sha256=sha256(out/'path.pt'),dataset_sha256=sha256(Path(cfg['dataset'])/'manifest.json'),identity=meta,
          normalization_sha256=sha256(out/'normalization.npz'),normalization_split='train only, each prediction offset separately',
          loss='masked residual diffusion x0 SmoothL1; first point weight 3, terminal holds .15',cuda=torch.version.cuda,
          torch=torch.__version__,gpu=torch.cuda.get_device_name(),source_sha256={str(f):sha256(f) for f in files},
          git_revision=os.environ['SOURCE_GIT'],dirty=os.environ['SOURCE_DIRTY'],image_id=os.environ['IMAGE_ID']))
    print('selected',best_epoch,'of',cfg['epochs'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    train(Path(sys.argv[1]))
