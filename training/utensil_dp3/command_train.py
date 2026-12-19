"""Offline run. scripts/train-vgm-vs runs/chasen-closure-command ../utensil_dp3/command_train"""
import os
from train_xy import SOURCE, Path, TABLE, torch, nn, np, json, XYPolicy
from closure_train import sha, errors, SEEDS, infer
from command_policy import CommandDP3, inputs, absolute, load_checkpoint

DATA=Path('dataset').resolve()
PREVIOUS=SOURCE/'runs/chasen-closure/relative'
def observations(meta,split):
    ids=meta['split'][split]
    assert ids==[r['episode'] for r in meta['episodes'] if r['split']==split]
    x=[];y=[];base=[]
    for i in ids:
        f=DATA/f'{i}.npz'
        assert sha(f)==next(r['sha256'] for r in meta['episodes'] if r['episode']==i)
        with np.load(f) as d:
            assert d['measured_ns'][0]<=d['timestamp_ns'][0] and (d['command_ns']<=d['timestamp_ns']).all()
            x.append(inputs(d['cloud'],d['origin'],d['state']))
            y.append(d['action'])
            base.append(d['base_command'])
    return tuple(torch.as_tensor(np.stack(z),device='cuda') for z in (x,y,base))+(ids,)

def score(model,x,y,base):
    pred=torch.stack([model.command(x,k,base=base) for k in SEEDS])
    e=errors(y[None].expand_as(pred),pred)
    avg=e.mean((0,1,2))
    end=e[:,:,-1].mean((0,1))
    focus=torch.rad2deg((y[None,...,[16,18]]-pred[...,[16,18]]).abs()).mean()
    loss=((avg+end)/x.new_tensor([5.,5.,10.])).sum()+focus/10
    return dict(score=float(loss),mean=avg.tolist(),end=end.tolist(),index_thumb_deg=float(focus))

def old_model():
    path=PREVIOUS/'dp3.pt'
    assert sha(path)=='1d5bad3b5627ad1a5ac684e6dc31db50701eee0bd41beb01c50bc17660986504'
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['epoch']==80 and ck['config']['finger_target']=='delta_rad_from_start'
    net=XYPolicy().cuda().eval()
    net.load_state_dict(ck['model'],strict=True)
    return net

@torch.inference_mode()
def old_command(old,x,base,seed):
    # Match the old service's handoff before IK/step limits: arm delta from last command,
    # finger delta from measurement with the command/feedback gap faded out.
    z=infer(old,x[:,:-28],'dp3',seed)
    observed_fingers=x[:,-12:]
    u=torch.arange(1,17,device=x.device,dtype=x.dtype)[None,:,None]/16
    z[...,9:]+=base[:,None,9:]+(u**3*(10+u*(-15+6*u)))*(observed_fingers[:,None,:]-base[:,None,9:])
    return absolute(z,base)

def train(anchor):
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('high')
    manifest=DATA/'manifest.json'
    meta=json.loads(manifest.read_bytes())
    assert meta['version']=='chasen-command-closure-v1' and list(map(len,meta['split'].values()))==[20,5,5]
    x,y,base,ids=observations(meta,'train')
    vx,vy,vbase,val_ids=observations(meta,'validation')
    model=CommandDP3(anchor).cuda()
    model.rng=torch.Generator(device='cuda').manual_seed(4321)
    clean=model.fit_normalization(x,y,base)
    epochs=400
    cfg=dict(kind='chasen-command-dp3',contract=meta,train_ids=ids,val_ids=val_ids,table=TABLE.tolist(),
        input_order=['cloud[2,1024,3]','table_xy[2]','measured_xyz_rot6d[9]','measured_arm_fingers[19]'],
        pose_anchor=anchor,target='absolute command, internal left-relative rotation and translation from '+anchor+' EE, absolute finger rad',
        seed=42,aug_seed=4321,eval_seeds=SEEDS,sigma_m=.005,clip_sigma=2,table_drop=.2,
        epochs=epochs,batch_size=len(x),optimizer='AdamW',lr=.0003,weights='raw',ddim_steps=10,prediction='x0',
        selection='validation every 10 epochs; 5 seeds; (mean+end) mm/5 + deg/5 + finger deg/10, plus index PIP and thumb MPA MAE/10',
        norm='training only, median and std per phase in '+anchor+'-relative pose and absolute finger coordinates',
        manifest_sha256=sha(manifest),git=os.environ['SOURCE_GIT'],dirty=os.environ['SOURCE_DIRTY'],
        image=os.environ['IMAGE_ID'],torch=str(torch.__version__),numpy=np.__version__,
        gpu=torch.cuda.get_device_name(),cuda=str(torch.version.cuda),float32_matmul_precision='high',
        scripts={p.name:sha(p) for p in [*[Path(__file__).with_name(k+'.py') for k in
            ('command_train','command_policy','closure_train','train_xy','eval_xy')],SOURCE/'kata/trajectory/chasen_model.py']})
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.000015)
    best=float('inf')
    log=open('training.jsonl','w')
    for epoch in range(1,epochs+1):
        model.train()
        t=torch.randint(100,(len(x),),device='cuda')
        a=model.alpha[t,None,None]
        noisy=a.sqrt()*clean+(1-a).sqrt()*torch.randn_like(clean)
        pred=model.net(noisy,t,global_cond=model.encode(x))
        diff=nn.functional.smooth_l1_loss(pred,clean,reduction='none',beta=.5)
        loss=diff[...,:3].mean()+diff[...,3:9].mean()+diff[...,9:].mean()+diff[...,[15,16,18,19]].mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if epoch%10:continue
        model.eval()
        row=dict(epoch=epoch,loss=float(loss.detach()),**score(model,vx,vy,vbase))
        print(json.dumps(row),file=log,flush=True)
        if row['score']<best:
            best=row['score']
            torch.save(dict(config=cfg,model=model.state_dict(),epoch=epoch),'best.pt')
        if epoch%50==0:print(row)
    log.close()
    torch.save(dict(config=cfg,model=model.state_dict(),epoch=epoch),'last.pt')
    export()

@torch.inference_mode()
def export():
    torch.set_float32_matmul_precision('high')
    model,ck=load_checkpoint(Path('best.pt'))
    cfg=ck['config']
    meta=cfg['contract']
    assert sha(DATA/'manifest.json')==cfg['manifest_sha256']
    selected=min(map(json.loads,Path('training.jsonl').read_text().splitlines()),key=lambda r:r['score'])
    assert selected['epoch']==ck['epoch']
    print('selected',ck['epoch'],'score',selected['score'])
    params={k:getattr(model,k).tolist() for k in ['mean','scale','center','spread','state_center','state_scale']}
    Path('config.json').write_text(json.dumps(dict(**cfg,epoch=ck['epoch'],checkpoint_sha256=sha(Path('best.pt')),normalization_params=params),indent=2))
    old=old_model()
    for split in ('validation','test'):
        x,y,base,ids=observations(meta,split)
        new=torch.stack([model.command(x,k,base=base) for k in SEEDS])
        prior=torch.stack([old_command(old,x,base,k) for k in SEEDS])
        median=absolute(model.mean[None].expand(len(x),-1,-1),model.pose_origin(x,base))
        assert torch.isfinite(new).all() and torch.isfinite(prior).all()
        np.savez(split+'.npz',ids=ids,seeds=SEEDS,target=y.cpu().numpy(),base=base.cpu().numpy(),pred=new.cpu().numpy(),
                 old=prior.cpu().numpy(),median=median.cpu().numpy(),sha256=sha(Path('best.pt')))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--export-only',action='store_true')
    parser.add_argument('--anchored',action='store_true')
    args=parser.parse_args()
    if args.anchored:
        Path('anchored').mkdir(exist_ok=True)
        os.chdir('anchored')
    if args.export_only:export()
    else:train('last_command' if args.anchored else 'measured')
