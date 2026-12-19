"""Offline single-example load and decoding checks in a clean training container."""
from time import perf_counter
from command_policy import load_checkpoint, inputs, torch, np, Path, SOURCE, json
from closure_train import sha,SEEDS

@torch.inference_mode()
def verify():
    root=Path('anchored')
    torch.set_float32_matmul_precision('high')
    model,ck=load_checkpoint(root/'best.pt')
    config=json.loads((root/'config.json').read_bytes())
    test=np.load(root/'test.npz')
    assert model.anchor=='last_command' and ck['epoch']==config['epoch']
    assert sha(root/'best.pt')==config['checkpoint_sha256']==str(test['sha256'])
    assert sha(Path('dataset/manifest.json'))==config['manifest_sha256']
    meta=config['contract']
    train=np.stack([np.load(f'dataset/{i}.npz')['action'][:,9:] for i in meta['split']['train']])
    lo,hi=train.min((0,1)),train.max((0,1))
    np.testing.assert_allclose(np.rad2deg(hi[[9,7]]),[90,95],atol=.001)
    limits={'names':meta['command_names'][7:19],'units':'radian','source':'train action extrema only, not hardware limits',
            'lower':lo.tolist(),'upper':hi.tolist(),'manifest_sha256':config['manifest_sha256']}
    (root/'finger_range.json').write_text(json.dumps(limits,indent=2))
    def sample(d):
        x=torch.tensor(inputs(d['cloud'],d['origin'],d['state'])[None],device='cuda')
        base=torch.tensor(d['base_command'][None],dtype=x.dtype,device='cuda')
        return x,base
    preds=[]
    for ep in test['ids']:
        x,base=sample(np.load(f'dataset/{ep}.npz'))
        preds.append(torch.stack([model.command(x,k,base=base)[0] for k in SEEDS]).cpu().numpy())
    p=np.stack(preds,axis=1)
    assert p.shape==test['pred'].shape and np.isfinite(p).all()
    diff=abs(p-test['pred'])
    checks=dict(epoch=ck['epoch'],device=torch.cuda.get_device_name(),sha256=sha(root/'best.pt'),
        batch1_vs_batch5_peak_mm=float(np.linalg.norm(diff[...,:3],axis=-1).max()*1000),
        max_rot6d_delta=float(diff[...,3:9].max()),max_finger_delta_deg=float(np.rad2deg(diff[...,9:].max())))
    durations=[]
    for _ in range(22):
        torch.cuda.synchronize()
        t=perf_counter()
        a=model.command(x,SEEDS[0],base=base).cpu().numpy()
        durations.append(1000*(perf_counter()-t))
    np.testing.assert_allclose(a[0],p[0,-1],atol=1.e-4)
    checks['warm_single_ms_p50_p95_max']=np.percentile(durations[2:],[50,95,100]).tolist()
    checks['warm_count']=20
    for ep in ('68c320','dd04d7'):
        d=np.load(root/(ep+'-input.npz'))
        x,base=sample(d)
        raw=torch.stack([model.command(x,k,base=base)[0] for k in SEEDS]).cpu().numpy()
        assert np.isfinite(raw).all()
        np.savez(root/(ep+'-replay.npz'),raw=raw,base=d['base_command'],seeds=SEEDS)
        z=abs((x[0,-28:]-model.state_center)/model.state_scale).cpu().numpy()
        checks[ep]=dict(description='historical pre-close input only, no new physical trial',
              outside_three_sd=[meta['state'][i] for i in np.flatnonzero(z>3)],
              first_step_mm=np.round(np.linalg.norm(raw[:,0,:3]-d['base_command'][:3],axis=1)*1000,4).tolist(),
              final_mpa_pip_deg=np.rad2deg(raw[:,-1][:,[18,16]]).mean(0).tolist())
    print(checks)
    (root/'verify.json').write_text(json.dumps(checks,indent=2))
    np.savez(root/'single.npz',pred=p,ids=test['ids'],seeds=SEEDS)
if __name__=='__main__':verify()
