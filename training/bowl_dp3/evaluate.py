"""Recorded-state rolling open loop, all valid horizons, common root coordinates."""
import csv,json
from train import verify,sha,Path,torch
from eval_xy import XYPolicy,load,predict,rot,np
root=Path('dataset')
out=Path('open_loop')
out.mkdir(exist_ok=True)
contract=verify()
assert contract==json.loads(Path('contract.json').read_bytes())
meta=json.loads((root/'manifest.json').read_bytes())
file=Path('weighted.pt')
ck=torch.load(file,map_location='cpu',weights_only=True)
assert ck['config']['manifest']==contract['manifest']
history=[json.loads(l) for l in Path('weighted.jsonl').read_text().splitlines()]
assert len(history)==30 and ck['epoch']==min(history,key=lambda r:r['val_end_mm'])['epoch']
model=XYPolicy()
model.load_state_dict(ck['model'],strict=True)
torch.set_float32_matmul_precision('high')
model.cuda().eval()
report=dict(epoch=ck['epoch'],checkpoint_sha256=sha(file),contract=contract,seed=43,protocol='fixed reference + current depth cloud, table XY, rolling 16 steps, measured targets in v4 root',splits={})
f=(out/'position_predictions.csv').open('w')
w=csv.writer(f)
w.writerow('split group side episode observation_ns target_ns step gt_x_m gt_y_m gt_z_m pred_x_m pred_y_m pred_z_m error_mm rotation_deg finger_mae_deg'.split())
def dataset(r):return dict(np.load(root/f"{r['episode']}.npz"))
train=[r for r in meta['episodes'] if r['split']=='train']
baseline={s:np.mean([dataset(r)['action'][-1,:3] for r in train if r['side']==s],0) for s in {r['side'] for r in train}}
def metrics(rows):
    e=np.concatenate([r['errors'] for r in rows])
    end=np.stack([r['four'] for r in rows])
    return dict(episodes=len(rows),targets=len(e),mean_mm=e[:,0].mean(),rmse_mm=np.sqrt(np.mean(e[:,0]**2)),axis_mae_mm=np.abs(e[:,3:]).mean(0).tolist(),rotation_deg=e[:,1].mean(),finger_mae_deg=e[:,2].mean(),next_mm=np.mean([r['next'] for r in rows]),four_to_end_mm=end[:,0].mean(),four_rotation_deg=end[:,1].mean(),four_finger_deg=end[:,2].mean(),four_within10=int((end[:,0]<=10).sum()),four_max_mm=end[:,0].max(),constant_end_mm=np.mean([r['constant'] for r in rows]),last_mm=np.mean([r['last'] for r in rows]))
for split in ['validation','test']:
    (x,y,m,ids),_=load(root,meta,split)
    assert ids.unique_consecutive().tolist()==contract['split'][split]
    p=predict(model,x)
    deg=torch.rad2deg(torch.acos((((rot(p)*rot(y)).sum((-1,-2))-1)/2).clamp(-1,1)))
    finger=torch.rad2deg((p[...,9:]-y[...,9:]).abs().mean(-1))
    p,y,m,ids,deg,finger=[v.cpu().numpy() for v in (p,y,m,ids,deg,finger)]
    records=[]
    for r in meta['episodes']:
        if r['split']!=split:continue
        ep=r['episode']
        d=dataset(r)
        sel=ids==ep
        v=m[sel]
        gt,pr=[a[sel,:,:3]@d['axes'].T+d['origin'] for a in (y,p)]
        diff=(pr-gt)*1000
        mm=np.linalg.norm(diff,axis=-1)
        err=np.concatenate([np.stack([mm,deg[sel],finger[sel]],-1),diff],-1)
        assert np.isfinite(err).all() and v[-4,3] and v[-1,0]
        np.savez(out/f'{ep}.npz',pred=p[sel],gt=y[sel],valid=v,mm=mm,deg=deg[sel],finger=finger[sel])
        side=['right','left'][r['side']]
        for i,j in zip(*np.where(v)):
            w.writerow([split,r['group'],side,ep,d['timestamp_ns'][i+1],d['timestamp_ns'][i+2+j],j+1,*gt[i,j],*pr[i,j],*err[i,j,:3]])
        records.append(dict(ep=ep,side=side,group=r['group'],session=r['session'] if 'cup' in r['group'] else r['group'],errors=err[v],four=err[-4,3],last=mm[-1,0],next=mm[:,0].mean(),constant=float(np.linalg.norm(baseline[r['side']]-d['action'][-1,:3])*1000)))
    stats={'all':metrics(records)}
    for key in ['side','group','session']:
        for name in sorted(set(r[key] for r in records)):
            stats[key+'/'+name]=metrics([r for r in records if r[key]==name])
    report['splits'][split]=stats
    print(split,stats['all'])
f.close()
(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
