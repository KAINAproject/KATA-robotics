"""Check provenance, quantify start offsets, and isolate the effect of clipping table Z."""
import json
import numpy as np
from closure_data import RUN, digest
from closure_eval import rotation, errors, Rotation

def read(file):
    return json.loads(file.read_bytes())
def main():
    meta=read(RUN/'dataset/manifest.json')
    idx={split:[r['episode'] for r in meta['episodes'] if r['split']==split] for split in ('train','validation','test')}
    assert len(set(sum(idx.values(),[])))==30
    for r in meta['episodes']:
        assert digest(RUN/f"dataset/{r['episode']}.npz")==r['sha256']
    def demo(i):
        with np.load(RUN/f'dataset/{i}.npz') as d:return dict(d)
    demos=[demo(i) for i in idx['train']]
    base=np.stack([d['base'] for d in demos])
    end=np.stack([d['action'][-1] for d in demos])
    avg=Rotation.from_matrix(rotation(base)).mean()
    avg_end=Rotation.from_matrix(rotation(end)@rotation(base)).mean()
    start_med=np.median(base[:,:3]*1000,0)
    end_med=np.median((base[:,:3]+end[:,:3])*1000,0)
    report=dict(ids=idx,train_start_mm=start_med.tolist(),train_end_mm=end_med.tolist(),
                clamp='isolate Z clamp max(61 mm, predicted height). No live control or IK margins.',models={})
    for path in [RUN,RUN/'relative']:
        name='relative' if path!=RUN else 'absolute'
        cfg=read(path/'dp3-config.json')
        assert cfg['manifest_sha256']==digest(path/'dataset/manifest.json')==digest(RUN/'dataset/manifest.json')
        assert cfg['train_ids']==idx['train'] and cfg['val_ids']==idx['validation']
        assert cfg['checkpoint_sha256']==digest(path/'dp3.pt')
        d=np.load(path/'dp3-test.npz')
        assert list(d['ids'])==idx['test']
        preds=d['pred']
        ev=read(path/'evaluation.json')['test']
        metrics=np.stack([errors(d['target'],pred) for pred in preds])
        np.testing.assert_allclose(metrics.mean((1,2)),[r['mean'] for r in ev['seeds_metrics']],atol=1e-4)
        if path!=RUN:
            np.testing.assert_allclose(d['raw'][...,9:]+np.stack([demo(i)['base'][9:] for i in idx['test']])[:,None],preds[...,9:])
        rec=dict(seed_mean=metrics.mean((0,1,2)).tolist(),seed_end=metrics[:,:,-1].mean((0,1)).tolist(),
                 phase_mm=metrics[0,:,:,0].mean(1).tolist(),recordings={})
        report['models'][name]=rec
        for key in ['68c320','dd04d7']:
            x=np.load(path/f'{key}-input.npz')
            b=x['base']
            pred=np.load(path/f'{key}-output.npy')
            h=(b[2]-x['floor']+pred[:,2])*1000
            stat=read(path/'counterfactual.json')[key]
            rec['recordings'][key]=dict(start_minus_median_mm=(b[:3]*1000-start_med).tolist(),
                end_minus_median_mm=((b[:3]+pred[-1,:3])*1000-end_med).tolist(),
                start_rotation_diff_deg=float(np.degrees((avg.inv()*Rotation.from_matrix(rotation(b))).magnitude())),
                end_rotation_diff_deg=float(np.degrees((avg_end.inv()*Rotation.from_matrix(rotation(pred[-1])@rotation(b))).magnitude())),
                peak_vertical_clamp_mm=float(max(0,61-h.min())),min_height_mm=float(h.min()),
                first_pinky_step_deg=stat['first_step_finger_deg'][0],min_mesh_mm=stat['min_mm'])
        print(name,'5 seed means',np.round(rec['seed_mean'],2),np.round(rec['seed_end'],2))
    print('raw checks OK',idx)
    (RUN/'checks.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
