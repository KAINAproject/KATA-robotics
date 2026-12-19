"""One-group replacement by train centers. Descriptive sensitivity, not a causal ablation."""
from command_decode import OfflineClosure, Path, torch, np, json
from command_train import observations, SEEDS, errors

@torch.inference_mode()
def check():
    torch.set_float32_matmul_precision('high')
    root=Path('anchored')
    policy=OfflineClosure(root)
    model=policy.model
    meta=json.loads(Path('dataset/manifest.json').read_bytes())
    out={}
    for split in ('validation','test'):
        x,y,base,ids=observations(meta,split)
        ref=np.load(root/(split+'.npz'))
        pred=torch.as_tensor(ref['pred'],device=x.device)
        out[split]={}
        for name,left,right in [('EE',0,9),('joints',9,28),('EE_and_joints',0,28)]:
            z=x.clone()
            z[:,-28:][:,left:right]=model.state_center[left:right]
            changed=torch.stack([model.command(z,k,base=base) for k in SEEDS])
            def avg(other):
                return errors(changed,other).mean((0,1,2)).tolist()
            out[split][name]=dict(prediction_change=avg(pred),mean=avg(y[None].expand_as(changed)))
        for i,ep in enumerate(ids):
            d=np.load(f'dataset/{ep}.npz')
            raw,bounded=policy.predict(d['cloud'],d['origin'],d['state'],d['base_command'])
            assert (bounded[:,9:]>=policy.bounds[0]).all() and (bounded[:,9:]<=policy.bounds[1]).all()
            np.testing.assert_array_equal(raw[:,:9],bounded[:,:9])
            if split=='test':
                np.testing.assert_allclose(raw,np.load(root/'single.npz')['pred'][0,i],atol=.0001)
    print(json.dumps(out,indent=2))
    (root/'sensitivity.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':check()
