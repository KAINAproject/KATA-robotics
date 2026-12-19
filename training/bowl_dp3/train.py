"""One shared XYPolicy. Use the chasen weighted trajectory objective unchanged."""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'utensil_dp3'))
import torch
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    root=Path('dataset')
    manifest=root/'manifest.json'
    meta=json.loads(manifest.read_bytes())
    ids={k:[] for k in ['train','validation','test']}
    sources={}
    for r in meta['episodes']:
        i=r['episode']
        assert sha(root/f'{i}.npz')==r['sha256']
        ids[r['split']].append(i)
        for h in r['mcaps']:
            assert sources.setdefault(h,r['split'])==r['split']
    return dict(split=ids,manifest=sha(manifest),code={p.name:sha(p) for p in [Path(__file__),*[Path('/source/training/utensil_dp3')/f'{k}.py' for k in ('endpoint','train_xy','eval_xy')],Path('/source/kata/trajectory/chasen_model.py')]})
if __name__=='__main__':
    from endpoint import train
    config=verify()
    print(config,flush=True)
    Path('contract.json').write_text(json.dumps(config,indent=2))
    torch.set_float32_matmul_precision('high')
    train('weighted')
