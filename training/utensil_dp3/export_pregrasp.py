"""Package the validation-selected chasen trajectory model for the XY runtime."""
from pathlib import Path
import json,hashlib,torch
p=Path('weighted.pt')
ck=torch.load(p,map_location='cpu',weights_only=True)
cfg=ck['config']
manifest=Path('dataset/manifest.json').read_bytes()
meta=json.loads(manifest)
assert cfg['manifest']==hashlib.sha256(manifest).hexdigest()
assert cfg['kind']=='weighted' and cfg['endpoint_loss']==1 and 'last open frame' in meta['label']
assert ck['epoch']==min(map(json.loads,Path('weighted.jsonl').read_text().splitlines()),key=lambda r:r['val_end_mm'])['epoch']
assert cfg['sigma']==.005 and cfg['drop']==.20
cfg.update(target='chasen',variant='jitter',contract=meta,horizon=16,manifest_sha256=cfg['manifest'],
           source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
torch.save(ck,'deploy.pt')
print(ck['epoch'],cfg['source_sha256'])
