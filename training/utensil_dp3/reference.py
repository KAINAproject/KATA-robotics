"""Pick a representative training reach by distance to the median preclosure EE."""
from pathlib import Path
import json
import numpy as np

meta=json.loads(Path('dataset/manifest.json').read_text())
name=meta['target']
reaches={}
for row in meta['episodes']:
    if row['split']!='train':
        continue
    with np.load(f"dataset/{row['episode']}.npz") as d:
        q=d['q'][1:]
        # End the guidance before index closure. The original ceremony supplies the grip.
        flex=q[:,13]+q[:,14]
        open_frames=np.flatnonzero(flex < .3)
        if len(open_frames)<6: continue
        end=open_frames[-1]+2
        reaches[row['episode']]=d['action'][1:end,:3]
median=np.median([v[-1] for v in reaches.values()],axis=0)
ep=min(reaches,key=lambda k:np.linalg.norm(reaches[k][-1]-median))
print(ep,median,reaches[ep][-1])
ref=dict(target=name,session=meta['session'],episode=ep,xyz=reaches[ep].tolist())
Path(f'../../library/references/{name}-dp3-guide.json').write_text(json.dumps(ref,allow_nan=False)+'\n')
