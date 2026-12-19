"""Test original model on identical RGB inputs, including training references."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from predict import WristServo
from train import GROUPS
from prepare import D,read
from spatial import REV

servo=WristServo()
m=read(D/'manifest.json')
rows={}
for group,sources in GROUPS.items():
    servo.select(group)
    for c in m['clips']:
        if c['source'] not in sources or c['ref']!=c['key']:continue
        with np.load(D/(c['key']+'.npz')) as x:
            rgb=x['rgb'][-1]
        p=servo.predict(rgb,rgb[None])[0]
        rows[c['key']]=dict(mm=np.linalg.norm(p[:3,3])*1000,deg=Rotation.from_matrix(p[:3,:3]).magnitude()*180/np.pi)
        print(c['key'],rows[c['key']])
(REV/'identity-before.json').write_text(json.dumps(rows,indent=2))
