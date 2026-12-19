from pathlib import Path
import json,base64
import numpy as np
root=Path('dataset')
data=[]
for row in json.loads((root/'manifest.json').read_text())['episodes']:
    a=np.load(root/f"{row['episode']}.npz")
    pts=np.rint(a['point_cloud']*1000).astype('<i2')
    pts[:,:,0]+=a['object_region'].astype('i2')*2000
    data.append(dict(ep=row['episode'],split=row['split'],p=base64.b64encode(pts.tobytes()).decode(),
        t=((a['timestamp_ns']-a['timestamp_ns'][0])/1e9).round(2).tolist(),
        path=(a['action'][:,:3]*1000).round(1).tolist(),finger=np.rad2deg(a['action'][:,16]).round(1).tolist()))
Path('viewer.html').write_text(Path(__file__).with_suffix('.html').read_text().replace('/*DATA*/',json.dumps(data)))
