import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from sample import sample

root=Path('dataset')
rows=json.loads((root/'manifest.json').read_text())['episodes']
fig,axes=plt.subplots(2,3,figsize=(13,7),facecolor='#101b2b',layout='constrained')
for row in rows:
    ep=row['episode']
    with np.load(root/f'{ep}.npz') as f:
        d=dict(f)
    for j in range(row['samples']):
        data=sample(d,j)
        assert data['point_cloud'].shape==(2,1024,3) and data['action'].shape==(16,21)
        assert data['valid'][0] and (data['point_cloud'][0]==d['point_cloud'][0]).all()
    if ep: continue
    path=d['action'][1:,:3]*1000
    for col,(i,title) in enumerate([(0,'01    Fixed reference'),(1,'02    Hand entry'),(len(path),'03    Grasp')]):
        p=d['point_cloud'][i]*1000
        obj=d['whisk_region'][i]
        for r,(x,y) in enumerate([(0,1),(0,2)]):
            ax=axes[r,col]
            ax.set_facecolor('#142439')
            ax.plot(path[:,x],path[:,y],color='#ff9477',lw=1.6)
            ax.scatter(p[:,x],p[:,y],s=4,c=np.where(obj,'#ffc65b','#54d9ce'),edgecolors='none')
            ax.scatter(*d['action'][i,[x,y]]*1000,c='white',s=50,edgecolor='#ff9477')
            ax.set(xlim=(-130,110),ylim=(-135,105) if not r else (-110,100),aspect='equal')
            ax.tick_params(colors='#a9bfd2',labelsize=8)
            ax.grid(alpha=.12)
            for sp in ax.spines.values(): sp.set_visible(False)
            ax.set_ylabel('YZ'[r]+'  /  mm',color='white')
            if r: ax.set_xlabel('X  /  mm',color='white')
            else: ax.set_title(title,color='white',loc='left',pad=12)
fig.suptitle('CHASEN    /    R 100 mm     •     EP 00      |      Gold   whisk region       Teal   hand region       Coral   palm path',color='white',fontsize=14)
fig.savefig('preview.png',dpi=120)
print(len(rows),sum(r['samples'] for r in rows))
