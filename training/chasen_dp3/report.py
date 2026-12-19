"""Build a portable offline v4 overlay and paired open-loop plots."""
import json, subprocess, base64
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
src=Path(__file__).resolve().parent
repo=src.parents[1]
out=Path('open_loop')
node=repo.parent/'kaina-policy-platform/foxglove/inference-control-panel/node_modules'
asset=repo/'runs/vgm-vs-20261216/site/robot.json'
meta=json.loads(Path('dataset/manifest.json').read_bytes())
assert json.loads(asset.read_bytes())['jointNames']==meta['joint_order']
episodes=[]
summary=json.loads((out/'summary.json').read_bytes())
for key,stats in summary.items():
    split,epoch=key.split('-')
    files=[np.load(out/f"{epoch}-{r['episode']}.npz") for r in meta['episodes'] if r['split']==split]
    stats['ids']=[r['episode'] for r in meta['episodes'] if r['split']==split]
    stats['fourth_mm']=float(np.mean(np.concatenate([a['mm'][a['valid'][:,3],3] for a in files])))
    stats['last_next_mm']=float(np.mean([a['mm'][-1,0] for a in files]))
    stats['columns']=['EE distance mm','rotation deg','finger MAE rad']
    stats['seed']=43
(out/'summary.json').write_text(json.dumps(summary,indent=2))

fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained',facecolor='#101b2b')
colors=['#e8a765','#58dacf','#b29ef7']
kettle=meta['task'].endswith('kettle with left hand')
selection=json.loads((out/'selection.json').read_bytes()) if (out/'selection.json').is_file() else dict(best=16,epochs=[5,16,30])
groups={e:[] for e in selection['epochs']}
for row in sorted(meta['episodes'],key=lambda r:r['split']):
    if row['split']=='train':continue
    ep=row['episode']
    d=dict(np.load(f'dataset/{ep}.npz'))
    a=np.load(f'cache/{ep}.npz')
    R,c=d['axes'],d['origin']
    def xyz(p):return (p@R.T+c).round(6).tolist()
    cloud=np.rint(d['point_cloud'][1:-1]*1000).astype('<i2')
    record=dict(hand=int(kettle),ep=ep,split=row['split'],q=d['q'][1:-1].tolist(),t=((d['timestamp_ns'][1:]-d['timestamp_ns'][1])*1e-9).tolist(),
                gt=xyz(d['action'][1:,:3]),c=c.tolist(),R=R.tolist(),floor=-float(c@R[:,2]+a['offset']),
                pts=base64.b64encode(cloud.tobytes()).decode(),pred={})
    for epoch in groups:
        z=np.load(out/f'{epoch}-{ep}.npz')
        record['pred'][epoch]=dict(path=xyz(z['pred'][:,:,:3]),err=z['mm'].round(2).tolist(),deg=z['deg'].round(2).tolist())
        if row['split']=='test': groups[epoch].append(np.where(z['valid'],z['mm'],np.nan))
    episodes.append(record)
for axis,title in zip(ax,['Next-step error over the grasp','Error by prediction horizon']):
    axis.set_facecolor('#142439');axis.set_title(title,color='white',pad=12)
    axis.grid(alpha=.14);axis.tick_params(colors='#b4cadd');axis.set_ylabel('Mean left EE error  /  mm' if kettle else 'Mean right EE error  /  mm',color='white')
    for sp in axis.spines.values():sp.set_visible(False)
for (epoch,arr),color in zip(groups.items(),colors):
    x=np.linspace(0,100,51)
    curve=np.mean([np.interp(x,np.linspace(0,100,len(a)),a[:,0]) for a in arr],0)
    ax[0].plot(x,curve,color=color,lw=2,label=f'Epoch {epoch}')
    ax[1].plot(np.arange(1,17),np.nanmean(np.concatenate(arr),0),color=color,lw=2)
ax[0].legend(frameon=False,labelcolor='white')
ax[0].set_xlabel('Hand entry to closure  /  %',color='white')
ax[1].set_xlabel('Future step',color='white')
fig.suptitle(meta.get('target','YAKAN' if kettle else 'CHASEN').upper()+'   /   DP3      •      5 held-out test episodes      •      fixed noise, seed 43',color='white')
fig.savefig(out/'comparison.png',dpi=125)
subprocess.run([node/'@esbuild/linux-arm64/bin/esbuild',src/'overlay.js','--bundle','--minify','--alias:three='+str(node/'three'),'--outfile='+str(out/'bundle.js')],check=True)
html=(src/'overlay.html').read_text().replace('/*SCENES*/',json.dumps(episodes)).replace('/*ROBOT*/',asset.read_text()).replace('/*APP*/',(out/'bundle.js').read_text())
options=''.join(f'<option {"selected" if e==selection["best"] else ""}>{e}</option>' for e in groups)
html=html.replace('<option>5</option><option selected>16</option><option>30</option>',options)
if meta.get('target') in ('chakin','caddy'):
    number,label={'chakin':('09','茶巾'),'caddy':('13','棗')}[meta['target']]
    html=html.replace('所作11','所作'+number).replace('茶筅',label)
if kettle:
    html=html.replace('所作11','所作03').replace('茶筅','やかん').replace('右EE','左EE')
(out/'viewer.html').write_text(html)
