"""Cut recorded chasen data at the last open observation, before any sustained closure."""
from pathlib import Path
import json, numpy as np, matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(__file__).resolve().parents[2]
src=root/'runs/chasen-dp3-entry/dataset'
out=root/'runs/chasen-pregrasp/dataset'
out.mkdir(exist_ok=True,parents=True)
meta=json.loads((src/'manifest.json').read_bytes())
meta['label']='last open frame before 2 consecutive samples of thumb CM or index flexion > 0.08 rad above median first 5'
times=[];targets=[]
for row in meta['episodes']:
    with np.load(src/f"{row['episode']}.npz") as f:d=dict(f)
    q=d['q'][:,[13,14,16]]
    delta=q-np.median(q[1:6],0)
    closing=delta>.08
    i=int(np.flatnonzero((closing[1:-1]&closing[2:]).any(axis=1))[0])
    assert i>17 and not closing[i].any()
    times.append((d['timestamp_ns'][-1]-d['timestamp_ns'][i])*1e-9)
    if row['split']=='train':targets.append(d['action'][i,:3]*1000)
    row.update(original_grip_ns=row['end_ns'],end_ns=int(d['timestamp_ns'][i]),samples=i-1,pregrasp_index=i)
    data={k:v if k in ('origin','axes') else v[:i-1] if k=='pairs' else v[:i+1] for k,v in d.items()}
    assert data['pairs'][-1,1]==i-1
    np.savez(out/f"{row['episode']}.npz",**data)
    if row['episode']==0:ex=d,delta,i
(out/'manifest.json').write_text(json.dumps(meta,indent=2))
print(len(times),min(times),np.median(times),max(times),np.mean(targets,0),np.std(targets,0))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
d,delta,i=ex
t=(d['timestamp_ns']-d['timestamp_ns'][i])/1e9
fig,(a,b)=plt.subplots(1,2,figsize=(10.5,3.5))
for ax in [a,b]:
 ax.axvspan(0,t[-1],color='#f5e5d9');ax.axvline(0,color='#146966',lw=2);ax.set_xlim(-1.4,t[-1]);ax.set_xlabel('教師点からの時間（秒）')
a.plot(t,delta[:,2],label='親指 CM');a.plot(t,delta[:,1],label='人差し指');a.axhline(.08,ls=':',color='gray');a.legend();a.set_title('開いた状態からの関節角の変化（rad）')
b.plot(t[1:],d['action'][1:][:,0]*1000,color='#355b87');b.scatter(0,d['action'][i,0]*1000,s=85,color='#146966',zorder=5);b.set_title('EEの奥行き X（mm）')
fig.suptitle('茶筅・実演0　緑線が握り開始直前の教師点。薄橙の区間は学習から除外',size=14)
fig.tight_layout();fig.savefig(out.parent/'label.png',dpi=105)
