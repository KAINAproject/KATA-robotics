"""Offline analysis, one independent row per recorded demonstration or live attempt."""
from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
root=Path(__file__).resolve().parents[2]
out=root/'runs/table-xy'
out.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_bytes())
task=read(root/'library/tasks/sadocompletev2.8.json')
table=np.array(read(root/'assets/reference/reference.json')['anchors']['table'])
def xy(pos):
    return dict(zip('xy',((np.array(pos)-table[:3,3])@table[:3,:2])*1000))
names={'chasen':'chasen-dp3-entry','chakin':'chakin-dp3','caddy':'caddy-dp3','kettle':'yakan-dp3'}
labels=dict(chasen='茶筅',chakin='茶巾',caddy='棗',kettle='やかん')
demo=[]; live=[]; errors={}
for n,folder in names.items():
    rule=task[n+'_dp3']
    r=root/'runs'/folder
    model=r/('continued-30' if n=='chasen' else 'models')/'best.pt'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==rule['sha256']
    for row in read(r/'dataset/manifest.json')['episodes']:
        ep=row['episode']
        with np.load(r/f'dataset/{ep}.npz') as d:
            a=d['action'][:,:3]*1000
            record=dict(name=n,episode=ep,split=row['split'],**xy(d['origin']),**dict(zip(['ex','ey','ez'],a[-1])))
        if row['split']!='train':
            with np.load(r/f"open_loop/{rule['epoch']}-{ep}.npz") as p:
                v=p['valid'][:,3].astype(bool)
                er=(p['pred'][:,3,:3]-p['gt'][:,3,:3])[v]*1000
                assert len(er)
                errors[n,ep]=er
                record.update(mm=np.linalg.norm(er,axis=1).mean(),end4=np.linalg.norm(er[-1]),**dict(zip(['bx','by','bz'],er.mean(0))))
        demo.append(record)
    for path in sorted((root/'runs').glob(f'*/step-*/{n}-dp3.json')):
        run=path.parents[1]
        cfg=read(run/'profiles/sadocomplete.json')[n+'_dp3']
        trace=read(path)
        if not any('segment_id' in t for t in trace):continue
        shot=read(run/f'operator-{n}-grasp.json')
        if not 0<=int(trace[0]['ns'])-int(shot['monotonic_ns'])<10**10:continue
        rows=[t for t in trace if 'contact_error_m' in t]
        t=rows[-1]
        cut=t.get('closure_reason')=='stationary' or ('action' not in t and t['contact_error_m']<=cfg.get('closure_tolerance_m',.015))
        live.append(dict(name=n,run=run.name,**xy(shot.get('measured_xyz_m',shot['xyz_m'])),current=cfg==rule,
                         floor=cfg.get('min_ee_height_m',0)*1000,first=rows[0]['contact_error_m']*1000,
                         last=t['contact_error_m']*1000,seconds=(t['ns']-rows[0]['ns'])*1e-9,gate=cut,
                         stationary=t.get('closure_reason')=='stationary'))
D=pd.DataFrame(demo);L=pd.DataFrame(live)
D.to_csv(out/'demo.csv',index=False);L.to_csv(out/'live.csv',index=False)
rng=np.random.default_rng(42)
def loo(x,y):
    # Intercept vs XY, episode-wise leave-one-out. Multivariate response.
    def score(z):
        h=z@np.linalg.pinv(z)
        residual=(y-h@y)/(1-np.diag(h))[:,None]
        return np.linalg.norm(residual,axis=1).mean()
    ones=np.ones((len(x),1))
    return score(ones),score(np.c_[ones,x])
def association(x,y):
    x=x-x.mean(0);y=y-y.mean(0)
    h=x@np.linalg.pinv(x)
    stat=lambda a:np.sum((h@a)**2,axis=(-2,-1))/np.sum(y*y)
    r2=stat(y)
    perm=rng.permuted(np.tile(np.arange(len(x)),(9999,1)),axis=1)
    return r2,(1+(stat(y[perm])>=r2).sum())/10000
def describe(d,cols):
    x=d[['x','y']].values;y=d[cols].values
    return np.round([*association(x,y),*loo(x,y)],4)
def corr(d,col):
    return np.round([pearsonr(d[k],d[col])[0] for k in 'xy']+[spearmanr(d[k],d[col])[0] for k in 'xy'],3)
for n in names:
    d=D[D.name==n];p=d.dropna(subset=['mm']);l=L[(L.name==n)&L.current]
    print(n,len(d),len(p),'demo',describe(d,['ex','ey','ez']),'bias',describe(p,['bx','by','bz']),'err',describe(p,['mm']),corr(p,'mm'),'last4',corr(p,'end4'))
    print('live',len(l),l.gate.sum(),l.stationary.sum())
    if len(l)>5:
        print(l[['x','y','last','seconds','gate']].round(1).to_string(index=False))
        for y in ['last','seconds','first']:print(y,corr(l,y),describe(l,[y]))
    # Predict held-out test residuals from validation only. Weight each demo equally.
    tr=p[p.split=='validation'];te=p[p.split=='test']
    X=tr[['x','y']].values; Y=tr[['bx','by','bz']].values
    center=X.mean(0);scale=X.std(0)
    Z=(X-center)/scale
    coef=np.linalg.solve(Z.T@Z+np.eye(2)*len(tr),Z.T@(Y-Y.mean(0)))
    result=[]
    for row in te.itertuples():
        err=errors[n,row.episode]
        offset=((np.array([row.x,row.y])-center)/scale)@coef
        result.append([np.linalg.norm(err-b,axis=1).mean() for b in (0,Y.mean(0),Y.mean(0)+offset)])
    print('test raw/constant/xy',np.mean(result,0).round(2),'wins',sum(z[2]<z[1] for z in result))
    D.loc[te.index,['raw','constant','xy_bias']]=np.array(result)
D.to_csv(out/'demo.csv',index=False)
