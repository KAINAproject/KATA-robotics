"""Measure raw commands against demonstration commands, with no IK, clamping or robot motion."""
import json
from itertools import combinations
import numpy as np
from closure_eval import errors, stats, rotation
from command_data import RUN, OLD, GRID, style, plt, digest, Arm, pose9

ANCHOR=RUN/'anchored'
UNITS=['EE position (mm)','EE orientation geodesic (deg)','mean absolute finger error (deg)']
FOCUS=[18,16]  # thumb MPA, index PIP in the 21-component target
def read(p):
    return json.loads(p.read_bytes())

def summarize(p,y,base,dt,names):
    e=errors(p,y)
    f=np.rad2deg(np.abs(p[...,9:]-y[...,9:]))
    start=np.broadcast_to(base[None,:,None,:],(*p.shape[:2],1,21))
    series=np.concatenate((start,p),axis=2)
    step=errors(series[:,:,1:],series[:,:,:-1])
    motion={'first_step_mean':step[:,:,0].mean((0,1)).tolist(),
            'first_step_max':step[:,:,0].max((0,1)).tolist(),
            'peak_step':step.max((0,1,2)).tolist()}
    for key,v in [('xyz_mm',series[...,:3]*1000),('finger_deg',np.rad2deg(series[...,9:]))]:
        for i,label in enumerate(['step','velocity','acceleration','jerk']):
            diff=np.diff(v,n=max(i,1),axis=2)/dt**i
            s=stats(abs(diff) if key=='finger_deg' else np.linalg.norm(diff,axis=-1))
            if key=='finger_deg':
                s['worst']=names[int(abs(diff).max((0,1,2)).argmax())]
            motion[key+'_'+label]=s
    out=dict(mean=e.mean((0,1,2)).tolist(),end=e[:,:,-1].mean((0,1)).tolist(),
        per_episode=e.mean((0,2)).tolist(),per_episode_end=e[:,:,-1].mean(0).tolist(),
        per_seed=e.mean((1,2)).tolist(),p95=np.percentile(e,95,axis=(0,1,2)).tolist(),
        end_mpa_pip_deg=np.rad2deg(p[:,:,-1][...,FOCUS]).mean((0,1)).tolist(),
        end_mpa_pip_mae_deg=f[:,:,-1][...,np.subtract(FOCUS,9)].mean((0,1)).tolist(),
        end_xyz_bias_mm=((p[:,:,-1,:3]-y[None,:,-1,:3])*1000).mean((0,1)).tolist(),
        finger_mae_deg=f.mean((0,1,2)).tolist(),finger_mse_deg2=(f**2).mean((0,1,2)).tolist(),
        ee_squared_distance_mm2=float((e[...,0]**2).mean()),orientation_mse_deg2=float((e[...,1]**2).mean()),
        motion=motion)
    if len(p)>1:
        out['first_xyz_std_norm_mm']=stats(np.linalg.norm(p[:,:,0,:3].std(axis=0),axis=-1)*1000)
        pair=np.stack([errors(a,b) for a,b in combinations(p,2)])
        out['first_pair_rms']=np.sqrt((pair[:,:,0]**2).mean((0,1))).tolist()
        out['all_pair_rms']=np.sqrt((pair**2).mean((0,1,2))).tolist()
    return out

def split_data(split):
    a,b=[dict(np.load(r/(split+'.npz'))) for r in (RUN,ANCHOR)]
    for k in ('target','ids','base','seeds','old'):
        np.testing.assert_allclose(a[k],b[k],atol=1e-6)
    for root,d in ((RUN,a),(ANCHOR,b)):
        assert str(d['sha256'])==digest(root/'best.pt')==read(root/'config.json')['checkpoint_sha256']
    return b['ids'],b['base'],b['target'],dict(old=b['old'],measured=a['pred'],anchored=b['pred'],
           median=b['median'][None],teacher=b['target'][None])

def archived_inputs(arm):
    # These two earlier playback captures are only for offline sanity checks.
    for ep in ('68c320','dd04d7'):
        with np.load(OLD/(ep+'-input.npz')) as d,np.load(OLD/(ep+'-handoff.npz')) as h:
            q=d['q'][0]
            c=h['command']
            f=pose9(arm.fk(np.stack([q,c]))[-1],d['origin'],d['axes'])
            np.testing.assert_allclose(f[0],d['base'][:9],atol=1.e-5)
            np.savez(ANCHOR/(ep+'-input.npz'),cloud=d['cloud'],origin=d['origin'],
                     state=np.r_[f[0],q[:19]].astype('f'),base_command=np.r_[f[1],c[7:19]].astype('f'))

def evaluate():
    meta=read(RUN/'dataset/manifest.json')
    arm=Arm()
    archived_inputs(arm)
    names=meta['command_names'][7:19]
    out=dict(unit=UNITS,reference='all models vs recorded position commands at 16 equal closure phases, raw before IK or limits',
       overlap='not applicable, one shot from a single causal observation pair',duration_s=meta['duration_s'],
       seeds=[43,44,45,46,47],joint_names=names,manifest_sha256=digest(RUN/'dataset/manifest.json'),
       prior_sha256=digest(OLD/'relative/dp3.pt'),gate='offline only, no physical grasp or tracking inferred')
    assert len(set(sum(meta['split'].values(),[])))==30
    for k,directory in [('measured',RUN),('anchored',ANCHOR)]:
        cfg=read(directory/'config.json')
        log=list(map(json.loads,(directory/'training.jsonl').read_text().splitlines()))
        best=min(log,key=lambda r:r['score'])
        assert cfg['epoch']==best['epoch'] and cfg['manifest_sha256']==out['manifest_sha256']
        assert cfg['eval_seeds']==out['seeds'] and len(log)==40
        out[k]=dict(epoch=cfg['epoch'],checkpoint_sha256=cfg['checkpoint_sha256'],validation_selection=best)
    for r in meta['episodes']:
        path=RUN/f"dataset/{r['episode']}.npz"
        assert digest(path)==r['sha256']
        with np.load(path) as d:
            assert d['reference_ns']<d['timestamp_ns'][0]<r['onset_ns'] and (d['measured_ns']<=d['timestamp_ns']).all()
            assert (d['command_ns']<=d['timestamp_ns']).all() and np.diff(d['timestamp_ns']).min()>0
            measured=pose9(arm.fk(d['measured'])[-1],d['origin'],d['axes'])
            target=pose9(arm.fk(d['command'])[-1],d['origin'],d['axes'])
            np.testing.assert_allclose(d['state'],np.r_[measured[0],d['measured'][0,:19]],atol=1e-6)
            np.testing.assert_allclose(np.vstack((d['base_command'],d['action'])),np.c_[target,d['command'][:,7:19]],atol=1e-6)
    for split in ('validation','test'):
        ids,base,y,paths=split_data(split)
        assert ids.tolist()==meta['split'][split]
        for i,ep in enumerate(ids):
            with np.load(RUN/f'dataset/{ep}.npz') as d:
                np.testing.assert_array_equal(d['action'],y[i])
                np.testing.assert_array_equal(d['base_command'],base[i])
        out[split]=dict(ids=ids.tolist())
        for k,p in paths.items():
            assert p.shape[1:]==(5,16,21) and np.isfinite(p).all()
            assert np.max(abs(np.linalg.det(rotation(p))-1))<1e-5
            m=summarize(p,y,base,meta['duration_s']/16,names)
            out[split][k]=m
            print(split,k,'mean, end, MPA/PIP, first step',*[np.round(m[key],3) for key in ('mean','end','end_mpa_pip_deg')],np.round(m['motion']['first_step_mean'],3))
        for key in ('anchored','measured'):
            np.testing.assert_allclose(out['validation'][key]['mean'],out[key]['validation_selection']['mean'],atol=.005)
    (RUN/'evaluation.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    return out

def plot(out):
    style()
    ids,base,y,paths=split_data('test')
    fig,axes=plt.subplots(2,2,figsize=(11.8,6.65))
    fig.subplots_adjust(left=.075,right=.97,top=.765,bottom=.125,hspace=.56,wspace=.22)
    fig.text(.039,.924,'茶筅の握り込み　｜　教示指令にどれだけ近づいたか',size=18,weight='bold')
    fig.text(.04,.858,'未学習の5実演で比較　　各実演を16区間に揃え、乱数シード5通りの予測を平均',size=10.8)
    colors={'teacher':'#263b53','old':'#cd6836','anchored':'#00877a'}
    labels={'teacher':'教示指令','old':'現行DP3','anchored':'再学習DP3（直前指令基準）'}
    x=GRID*100
    for ax,k,title in zip(axes[0],FOCUS,['親指 MPA の指令角（°）','人差し指 PIP の指令角（°）']):
        for key in ('teacher','old','anchored'):
            p=paths[key]
            vals=np.rad2deg(np.r_[base[:,k].mean(),p[...,k].mean((0,1))])
            ax.plot(x,vals,color=colors[key],lw=2.3 if key!='teacher' else 1.9,ls='--' if key=='teacher' else '-',
                    label=labels[key],zorder=4 if key=='teacher' else 2)
        ax.set(yticks=[0,30,60,90],ylim=(-20,105))
        ax.set_title(title,loc='left',size=12)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.975,.92),
               fontsize=10,ncol=3,frameon=False,handlelength=2, columnspacing=1.25)
    for ax,k,title in zip(axes[1],[0,2],['右掌の位置誤差（mm）','右指12関節の平均絶対誤差（°）']):
        for key in ('old','anchored'):
            v=errors(paths[key],y).mean((0,1))[:,k]
            ax.plot(x[1:],v,color=colors[key],lw=2.2,marker='o',ms=3)
        ax.set_ylim(bottom=0)
        ax.set_title(title,loc='left',size=12)
    for ax in axes.flat:
        ax.set(xlim=(0,100),xticks=[0,25,50,75,100])
        ax.grid(axis='y',alpha=.18)
    fig.text(.5,.057,'握り込みの進み具合（%）',ha='center',size=10.5)
    fig.text(.5,.012,'実測姿勢は開始時のみ入力。図はIK・動作制限をかける前の指令で、実機で到達した角度や把持成功率は示していません。',ha='center',size=9,color='#4f687b')
    fig.savefig(RUN/'results.png',dpi=134)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    fig.subplots_adjust(left=.075,right=.97,top=.74,bottom=.20,wspace=.24)
    fig.text(.03,.88,'握り込みDP3　｜　学習と検証',size=17,weight='bold')
    for r,c,label in [(RUN,'#cd6836','実測基準'),(ANCHOR,'#00877a','直前指令基準')]:
        rows=list(map(json.loads,(r/'training.jsonl').read_text().splitlines()))
        for ax,k,title in zip(axes,['loss','score'],['学習損失','検証スコア（低いほど良い）']):
            ax.plot([v['epoch'] for v in rows],[v[k] for v in rows],color=c,label=label,lw=2)
            ax.set_title(title,loc='left',size=11);ax.set_xlabel('エポック');ax.grid(axis='y',alpha=.16)
            if k=='score':
                v=min(rows,key=lambda v:v[k]);ax.scatter(v['epoch'],v[k],s=55,color=c)
    axes[0].legend(frameon=False)
    fig.savefig(RUN/'curves.png',dpi=128)
    plt.close(fig)
if __name__=='__main__':plot(evaluate())
