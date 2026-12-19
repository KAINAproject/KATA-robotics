"""Right-hand closure: causal D435 / measured state and future KainaCommand targets."""
import sys,json
from pathlib import Path
import numpy as np
from closure_data import ROOT, RUN as OLD, GRID, style, plt, digest
from closure_geometry import Arm
sys.path.insert(0,str(ROOT))
from kata.chasen_dp3 import crop, observe

RUN=ROOT/'runs/chasen-closure-command'
TRACE=OLD/'tracking'
def pose9(tf,origin,axes):
    rot=axes.T@tf[:,:3,:3]
    return np.c_[(tf[:,:3,3]-origin)@axes,rot[:,:,0],rot[:,:,1]]

def build():
    arm=Arm()
    data=RUN/'dataset'
    data.mkdir(exist_ok=True)
    meta=json.loads((OLD/'dataset/manifest.json').read_bytes())
    source=json.loads(Path(meta['source']).read_bytes())
    assert meta['session']==source['session_id'] and not source['drops']
    joints=source['robot']['command_joint_names']
    assert meta['joint_order']==source['robot']['policy_joint_names'] and len(joints)==38
    geometry=ROOT/'runs/chasen-dp3-entry/geometry.npz'
    g=np.load(geometry)
    rays=g['rays']*np.float32(g['scale'])
    mount=g['mount'][:3,3].astype('f')
    rows=[]
    for row in meta['episodes']:
        ep=row['episode']
        src=OLD/f'dataset/{ep}.npz'
        assert digest(src)==row['sha256']
        d=np.load(src)
        frame=RUN/f'observations/{ep}.npz'
        obs=np.load(frame)
        trace=TRACE/f'{ep}.npz'
        f=np.load(trace)
        t0,t1=int(obs['stamp']),row['end_ns']
        stamps=t0+np.rint(GRID*(t1-t0)).astype('i8')
        ct=f['cst'][:,0];jt=f['jst'][:,0]
        assert np.all(np.diff(ct)>=0) and np.all(np.diff(jt)>=0)
        ci=np.searchsorted(ct,stamps,'right')-1
        ji=np.searchsorted(jt,stamps,'right')-1
        assert t0<int(obs['onset'])<t1 and min(ci)>=0 and min(ji)>=0
        ages=stamps-ct[ci]; ja=stamps-jt[ji]
        assert max(ages)<50000000 and max(ja)<50000000 and (f['modes'][ci,:19]==1).all()
        # Only the first measured sample enters the model. The others are retained for diagnostics.
        meas=f['obs'][ji]; cmd=f['command'][ci]
        origin=d['origin'];axes=d['axes']
        m_fk=arm.fk(meas)[-1]; c_fk=arm.fk(cmd)[-1]
        mp=pose9(m_fk,origin,axes)
        cp=pose9(c_fk,origin,axes)
        state=np.r_[mp[0],meas[0,:19]].astype('f')
        targets=np.c_[cp,cmd[:,7:19]].astype('f')
        assert targets.shape==(17,21) and state.shape==(28,)
        depth=obs['depth']
        pts=rays*depth[...,None]+mount
        kept,mask=crop(pts[depth>0],origin,axes,float(d['floor']),m_fk[0])
        cloud,_,counts=observe(kept,mask,np.random.default_rng(42))
        assert counts[1]>=meta['min_hand_points'] and cloud is not None
        clouds=np.stack([d['cloud'][0],cloud])
        assert clouds.shape==(2,1024,3) and np.linalg.norm(clouds,axis=2).max()<=.100001
        assert np.isfinite(np.r_[state,targets.ravel(),clouds.ravel()]).all()
        path=data/f'{ep}.npz'
        np.savez(path,cloud=clouds,state=state,action=targets[1:],base_command=targets[0],origin=origin,axes=axes,
                 floor=d['floor'],measured=meas,command=cmd,measured_pose=mp,timestamp_ns=stamps,
                 reference_ns=row['reference_ns'],command_ns=ct[ci],measured_ns=jt[ji])
        row={k:row[k] for k in ['episode','split','source','mcap_sha256','success','reference_ns','end_ns']}
        rows.append(dict(**row,start_ns=t0,onset_ns=int(obs['onset']),duration_s=(t1-t0)*1e-9,
               input_age_ms=float(ja[0])*1e-6,max_target_age_ms=float(ages.max())*1e-6,counts=counts,
               sha256=digest(path),trace_sha256=digest(trace),depth_sha256=digest(frame)))
    split={k:[r['episode'] for r in rows if r['split']==k] for k in ['train','validation','test']}
    assert list(map(len,split.values()))==[20,5,5] and len(set(sum(split.values(),[])))==30
    assert split==json.loads((OLD/'checks.json').read_bytes())['ids']
    pose_names=['x_m','y_m','z_m','R00','R10','R20','R01','R11','R21']
    contract={k:meta[k] for k in ('session','clock','camera','crop_radius_m','min_hand_points','frame','table_clearance_m','hashes','joint_order','source')}
    contract.update(version='chasen-command-closure-v1',episodes=rows,split=split,task='right chasen closure',
        input='D435 xyz initial/last before command onset, measured right palm in initial object frame, 19 measured right joint angles in radians, object table XY',
        state=pose_names+meta['joint_order'][:19],command_names=joints,action=pose_names+joints[7:19],
        observation_topic='/joint_states',target_topic='/kaina/kainacommand/command',
        action_mode='absolute object frame FK of commanded right arm and absolute right finger targets in radians',
        onset='first persistent 20 ms index MP, index PIP or thumb MPA target rise >0.08 rad over initial median',
        sync='MCAP reception time; final D435 before onset; last available measured joints at or before D435; last position command at or before each of 16 future targets',
        end=meta['end'],horizon=16,phase=GRID[1:].tolist(),duration_s=float(np.median([r['duration_s'] for r in rows if r['split']=='train'])),
        previous_manifest=digest(OLD/'dataset/manifest.json'),geometry=digest(geometry),arm_files=arm.files,
        preprocessing={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('command_observation.py'),TRACE/'extract.py',
                   Path(__file__).with_name('closure_geometry.py'),ROOT/'kata/chasen_dp3.py')})
    (data/'manifest.json').write_text(json.dumps(contract,indent=2))
    print(split,'duration',contract['duration_s'],'max age ms',max(r['input_age_ms'] for r in rows),max(r['max_target_age_ms'] for r in rows))
    return contract

def preview(meta):
    style()
    ds=[dict(np.load(RUN/f'dataset/{i}.npz')) for i in meta['split']['train']]
    c=np.stack([np.vstack([d['base_command'],d['action']]) for d in ds])
    q=np.stack([np.c_[d['measured_pose'],d['measured'][:,7:19]] for d in ds])
    centers=[d['state'] for d in ds]
    np.testing.assert_allclose(np.stack(centers)[:,:9],q[:,0,:9],atol=1e-6)
    fig,axes=plt.subplots(2,2,figsize=(11,6.1))
    fig.subplots_adjust(left=.08,right=.97,top=.78,bottom=.11,hspace=.45,wspace=.21)
    fig.text(.033,.93,'握り込みDP3　｜　指令を教師にした学習データ',size=18,weight='bold')
    fig.text(.033,.861,'学習用20実演の中央値と中央50%　　● 入力時の実測　　緑は実測の推移　　橙は学習する16点の指令',size=10.6)
    for ax,k,title in zip(axes.flat,[1,2,18,16],['右掌のY位置（左が正、mm）','机からの右掌の高さ（mm）','親指 MPA（°）','人差し指 PIP（°）']):
        for v,color in [(q,'#0d7879'),(c,'#cb5c27')]:
            y=v[:,:,k]*1000 if k<3 else np.rad2deg(v[:,:,k])
            if k==2:y=y-1000*np.array([d['floor'] for d in ds])[:,None]
            lo,md,hi=np.percentile(y,[25,50,75],axis=0)
            ax.fill_between(GRID*100,lo,hi,color=color,alpha=.13,lw=0)
            ax.plot(GRID*100,md,color=color,lw=2.15)
            ix=[0] if v is q else np.arange(1,17)
            ax.scatter(GRID[ix]*100,md[ix],s=53 if v is q else 13,color=color,zorder=4,clip_on=False)
            print(title,color,'start / end',np.round(md[[0,-1]],2))
        ax.set(xlim=(0,100),xticks=[0,25,50,75,100])
        ax.grid(axis='y',alpha=.18);ax.set_title(title,loc='left',size=12)
    fig.text(.5,.022,'握り込みの進み具合（%）',ha='center')
    fig.savefig(RUN/'preview.png',dpi=123)
if __name__=='__main__':preview(build())
