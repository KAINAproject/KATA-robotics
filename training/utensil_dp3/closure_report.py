"""Portable viewer with Foxglove FK, and a held-out open-loop comparison."""
import json,subprocess
from pathlib import Path
import numpy as np
from closure_data import ROOT,RUN,FULL,GRID,style,plt
from closure_geometry import Arm
from closure_eval import Rotation

REL=RUN/'relative'
SRC=Path(__file__).resolve().parent
SITE=RUN/'site'
SITE.mkdir(exist_ok=True)
def read(p):
    return json.loads(p.read_bytes())
def report():
    style()
    a,b=read(RUN/'evaluation.json'),read(REL/'evaluation.json')
    fig,axes=plt.subplots(1,2,figsize=(11,4.65))
    fig.subplots_adjust(top=.70,bottom=.16,left=.075,right=.975,wspace=.24)
    fig.text(.025,.89,'茶筅の握り込み　｜　未学習5実演の比較',fontsize=18,weight='bold')
    fig.text(.025,.807,'実測の握り開始位置から、右掌の位置が教示からどれだけずれるかを比較。小さいほど教示に近い。',fontsize=11)
    groups=[('腕固定',a,'fixed','#84919d'),('教示の中央値',a,'median','#816398'),
            ('DP3・指の絶対角',a,'dp3','#316995'),('DP3・指の変化量',b,'dp3','#087e74')]
    def score(rep,key,field):
        records=rep['test']['seeds_metrics'] if key=='dp3' else [rep['test']['metrics'][key]]
        return np.mean([r[field] for r in records],axis=0)
    ax=axes[0]
    x=np.arange(5);w=.185
    for i,(name,rep,key,c) in enumerate(groups):
        err=score(rep,key,'per_episode')[:,0]
        ax.bar(x+w*(i-1.5),err,w*.94,color=c,label=name)
    ax.set_xticks(x,[f'実演 {i}' for i in a['test']['ids']])
    ax.set_title('握り込み中の平均位置誤差（mm）',loc='left',fontsize=12)
    ax.set_ylim(0,10.6);ax.legend(frameon=False,ncol=2,fontsize=8.5,loc='upper left')
    ax=axes[1]
    for i,(name,rep,key,c) in enumerate(groups):
        v=score(rep,key,'end')[0]
        ax.barh(3-i,v,.58,color=c)
        ax.text(v+.16,3-i,f'{v:.2f}',va='center',fontsize=10)
        ax.text(.2,3-i,name,va='center',color='white',weight='bold',fontsize=10)
    ax.set_xlim(0,10);ax.set_yticks([]);ax.set_title('閉じ終わりの平均位置誤差（mm）',loc='left',fontsize=12)
    for ax in axes:
        ax.set_axisbelow(True);ax.grid(axis='x' if ax==axes[1] else 'y',alpha=.2)
    fig.text(.03,.028,'各実演を16区間に揃えたオープンループ評価。DP3は乱数シード43〜47の5回の平均。接近中のずれは含まない。',fontsize=9,color='#526675')
    fig.savefig(RUN/'results.png',dpi=135)

def real(id,d):
    path,=(ROOT/'runs').glob(id+'*')
    io=[s for s in map(json.loads,(path/'robot-io.jsonl').read_text().splitlines()) if s.get('measured_ns')]
    start=d['stamps'][-1]
    rows=[r for r in io if int(r['monotonic_ns'])>start and r['phase']=='taught_reference']
    t=np.array([int(r['measured_ns']) for r in rows])
    q=np.array([r['measured'] for r in rows])
    ix=np.argsort(t);t,q=t[ix],q[ix]
    t,ix=np.unique(t,return_index=True);q=q[ix]
    times=int(rows[0]['monotonic_ns'])+np.rint(GRID*2.6e9).astype('i8')
    assert t[-1]>=times[-1]
    obs=np.stack([np.interp((times-start)*1e-9,(t-start)*1e-9,col) for col in q.T],1)
    obs[0]=d['q'][0];times[0]=start
    return obs,times

def build():
    arm=Arm()
    asset=ROOT/'runs/vgm-vs-20261216/site/robot.json'
    robot=read(asset)
    meta=read(RUN/'dataset/manifest.json')
    assert robot['jointNames']==meta['joint_order']
    demo=np.load(ROOT/'library/references/tyasencatch-b13e7c94/trajectory.npz')['commands'][330:461,7:19]
    fingers=np.stack([np.interp(GRID*130,np.arange(131),col) for col in demo.T],1)
    episodes=[]
    def add(d,name,note,gt,times,options):
        base=arm.fk(gt)[-1]
        def motion(q,label='',desc=''):
            pose=arm.fk(q)[-1]
            vec=(pose[:,:3,3]-base[:,:3,3])@d['axes']*1000
            err=np.c_[np.linalg.norm(vec,axis=1),np.degrees(Rotation.from_matrix(pose[:,:3,:3]@base[:,:3,:3].transpose(0,2,1)).magnitude()),
                np.degrees(abs(q[:,7:19]-gt[:,7:19])).mean(1)]
            return dict(name=label,label=desc,q=q.round(8).tolist(),pos=pose[:,:3,3].round(7).tolist(),vector=vec.tolist(),err=err.tolist())
        fixed=gt.copy();fixed[:,:7]=gt[0,:7];fixed[:,7:19]=fingers
        cloud=d['cloud']@d['axes'].T+d['origin']
        episodes.append(dict(name=name,note=note,measured=motion(gt),fixed=motion(fixed),floor=float(d['floor']),
            center=d['origin'].tolist(),axes=d['axes'].tolist(),cloud=cloud.round(5).tolist(),stamps=[str(t) for t in times],
            duration=(times[-1]-times[0])*1e-9,paths={key:motion(q,label,desc) for key,q,label,desc in options}))
    for id,letter in [('68c320','A'),('dd04d7','B')]:
        d=dict(np.load(RUN/f'{id}-input.npz'))
        gt,times=real(id,d)
        add(d,'転倒 '+letter+'　実機録画','転倒時の実測と、直前の同じD435点群から新たに予測した動きの差。実機の旧動作約2.6秒と予測約0.50秒を進行率で比較。表示の差は正解に対する誤差ではありません。',
            gt,times,[(key,np.load(path/f'{id}-ik.npy'),name,'DP3　epoch '+str(epoch)+'　seed 43') for key,path,name,epoch in
                    [('relative',REL,'DP3・指の変化量',80),('absolute',RUN,'DP3・指の絶対角',50)]])
    for split,label in [('test','テスト'),('validation','検証')]:
        a=np.load(RUN/f'{split}-paths.npz');b=np.load(REL/f'{split}-paths.npz')
        assert np.array_equal(a['ids'],b['ids'])
        for k,ep in enumerate(a['ids']):
            d=dict(np.load(RUN/f'dataset/{ep}.npz'))
            options=[('relative',b['dp3_q'][k],'DP3・指の変化量','DP3　epoch 80　seed 43'),
                     ('absolute',a['dp3_q'][k],'DP3・指の絶対角','DP3　epoch 50　seed 43'),
                     ('reg',b['regression_q'][k],'回帰・指の変化量','回帰　epoch 30'),
                     ('median',a['median_q'][k],'学習実演の中央値','学習20実演の中央値')]
            add(d,f'{label}　実演 {ep}','chasenCatchReal の握り開始を基準に、一度だけ予測。実測関節からの右掌・指の差を表示。接近誤差、モーター追従、物体との接触は含みません。',
                d['q'],d['timestamp_ns'],options)
    node=ROOT.parent/'kaina-policy-platform/foxglove/inference-control-panel/node_modules'
    bundle=RUN/'bundle.js'
    subprocess.run([node/'@esbuild/linux-arm64/bin/esbuild',SRC/'closure_view.js','--bundle','--minify','--alias:three='+str(node/'three'),'--outfile='+str(bundle)],check=True)
    payload=dict(robot=robot,episodes=episodes,mount=np.load(FULL/'geometry.npz')['mount'].tolist())
    html=(SRC/'closure_view.html').read_text().replace('/*PAYLOAD*/',json.dumps(payload,separators=(',',':'))).replace('/*BUNDLE*/',bundle.read_text())
    (SITE/'index.html').write_text(html)
if __name__=='__main__':
    report()
    build()
