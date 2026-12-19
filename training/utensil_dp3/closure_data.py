"""Build the measured, synchronized closure following the current VS endpoint."""
from pathlib import Path
import json, hashlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'runs/chasen-closure'
PRE = ROOT/'runs/chasen-pregrasp/dataset'
FULL = ROOT/'runs/chasen-dp3-entry'
GRID = np.arange(17)/16
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def style():
    font = font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#c2cdd7','text.color':'#16334b','axes.labelcolor':'#16334b',
        'axes.titleweight':'bold','axes.unicode_minus':False,'xtick.color':'#465c6b','ytick.color':'#465c6b'})

def build():
    out = RUN/'dataset'
    out.mkdir(exist_ok=True)
    meta = json.loads((PRE/'manifest.json').read_bytes())
    full = json.loads((FULL/'dataset/manifest.json').read_bytes())
    assert [(r['episode'],r['split'],r['sha256']) for r in meta['episodes']] == [
        (r['episode'],r['split'],r['sha256']) for r in full['episodes']]
    assert len({r['episode'] for r in meta['episodes']}) == 30
    assert meta['action'][9:] == meta['joint_order'][7:19]
    records = []
    for r in meta['episodes']:
        ep = r['episode']
        with np.load(PRE/f'{ep}.npz') as f: d = dict(f)
        with np.load(RUN/f'joints/{ep}.npz') as f: a = dict(f)
        with np.load(FULL/f'cache/{ep}.npz') as f:
            offset = float(f['offset'])
        t0 = r['end_ns']
        assert d['timestamp_ns'][-1] == t0 and d['timestamp_ns'][0] == r['reference_ns']
        points = d['point_cloud'][[0,-1]]
        assert points.shape == (2,1024,3) and np.linalg.norm(points,axis=-1).max() <= .100001
        assert d['counts'][-1,1] >= meta['min_hand_points'] and d['counts'][0,1] == 0
        q,t = a['q'], (a['t']-t0)*1e-9
        mask = (q[:,14]>=1.35) & (q[:,16]>=np.deg2rad(75)) & (t>0)
        # End at the first closed plateau. Never extend beyond the source grip label.
        j = np.flatnonzero(np.convolve(mask*1,np.ones(4),'valid')==4)[0]
        end = min(int(a['t'][j])+80000000, r['original_grip_ns'])
        dt = (end-t0)*1e-9
        target = dt*GRID
        assert 0 < dt < 1 and t[-1] >= dt and t[0] <= 0
        span = np.diff(t)[(t[:-1]<dt)&(t[1:]>0)].max()
        assert span <= .05, (ep,span)
        interp = lambda y: np.stack([np.interp(target,t,col) for col in y.T],1)
        joints = interp(q)
        np.testing.assert_allclose(joints[0],d['q'][-1],atol=1e-6)
        axes = d['axes']
        pos = (interp(a['pose'][:,:3,3])-d['origin'])@axes
        rot = Slerp(t,Rotation.from_matrix(axes.T@a['pose'][:,:3,:3]))(target).as_matrix()
        np.testing.assert_allclose(pos[0],d['action'][-1,:3],atol=.00005)
        np.testing.assert_allclose(rot[0,:,:2].T.ravel(),d['action'][-1,3:9],atol=.0001)
        base = d['action'][-1].copy()
        pos[0] = base[:3]
        rot[0] = np.column_stack((base[3:6],base[6:9],np.cross(base[3:6],base[6:9])))
        rel = rot@rot[0].T
        actions = np.c_[pos-pos[0],rel[:,:,0],rel[:,:,1],joints[:,7:19]].astype('f')
        assert actions.shape == (17,21) and np.isfinite(actions).all() and np.isfinite(points).all()
        assert joints[-1,14] >= 1.35 and joints[-1,16] >= np.deg2rad(75)
        floor = -float(d['origin']@axes[:,2]+offset)
        height = pos[:,2]-floor
        angle = np.rad2deg(Rotation.from_matrix(rel).magnitude())
        stamps = t0+np.rint(target*1e9).astype('i8')
        file = out/f'{ep}.npz'
        np.savez(file,cloud=points,action=actions[1:],base=base,origin=d['origin'],axes=axes,
                 floor=floor,q=joints,timestamp_ns=stamps,reference_ns=r['reference_ns'],obs_q=d['q'][[0,-1]])
        records.append(dict(episode=ep,split=r['split'],success=r['success'],source=r['source'],
            mcap_sha256=r['sha256'],sha256=digest(file),reference_ns=r['reference_ns'],start_ns=t0,
            end_ns=end,original_end_ns=r['original_grip_ns'],duration_s=dt,max_gap_ms=span*1e3,
            min_height_mm=float(height.min()*1000),start_height_mm=float(height[0]*1000),
            delta_mm=((pos[-1]-pos[0])*1e3).tolist(),rotation_deg=float(angle[-1])))
    durations = [r['duration_s'] for r in records if r['split']=='train']
    assert len(durations)==20 and sum(r['split']=='test' for r in records)==5
    keys = ['session','source','clock','camera','joint_order','frame','crop_radius_m','table_clearance_m','min_hand_points','hashes']
    report = {k:meta[k] for k in keys}
    report.update(version='chasen-relative-closure-v1',episodes=records,task='right chasen closure, from last open D435 frame',
        observation='first clear and last open D435 xyz, object coordinates, 2 x 1024; object table XY in m',
        action=['dx_m','dy_m','dz_m','dR00','dR10','dR20','dR01','dR11','dR21']+meta['action'][9:],
        rotation='R(t) @ R(start).T in object frame, first two columns', fingers='absolute radians',
        labels='measured joint states interpolated in MCAP log time, FK XYZ + SLERP, no command or success labels',
        end='first four consecutive index PIP >= 1.35 rad and thumb MPA >= 75 deg, first time + 80 ms capped at source grip',
        horizon=16,phase=GRID[1:].tolist(),duration_s=float(np.median(durations)),
        pregrasp_sha256=digest(PRE/'manifest.json'),entry_sha256=digest(FULL/'dataset/manifest.json'),
        preprocessing={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('closure_extract.py')]})
    (out/'manifest.json').write_text(json.dumps(report,indent=2))
    return records

def preview(records):
    style()
    fig,axs=plt.subplots(2,2,figsize=(11,6.1))
    fig.subplots_adjust(left=.082,right=.973,bottom=.108,top=.78,wspace=.23,hspace=.45)
    train=[r for r in records if r['split']=='train']
    arr=np.stack([np.load(RUN/f"dataset/{r['episode']}.npz")['action'] for r in train])
    arr=np.concatenate([np.stack([np.load(RUN/f"dataset/{r['episode']}.npz")['base'] for r in train])[:,None,:],arr],axis=1)
    arr[:,0,:9]=[0,0,0,1,0,0,0,1,0]
    rot=np.stack([arr[:,:,3:6],arr[:,:,6:9],np.cross(arr[:,:,3:6],arr[:,:,6:9])],axis=-1)
    ang=np.rad2deg(Rotation.from_matrix(rot.reshape(-1,3,3)).magnitude()).reshape(len(arr),17)
    color=['#0a807e','#c06139','#5167ad']
    def lines(ax,title,items):
        ax.set_title(title,loc='left',fontsize=12)
        ax.grid(axis='y',alpha=.22)
        for i,(v,name) in enumerate(items):
            lo,med,hi=np.percentile(v,[25,50,75],axis=0)
            ax.fill_between(GRID*100,lo,hi,color=color[i],alpha=.14,lw=0)
            ax.plot(GRID*100,med,label=name,color=color[i],lw=2.4)
        ax.legend(frameon=False,ncol=len(items),fontsize=9,loc='upper left')
        ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100])
    lines(axs[0,0],'右掌の移動量（mm）',[(arr[:,:,i]*1000,n) for i,n in enumerate(['X 奥','Y 左','Z 上'])])
    lines(axs[0,1],'握り開始からの右掌の回転角（°）',[(ang,'姿勢変化')])
    lines(axs[1,0],'親指と人差し指（°）',[(np.rad2deg(arr[:,:,i]),n) for i,n in [(18,'親指 MPA'),(16,'人差し指 PIP'),(15,'人差し指 MP')]])
    axs[1,0].set_ylim(-20,114)
    heights=arr[:,:,2]*1000+np.array([r['start_height_mm'] for r in train])[:,None]
    lines(axs[1,1],'机からの右掌EE高さ（mm）',[(heights,'教示')])
    axs[1,1].axhline(61,color='#c06139',ls='--',lw=1.4)
    axs[1,1].set_ylim(min(heights.min()-1,48),max(66,np.percentile(heights,80)+3))
    axs[1,1].text(99,61.5,'現行下限 61 mm',ha='right',color='#c06139',fontsize=10)
    fig.text(.035,.931,'茶筅を握り込む間の手の動き',fontsize=19,weight='bold')
    fig.text(.035,.871,'chasenCatchReal　学習用20実演の中央値と中央50%　｜　握り開始を0%、閉じ終わりを100%に揃えて比較',fontsize=11)
    fig.text(.51,.025,'握り込みの進み具合（%）',ha='center')
    fig.savefig(RUN/'preview.png',dpi=130)
    for split in ['train','validation','test','all']:
        group = [r for r in records if split=='all' or r['split']==split]
        print(split,len(group),'time, dx, dy, dz, angle, min height',np.round(np.median([[r['duration_s'],*r['delta_mm'],r['rotation_deg'],r['min_height_mm']] for r in group],0),3),
            'below 61',sum(r['min_height_mm']<61 for r in group),'start below',sum(r['start_height_mm']<61 for r in group))
if __name__ == '__main__':
    preview(build())
