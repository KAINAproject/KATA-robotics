"""Visualize the training split and a reproducible draw from the augmentation distribution."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[2]
out=root/'runs/dp3-xy'
out.mkdir(exist_ok=True)
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b3c3ce','text.color':'#152f47','axes.labelcolor':'#354a60','axes.titleweight':'bold','axes.unicode_minus':False,'xtick.color':'#506778','ytick.color':'#506778'})
table=np.array(json.loads((root/'assets/reference/reference.json').read_bytes())['anchors']['table'])
rng=np.random.default_rng(4321)
obj='#c98200'; hand='#009489'; path='#e34f45'; ink='#153655'; blue='#336cc0'
names={'茶筅':'chasen-dp3-entry','茶巾':'chakin-dp3','棗':'caddy-dp3','やかん':'yakan-dp3'}
data={}
for title,folder in names.items():
    p=root/'runs'/folder/'dataset'
    rows=json.loads((p/'manifest.json').read_bytes())['episodes']
    coords=[];examples=[]
    for row in rows:
        if row['split']!='train':continue
        with np.load(p/f"{row['episode']}.npz") as f:
            xy=(f['origin']-table[:3,3])@table[:3,:2]*1000
            coords.append(xy)
            if row['samples']>=22:examples.append((row['episode'],dict(f),xy))
    data[title]=(np.array(coords),examples[0])
def setup(a):
    a.grid(color='#e7eef2',lw=.8);a.set_axisbelow(True)
    a.set_aspect('equal');a.tick_params(labelsize=9)
def example(a,d,i,show=False):
    pts=d['point_cloud'][i]*1000
    mask=d.get('object_region',d.get('whisk_region'))[i]
    assert pts.shape==(1024,3)
    a.scatter(*pts[mask,:2].T,s=6,color=obj,alpha=.68,lw=0)
    a.scatter(*pts[~mask,:2].T,s=6,color=hand,alpha=.63,lw=0)
    if show:
        xyz=d['action'][i:i+17,:2]*1000
        assert len(xyz)==17
        a.plot(*xyz.T,'o-',ms=3,color=path,lw=1.6)
        a.scatter(*xyz[0],s=40,facecolor='white',edgecolor=path,zorder=4)
        a.scatter(*xyz[-1],s=48,marker='D',color=path,zorder=4)
    a.scatter(0,0,marker='+',color=ink,s=78,zorder=5)
    setup(a)
def drawxy(a,xy):
    noisy=xy[:,None,:]+np.clip(rng.normal(size=(len(xy),80,2)),-2,2)*5
    a.scatter(*noisy.reshape(-1,2).T,s=4,alpha=.21,color=blue,edgecolors='none')
    a.scatter(*xy.T,color=ink,s=26,lw=.7,edgecolors='white',zorder=4)
    setup(a)
fig,axes=plt.subplots(4,3,figsize=(11.5,13.7))
fig.subplots_adjust(top=.854,bottom=.065,left=.102,right=.98,wspace=.24,hspace=.32)
fig.text(.048,.956,'物体座標系DP3 に加える机上の XY',fontsize=21,weight='bold')
fig.text(.048,.925,'左と中央は同じ実演を上から見た点群。右は学習用の実演ごとの物体位置と、座標を揺らした例です。',fontsize=11)
for x,t,c in [(.05,'●  物体',obj),(.15,'●  手',hand),(.235,'●  教示EE軌道（16ステップ）',path),(.57,'●  実測XY',ink),(.715,'●  学習時のXYの例',blue)]:
    fig.text(x,.892,t,color=c,fontsize=11)
for row,(title,(xy,(ep,d,pos))) in enumerate(data.items()):
    a,b,c=axes[row]
    i=min(len(d['action'])-17,max(1,len(d['action'])//3))
    example(a,d,0);example(b,d,i,True);drawxy(c,xy)
    pts=np.concatenate([d['point_cloud'][[0,i],:,:2].reshape(-1,2),d['action'][i:i+17,:2]])*1000
    mid=(pts.min(0)+pts.max(0))/2; span=max(np.ptp(pts,axis=0).max()*.59,65)
    for ax in (a,b):
        ax.set_xlim(mid[0]-span,mid[0]+span);ax.set_ylim(mid[1]-span,mid[1]+span)
    a.set_title(f'{title}   初期点群',fontsize=12,loc='left')
    b.set_title(f'現在点群   実演 {ep} · 観測 {i}',fontsize=12,loc='left')
    c.set_title(f'机上の配置   {len(xy)} 実演',fontsize=12,loc='left')
    c.scatter(*pos,s=110,marker='o',edgecolors=path,facecolors='none',lw=1.6,zorder=6)
    a.set_ylabel('物体 Y（mm）')
    c.set_ylabel('机 Y（mm）')
    if row==3:
        a.set_xlabel('物体 X（mm）');b.set_xlabel('物体 X（mm）');c.set_xlabel('机 X（mm）')
fig.text(.05,.012,'赤い輪は左の実演。青は各軸 σ 5 mm、最大 ±10 mm の例。学習時は20%の確率でXYの特徴を丸ごと除外します。',fontsize=10)
fig.savefig(out/'inputs.png',dpi=140)
# A single sample, viewed from the side to show the descent and the finger targets.
xy,(ep,d,pos)=data['茶筅']
i=len(d["action"])-17
fig,ax=plt.subplots(1,3,figsize=(13.4,4.9),gridspec_kw={'width_ratios':[1,1,1.26]})
fig.subplots_adjust(top=.77,bottom=.22,left=.064,right=.98,wspace=.37)
fig.text(.036,.902,f'茶筅  /  実演 {ep}　握る直前の学習入力と正解',fontsize=19,weight='bold')
fig.text(.036,.836,f'実測した机上の位置   X {pos[0]:+.1f} mm   Y {pos[1]:+.1f} mm　　　座標を揺らしても点群・軌道・指の角度は共通',fontsize=11)
a,b,c=ax
noise=np.clip(rng.normal(0,5,(300,2)),-10,10)
setup(a)
a.scatter(*(noise+pos).T,color=blue,s=10,alpha=.36,lw=0)
a.scatter(*pos,c=ink,marker='+',lw=2,s=143)
a.set_title('入力　机上XYの例',loc='left')
a.set(xlabel='机 X（mm）',ylabel='机 Y（mm）')
setup(b)
pts=d['point_cloud'][i]*1000;mask=d['whisk_region'][i]
for which,color in [(mask,obj),(~mask,hand)]:
    b.scatter(*pts[which][:,[0,2]].T,s=5,c=color,alpha=.65,lw=0)
act=d['action'][i:i+17]
trajectory=act[:,[0,2]]*1000
b.plot(*trajectory.T,'o-',c=path,lw=2,ms=3)
b.scatter(*trajectory[0],facecolor='white',edgecolor=path,zorder=4)
b.scatter(*trajectory[-1],c=path,marker='D',zorder=4)
b.set(xlabel='物体 X（mm）',ylabel='物体 Z（mm）',ylim=(-80,100),xlim=(-110,70))
b.set_title('点群と正解EE軌道　側面',loc='left')
clock=(d['timestamp_ns'][i:i+17]-d['timestamp_ns'][i])*1e-9
c.plot(clock[1:],act[1:,9:],lw=1.8)
c.set(xlabel='現在からの時間（秒）',ylabel='角度（rad）')
c.set_title('正解　右指12関節',loc='left');c.grid(color='#e7eef2')
fig.text(.04,.045,'青点はノイズの例。20%の確率でXY特徴を使わずに学習します。中央の白丸は現在のEE、赤いひし形は16ステップ先のEEです。',fontsize=10)
fig.savefig(out/'sample.png',dpi=140)
