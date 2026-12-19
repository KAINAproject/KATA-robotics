from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import pearsonr
out=Path(__file__).resolve().parents[2]/'runs/table-xy'
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c1cad2','text.color':'#172f46','axes.labelcolor':'#354a60','axes.titleweight':'bold','axes.unicode_minus':False})
d=pd.read_csv(out/'demo.csv')
live=pd.read_csv(out/'live.csv').query("name=='chasen' and current").merge(pd.read_csv(out/'tracking.csv'),validate='1:1')
assert (live.actual_gap-live['last']).abs().max()<.5
fig,ax=plt.subplots(2,4,figsize=(14,8))
fig.subplots_adjust(top=.85,left=.067,right=.975,hspace=.86,wspace=.32,bottom=.14)
def draw(a,x,y,title):
    r,p=pearsonr(x,y)
    a.set_title(f'{title}    r = {r:+.2f}',loc='left',fontsize=12)
    a.set_axisbelow(True);a.grid(axis='y',color='#e3e9ef')
    xx=np.array([x.min(),x.max()])
    a.plot(xx,np.polyval(np.polyfit(x,y,1),xx),color='#657d93',lw=1.4,zorder=1)
    a.set_xlabel('机上の物体 X（mm）')
for a,(name,label) in zip(ax[0],dict(chakin='茶巾',caddy='棗',chasen='茶筅',kettle='やかん').items()):
    p=d[d.name==name].dropna(subset=['bx'])
    draw(a,p.x,p.bx,label)
    a.axhline(0,color='#91a4b5',ls=':',lw=1)
    for s,c in [('validation','#0e807c'),('test','#d06924')]:
        g=p[p.split==s];a.scatter(g.x,g.bx,color=c,s=44,edgecolor='white',lw=.6)
    a.set_ylim(-32,32)
ax[0,0].set_ylabel('予測 X − 教示 X（mm）')
for a,(k,label) in zip(ax[1],dict(first='切替時の目標距離',last='握り移行時の目標距離',tracking='指令と実測の距離',seconds='補正時間（秒）').items()):
    draw(a,live.x,live[k],label)
    train=d.query("name=='chasen' and split=='train'")
    a.axvspan(train.x.min(),train.x.max(),color='#e4f3ef',zorder=0)
    a.scatter(live.x,live[k],s=43,c='#2855a1',edgecolor='white',lw=.6)
    a.set_xlim(-31,33)
ax[1,0].set_ylabel('距離（mm）')
fig.text(.05,.945,'机上の位置とDP3の予測の偏り',weight='bold',fontsize=19)
fig.text(.05,.9,'4ステップ先のX方向の平均誤差　｜　1点＝1実演、各10実演',fontsize=12)
fig.text(.74,.9,'●  検証 5実演',color='#0e807c');fig.text(.86,.9,'●  テスト 5実演',color='#d06924')
fig.text(.05,.489,'茶筅の実機ログ',weight='bold',fontsize=17)
fig.text(.215,.49,'現行DP3設定と一致する11試行　｜　緑の帯は学習20実演のX範囲。全試行が静止判定で握りに移行。',fontsize=11)
fig.text(.05,.035,'基準は通しタスクの固定机座標系。下段の目標は参照把持点。指令と実測は握り移行時に最も近い関節ログから順運動学で算出。',fontsize=10)
fig.savefig(out/'position.png',dpi=155)
