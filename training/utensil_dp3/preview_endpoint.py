from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(__file__).resolve().parents[2]
d=np.load(root/'runs/chasen-dp3-entry/dataset/0.npz')
a=d['action'][1:,:3]*1000
t=(d['timestamp_ns'][1:]-d['timestamp_ns'][-1])*1e-9
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':11})
fig,ax=plt.subplots(1,2,figsize=(11,3.8))
fig.subplots_adjust(left=.08,right=.98,top=.78,bottom=.2,wspace=.23)
for i,b in enumerate(ax):
 b.plot(t,a[:,0],color='#1b7282',lw=2)
 b.set(xlabel='握り込み完了までの時間（秒）',ylabel='物体基準のEE X（mm）')
 b.grid(alpha=.16)
 b.scatter(t[-1],a[-1,0],c='#d94f36',s=70,zorder=4)
 b.set_title(['終点重視DP3　16ステップの軌道を予測','終点VS　どの時点からも最終XYZを予測'][i],fontsize=13)
 if not i:
  b.plot(t[-16:],a[-16:,0],'o',ms=4,color='#f59e30')
  b.annotate('終点のXYZ誤差を重視',xy=(0,a[-1,0]),xytext=(-3,-77),arrowprops=dict(arrowstyle='->',color='#d94f36'))
 else:
  for j in [0,16,32,47]:
   b.annotate('',xy=(0,a[-1,0]),xytext=(t[j],a[j,0]),arrowprops=dict(arrowstyle='->',color='#d94f36',connectionstyle='arc3,rad=-.2'))
fig.suptitle('茶筅の学習データ  ｜  実演0・赤点が握り込み終点',fontsize=15)
fig.savefig(root/'runs/chasen-endpoint/labels.png',dpi=112)
