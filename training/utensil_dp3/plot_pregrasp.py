from pathlib import Path
import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(__file__).resolve().parents[2]/'runs/chasen-pregrasp'
d=pd.read_csv(root/'comparison.csv')
d['abs_x']=d.x.abs()
summary=d.groupby(['split','stage','kind'])[['x','abs_x','mm','y','z']].mean()
summary.to_csv(root/'summary.csv')
print(summary.loc['test'].round(2))
print(summary.loc['validation','four'].round(2))
labels={'baseline':'現行DP3','weighted':'開始点重視DP3','vs':'開始点VS','mean':'学習実演の平均点','reference':'実機の参照点'}
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':11,'text.color':'#15344a'})
fig,ax=plt.subplots(1,2,figsize=(11.4,4.7))
fig.subplots_adjust(top=.74,bottom=.20,left=.15,right=.95,wspace=.19)
fig.text(.04,.9,'茶筅  ｜  4ステップ前から、握り開始直前のEE位置を予測',size=17,weight='bold')
fig.text(.04,.81,'未学習の5実演   /   小さい丸は各実演、大きいひし形は平均。単位はmm。',fontsize=11)
for j,(metric,title) in enumerate([('x','X方向のずれ   手前（−） ↔ 奥（＋）'),('mm','3次元の距離誤差   小さいほど良い')]):
 a=ax[j]
 for i,(kind,color) in enumerate(zip(labels,['#788ba3','#d47d22','#008776','#5076c1','#9a92a3'])):
  vals=d.query('split=="test" and stage=="four" and kind==@kind')[metric].values
  a.scatter(vals,i+np.linspace(-.14,.14,5),color=color,alpha=.55,s=34)
  a.scatter(vals.mean(),i,marker='D',color=color,s=95,edgecolor='white')
  a.text(1.02,i,f'{vals.mean():+.1f}' if j==0 else f'{vals.mean():.1f}',va='center',transform=a.get_yaxis_transform(),weight='bold')
 a.set_title(title,fontsize=12)
 a.set_yticks(range(5),labels=list(labels.values()) if j==0 else ['']*5)
 a.set_ylim(4.6,-.55)
 a.grid(axis='x',alpha=.2);a.axvline(0,color='#24435c',lw=.8);a.set_axisbelow(True)
fig.text(.04,.046,'物体座標系。DP3は実機と同じ4ステップ先を使用。VSは同じ観測から開始点XYZを直接予測。実機の参照点は実演33の開始点。',fontsize=10)
fig.savefig(root/'results.png',dpi=130)
