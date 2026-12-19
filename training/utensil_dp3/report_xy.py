"""Compare identical episodes, preserving both frame and demonstration weighting."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(__file__).resolve().parents[2]/'runs/dp3-xy'
names={'chasen':'茶筅','chakin':'茶巾','caddy':'棗','kettle':'やかん'}
variants={'original':'物体座標のみ','plain':'XY追加','jitter':'XY追加 ＋ ランダム化'}
colors=['#7388a2','#c98027','#008679']
metrics=pd.concat(pd.read_csv(f) for f in root.glob('*/*/metrics.csv'))
sensitivity=pd.concat(pd.read_csv(f) for f in root.glob('*/*/sensitivity.csv'))
rows=[]
for (name,variant,split),g in metrics.groupby(['name','variant','split']):
    test=g[g.split=='test']
    assert len(g)==5 and g.episode.is_unique
    base=metrics[(metrics.name==name)&(metrics.variant=='original')&(metrics.split==split)]
    pairs=g.merge(base,on='episode',suffixes=('','_base'),validate='one_to_one')
    assert len(pairs)==5 and (pairs.n==pairs.n_base).all()
    row=dict(name=name,variant=variant,split=split,epoch=int(g.epoch.iloc[0]),
             fourth_mm=np.average(g.fourth_mm,weights=g.n),demo_mm=g.fourth_mm.mean(),
             wins=(pairs.fourth_mm<pairs.fourth_mm_base).sum(),last4_mm=g.last4_mm.mean(),
             final_mm=g.final_mm.mean(),deg=g.deg.mean(),finger_rad=g.finger.mean())
    if len(test) and variant!='original':
        s=sensitivity[(sensitivity.name==name)&(sensitivity.variant==variant)]
        if len(s):
            assert set(s.episode)==set(g.episode)
            row.update(displacement_mm=np.average(s.displacement_mm,weights=s.n),
                       noisy_mm=np.average(s.noisy_mm,weights=s.n))
    rows.append(row)
df=pd.DataFrame(rows)
df.to_csv(root/'summary.csv',index=False)
metrics.to_csv(root/'episodes.csv',index=False)
print(df.query("split=='test'").round(2).to_string(index=False))
if len(df)!=24 or len(sensitivity)!=40:raise SystemExit('comparison pending')
font=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b3c3ce','text.color':'#152f47','axes.labelcolor':'#354a60','axes.titleweight':'bold','axes.unicode_minus':False,'xtick.color':'#506778','ytick.color':'#506778'})
fig,axs=plt.subplots(1,3,figsize=(14,5.2))
fig.subplots_adjust(top=.72,bottom=.19,wspace=.23,left=.055,right=.985)
fig.text(.034,.90,'机上XYを追加したDP3のオープンループ比較',size=19,weight='bold')
for i,(m,color) in enumerate(zip(variants.values(),colors)):
    fig.text(.04+i*.18,.821,'■  '+m,color=color,weight='bold')
fig.text(.62,.821,'テスト各5実演   /   すべて mm、短いほど良い',color='#506778')
for a,(metric,title) in zip(axs,[('fourth_mm','4ステップ先のEE位置誤差'),('final_mm','最後の観測から終点までの予測誤差'),('displacement_mm','XYを5 mmずらしたときの予測変化')]):
    a.set_title(title,fontsize=12,loc='left',pad=12)
    sub=df[df.split=='test'].pivot(index='name',columns='variant',values=metric).loc[list(names)]
    order=list(variants)[1:] if metric=='displacement_mm' else list(variants)
    step=.78/len(order)
    for i,v in enumerate(order):
        height=sub[v].to_numpy()
        bars=a.barh(np.arange(4)+(i-(len(order)-1)/2)*step,height,step*.87,color=colors[list(variants).index(v)])
        a.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    a.set_yticks(np.arange(4),labels=list(names.values()))
    a.set_axisbelow(True);a.grid(axis='x',color='#e7eef2')
    a.set_xlim(0,sub.max().max()*1.25);a.invert_yaxis()
fig.text(.035,.07,'左は有効な観測ごと、中央は実演ごとの平均。右は点群と拡散の初期ノイズを固定し、補助入力のXYだけを前後左右に5 mmずらした場合の変化。',fontsize=10)
fig.savefig(root/'results.png',dpi=145)
