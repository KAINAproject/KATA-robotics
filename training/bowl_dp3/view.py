"""Run from runs/bowl-dp3 after evaluate.py. Reuse the KATA v4 measured-FK overlay."""
from pathlib import Path
import json,base64,subprocess
import numpy as np
root=Path(__file__).resolve().parents[2]
src=root/'training/chasen_dp3'
out=Path('open_loop')
node=root.parent/'kaina-policy-platform/foxglove/inference-control-panel/node_modules'
robot=(root/'runs/vgm-vs-20261216/site/robot.json').read_text()
meta=json.loads(Path('dataset/manifest.json').read_text())
assert json.loads(robot)['jointNames']==meta['joint_order']
table=np.array(json.loads((root/'assets/reference/reference.json').read_text())['anchors']['table'])
report=json.loads((out/'summary.json').read_text())
epoch=report['epoch']
hand=meta.get('hand')
common=root/'runs/bowl-dp3/open_loop'
if hand:
    shared=json.loads((common/'summary.json').read_text())
    assert shared['contract']['manifest']==meta['parent_sha256']
    assert all(r['side']==int(hand=='left') for r in meta['episodes'])
labels={'flat-tea-bowl':'右・平茶碗','tall-tea-bowl':'右・普通茶碗','right-cup':'右・CupMove／通し','left-cup':'左・受け取り','left-bowl-approach':'左・単独接近'}
episodes=[]
for r in sorted(meta['episodes'],key=lambda x:x['split']):
    if r['split']=='train':continue
    ep=r['episode']
    d=np.load(f'dataset/{ep}.npz')
    a=np.load(out/f'{ep}.npz')
    R,c=d['axes'],d['origin']
    def xyz(p):return (p@R.T+c).round(6).tolist()
    cloud=np.rint(d['point_cloud'][1:-1]*1000).astype('<i2')
    label=labels[r['group']]+f"　{r['session'] if 'cup' in r['group'] else ''} #{r['recording']} "
    episodes.append(dict(hand=r['side'],ep=ep,label=label,split=r['split'],q=d['q'][1:-1].tolist(),
        t=((d['timestamp_ns'][1:]-d['timestamp_ns'][1])*1e-9).tolist(),gt=xyz(d['action'][1:,:3]),
        c=c.tolist(),R=R.tolist(),floor=float((table[:3,3]-c)@R[:,2]),pts=base64.b64encode(cloud.tobytes()).decode(),
        pred={epoch:dict(path=xyz(a['pred'][:,:,:3]),err=a['mm'].round(2).tolist(),deg=a['deg'].round(2).tolist())}))
    if hand:
        with np.load(common/f'{ep}.npz') as old:
            for key in ('gt','valid'):
                np.testing.assert_array_equal(old[key],a[key])
            episodes[-1]['pred']['shared']=dict(path=xyz(old['pred'][:,:,:3]),err=old['mm'].round(2).tolist(),deg=old['deg'].round(2).tolist())
js=(src/'overlay.js').read_text().replace("+'　EP '+e.ep","+'　'+e.label+'  EP '+e.ep").replace("+'°'","+'°　指標時点（終点4点前） '+p.err.at(-4)[3].toFixed(1)+' mm'")
js=js.replace('指標時点（終点4点前）','4点前からの終点誤差')
subprocess.run([node/'.bin/esbuild','--bundle','--minify','--alias:three='+str(node/'three'),'--outfile='+str((out/'bundle.js').resolve())],cwd=src,input=js.encode(),check=True)
html=(src/'overlay.html').read_text().replace('所作11　茶筅の把持','茶碗の把持・接近').replace('茶筅','茶碗').replace('SADOCOMPLETE V2.7','D435　 /　共通 DP3').replace('右EE','手先').replace('22px','16px')
html=html.replace('<option>5</option><option selected>16</option><option>30</option>',f'<option>{epoch}</option>')
if hand:
    title={'right':'右手','left':'左手'}[hand]
    html=html.replace('共通 DP3',title+'専用 DP3').replace('茶碗の把持・接近',title+'の茶碗把持・接近')
    options=f'<option value="{epoch}">{title}専用・epoch {epoch}</option><option value="shared">左右共通・epoch {shared["epoch"]}</option>'
    html=html.replace(f'<option>{epoch}</option></select> epoch',options+'</select>')
rows=''
for k,label in [('all','全体'),('side/right','右手'),('side/left','左手')]+[('group/'+k,v) for k,v in labels.items()]:
    if hand and (k=='all' or k not in report['splits']['test']):continue
    compare=f"<td>{shared['splits']['test'][k]['four_to_end_mm']:.1f}</td>" if hand else ''
    a=report['splits']['test'][k]
    rows+=f"""<tr><td>{label}</td><td>{a['episodes']}</td><td>{a['mean_mm']:.1f}</td><td>{a['four_to_end_mm']:.1f}</td>{compare}<td>{a['constant_end_mm']:.1f}</td><td>{a['four_within10']}</td><td>{a['four_rotation_deg']:.1f}°</td><td>{a['four_finger_deg']:.1f}°</td></tr>"""
html=html.replace('</style>','table{width:100%;text-align:right;border-collapse:collapse}td,th{padding:9px;border-bottom:1px solid #2f465c}td:first-child,th:first-child{text-align:left}th{color:#65e2cb}</style>')
html=html.replace('<script>const scenes',f"""<h2>テスト結果　位置誤差（mm）</h2>
<p>全予測は各観測から有効な最大16点を集計。終点は教示終了の4点前から予測した値。固定値は学習データの茶碗中心からの平均変位を左右別に適用。姿勢と指の平均絶対誤差も終点で集計。</p>
<table><tr><th>収録区分</th><th>件数</th><th>全予測</th><th>終点</th><th>固定値</th><th>10 mm以内の件数</th><th>姿勢</th><th>指</th></tr>{rows}</table>
<p>左手の単独接近は器種の記録なし。実機での把持成功率は未測定。乱数シード43。<a style="color:#65e2cb" href="position_predictions.csv">全予測 CSV</a>　<a style="color:#65e2cb" href="summary.json">集計 JSON</a></p>
<script>const scenes""")
if hand:
    html=html.replace('<th>終点</th>','<th>専用の終点</th><th>共通の終点</th>').replace('全予測は','表は共通の終点列を除き専用モデルの結果。全予測は')
    if hand=='right':html=html.replace('左手の単独接近は器種の記録なし。','')
(out/'viewer.html').write_text(html.replace('/*SCENES*/',json.dumps(episodes)).replace('/*ROBOT*/',robot).replace('/*APP*/',(out/'bundle.js').read_text()))
