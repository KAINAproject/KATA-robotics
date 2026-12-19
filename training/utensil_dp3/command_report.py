"""Generate a single offline WebGL page from the existing Foxglove FK viewer."""
import json,subprocess
from pathlib import Path
import numpy as np
from command_eval import RUN, ANCHOR, read
from command_data import ROOT, Arm
from closure_eval import Rotation

SRC=Path(__file__).resolve().parent

def motion(arm,axes,q,gt,base,label='',desc=''):
    pose=arm.fk(q)[-1]
    vec=(pose[:,:3,3]-base[:,:3,3])@axes*1000
    err=np.c_[np.linalg.norm(vec,axis=1),
        np.degrees(Rotation.from_matrix(pose[:,:3,:3]@base[:,:3,:3].transpose(0,2,1)).magnitude()),
        np.degrees(abs(q[:,7:19]-gt[:,7:19])).mean(1)]
    return dict(name=label,label=desc,q=q.astype(float).round(8).tolist(),pos=pose[:,:3,3].round(7).tolist(),
                vector=vec.tolist(),err=err.tolist())

def substitute(text,pairs):
    for src,dest in pairs:
        if text.count(src)!=1:raise ValueError('Unexpected closure viewer template for '+src)
        text=text.replace(src,dest)
    return text

def build():
    site=RUN/'site'
    site.mkdir(exist_ok=True)
    arm=Arm()
    robot=read(ROOT/'runs/vgm-vs-20261216/site/robot.json')
    meta=read(RUN/'dataset/manifest.json')
    assert robot['jointNames']==meta['joint_order']
    epoch=read(ANCHOR/'config.json')['epoch']
    measured=read(RUN/'config.json')['epoch']
    methods=[
        ('anchored','再学習DP3・生の予測',f'直前指令基準　epoch {epoch}　seed 43'),
        ('bounded','再学習DP3・指を学習範囲内に制限',f'直前指令基準　epoch {epoch}　seed 43　指12関節を学習範囲内に制限'),
        ('old','現行DP3','実測の変化量を学習　epoch 80　seed 43'),
        ('measured','再学習DP3・実測基準',f'実測基準　epoch {measured}　seed 43'),
        ('median','学習指令の中央値','直前指令に学習用20実演の変化量の中央値を加算。指は絶対角の中央値')]
    episodes=[]
    for split,label in [('test','テスト'),('validation','検証')]:
        qs=np.load(ANCHOR/f'{split}-ik.npz')
        assert qs['ids'].tolist()==meta['split'][split]
        for i,ep in enumerate(qs['ids']):
            d=dict(np.load(RUN/f'dataset/{ep}.npz'))
            gt=d['command']
            base=arm.fk(gt)[-1]
            def build_motion(q,*args):
                return motion(arm,d['axes'],q,gt,base,*args)
            cloud=d['cloud']@d['axes'].T+d['origin']
            note='開始時の点群と実測値から、握り終わりまでを一度だけ予測。表示値は教示指令とオフラインIKで復元した動きの差です。'
            episodes.append(dict(name=f'{label}　実演 {ep}',note=note,measured=build_motion(gt),fixed=build_motion(d['measured']),
                paths={key:build_motion(qs[key][0,i],title,desc) for key,title,desc in methods},
                center=d['origin'].tolist(),axes=d['axes'].tolist(),floor=float(d['floor']),cloud=cloud.round(5).tolist(),
                stamps=[str(t) for t in d['timestamp_ns']],duration=float(np.ptp(d['timestamp_ns']))*1e-9))
    node=ROOT.parent/'kaina-policy-platform/foxglove/inference-control-panel/node_modules'
    js=substitute((SRC/'closure_view.js').read_text(),[
        ("method in d.paths?method:'relative'","method in d.paths?method:'anchored'"),
        ('比較動作 − 実測','予測 − 教示指令'),('実測時刻','比較時刻'),(' %　実測 ',' %　教示 '),
        ('frame.value=12;', 'frame.value=6;')])
    bundle=RUN/'bundle.js'
    subprocess.run([node/'@esbuild/linux-arm64/bin/esbuild','--bundle','--minify','--alias:three='+str(node/'three'),
                    '--outfile='+str(bundle)],cwd=SRC,input=js,text=True,check=True)
    payload=dict(robot=robot,episodes=episodes,mount=np.load(ROOT/'runs/chasen-dp3-entry/geometry.npz')['mount'].tolist())
    base_html=(SRC/'closure_view.html').read_text()
    desc=base_html[base_html.index('<p>ドラッグ'):base_html.index('<script>const DATA')]
    html=substitute(base_html,[
        ('握り込み中の右手','教示指令と握り込みの予測'),
        ('checkbox"> 実測','checkbox"> 教示指令'),('比較する動作','予測指令'),
        ('<input id="fixed" type="checkbox"> 腕固定＋旧録画','<input checked id="fixed" type="checkbox"> 教示時の実測'),
        (desc,'<p>ドラッグで回転、ホイールで拡大。点群は入力時のまま固定。水色は教示指令、紫は同時刻の実測、橙は予測指令です。左腕は教示指令で補完。各実演を16区間に揃えたスロー再生で、接触や実機の追従遅れはシミュレーションしていません。</p>\n'),
        ('/*PAYLOAD*/',json.dumps(payload,separators=(',',':'))),('/*BUNDLE*/',bundle.read_text())])
    (site/'index.html').write_text(html)
if __name__=='__main__':build()
