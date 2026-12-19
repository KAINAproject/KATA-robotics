"""Build an offline KATA viewer and a static preview from all held-out predictions."""
import base64
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SRC=Path(__file__).resolve().parent
KATA=SRC.parents[1]
PLATFORM=KATA.parent/'kaina-policy-platform'
VIS=PLATFORM/'outputs/visualizations'
BASE=VIS/'yakancatch_umi_15cm_open_loop/site'
ESBUILD=PLATFORM/'foxglove/inference-control-panel/node_modules/@esbuild/linux-arm64/bin/esbuild'
LABELS={'right-bowl':'茶碗・右','left-bowl':'茶碗・左','chakin':'茶巾・右','chasen':'茶筅・右','kettle':'ヤカン・左'}
PICK={'pickup-chasen':'茶筅の単独接近','tall-tea-bowl':'普通茶碗','flat-tea-bowl':'平茶碗','left-bowl-approach':'左単独接近'}
read=lambda p:json.loads(p.read_bytes())


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))


def bundle(site):
    with TemporaryDirectory() as d:
        tmp=Path(d)
        (tmp/'vendor').symlink_to(BASE/'vendor',target_is_directory=True)
        (tmp/'model.ts').write_bytes((KATA/'foxglove/src/model.ts').read_bytes())
        core=(BASE/'viewer.js').read_text().split('function charts(){')[0].replace("'./model.js'","'./model.ts'")
        core=core.replace("new T.Vector3(.21,.39,.17)","new T.Vector3(.21,episode.link[0]==='R'?-.39:.39,.17)")
        (tmp/'app.js').write_text(core+(SRC/'viewer.js').read_text())
        subprocess.run([ESBUILD,'app.js','--bundle','--minify','--format=iife',
                        '--alias:three=./vendor/build/three.module.js','--outfile='+str(site/'viewer.js')],cwd=tmp,check=True)
    shutil.copyfile(SRC/'viewer.html',site/'index.html')
    for fn in ('robot.json','desk.glb'):shutil.copyfile(BASE/fn,site/fn)
    shutil.copyfile(BASE/'vendor/LICENSE',site/'three-license.txt')


def build(run):
    site=run/'site'
    results=run/'open_loop'
    manifest=read(run/'dataset/manifest.json')
    summary=read(results/'summary.json')
    for fn in ('summary.json','position_predictions.csv'):shutil.copyfile(results/fn,site/fn)
    bundle(site)
    models={}
    for name,label in LABELS.items():
        m=summary['models'][name]['all']
        models[name]=dict(label=label,n=m['count'],**m['position_mm'])
    total=summary['total']['all']
    clips=[c for c in manifest['clips'] if c['split']=='test']
    clips.sort(key=lambda c:(list(models).index(summary['clips'][c['key']]['group']),c['id']!=1100))
    scenes={c['key']:read(site/c['key']/'scene.json') for c in clips}
    tables={c['session']:scenes[c['key']]['table'] for c in clips if scenes[c['key']]['table']}
    for session,s in read(VIS/'cup_pick_open_loop_20261203/scene.json')['sessions'].items():
        if session in ('CupMovev2','CupMovev3'):
            np.testing.assert_allclose(s['robot_from_d435'],next(iter(scenes.values()))['mount'])
            tables[session]=s['robot_from_table']
    rows=[]
    for c in clips:
        key=c['key']
        r=summary['clips'][key]
        g=r['group']
        s=scenes[key]
        if not s['table'] and c['session'] in tables:
            s.update(table=tables[c['session']],table_source='same recording session')
        with np.load(results/(key+'.npz')) as a:
            t=a['stamp']
            timing=s.pop('frames')
            assert [int(u['ns']) for u in timing]==t.tolist()
            for i,u in enumerate(timing):u['t']=float((t[i]-t[0])/1e9)
            remain=1000*np.linalg.norm(a['current'][:,:3,3]-a['gt'][:,:3,3],axis=1)
            e=dict(clip=key,goal=a['gt'][0].tolist(),pred=a['pred'].tolist(),current=a['current'].tolist(),
                   q=a['q'].tolist(),err=a['mm'].tolist(),remaining=remain.tolist(),rot=a['deg'].tolist(),
                   link=c['side'][0].upper()+'_hand_base_ver.6',timing=timing,n=len(t),scene=s)
            save(site/key/'replay.json',e)
        title='通し v0.2' if c['id']==1100 else PICK.get(c['source'],c['session'])
        rows.append(dict(key=key,group=g,ref=c['ref'],label=f"{LABELS[g]}　{title} #{c['episode']}",
                         **r['all']['position_mm'],last=r['last_mm'],deg=r['all']['angle_deg']['mean'],errors=e['err']))
    index=dict(joint_names=manifest['joint_order'],count=total['count'],max=total['position_mm']['maximum'],
               models=models,clips=rows)
    save(site/'index.json',index)
    return index


def offline(run):
    site=run/'site'
    entries={}
    for path in sorted(site.rglob('*')):
        if path.suffix not in {'.json','.csv','.jpg','.glb','.bin'} or path.name=='scene.json':continue
        content=path.read_bytes()
        if path.suffix!='.jpg':content=gzip.compress(content,compresslevel=2,mtime=0)
        entries[str(path.relative_to(site))]=base64.b64encode(content).decode('ascii')
    js=(site/'viewer.js').read_text().replace('</script',r'<\/script')
    file=(site/'index.html').read_text().replace('<script src="viewer.js"></script>',
        '<script>window.recordedFiles='+json.dumps(entries)+'</script><script>'+js+'</script>')
    (run/'open_loop/open_loop.html').write_text(file)


def preview(run,index):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.edgecolor':'#c4cdd5','text.color':'#132636',
                         'xtick.color':'#425969','ytick.color':'#425969','axes.labelcolor':'#425969'})
    fig,axes=plt.subplots(5,1,figsize=(12,8.4))
    fig.subplots_adjust(left=.185,right=.845,top=.855,bottom=.1,hspace=.69)
    fig.text(.035,.945,'手首RGBから予測した把持位置の誤差',fontsize=19,weight='bold')
    fig.text(.035,.904,'VGM-VS  /  未学習の全42区間・1,704観測　　縦軸は誤差 (mm)　　横軸は各録画の観測順。区間ごとに線を分けて表示。',fontsize=11)
    for ax,(key,model) in zip(axes,index['models'].items()):
        rows=[r for r in index['clips'] if r['group']==key]
        start=0
        ticks=[]
        for i,r in enumerate(rows):
            x=np.arange(len(r['errors']))+start
            color='#be4a25' if i==0 else '#087783'
            ax.plot(x,r['errors'],color=color,lw=1.35)
            ax.axvspan(x[0]-.5,x[-1]+.5,alpha=.07 if i%2==0 else .025,color=color,lw=0)
            ticks.append((x[0]+x[-1])/2)
            start=x[-1]+4
        ax.set_xticks(ticks,['通し' if not i else str(i+1) for i in range(len(rows))],fontsize=8)
        ax.set_xlim(-1,start-2)
        ax.set_ylim(0,np.ceil(index['max']/50)*50)
        ax.set_yticks(np.arange(0,index['max']+49,50))
        ax.grid(axis='y',alpha=.23)
        ax.tick_params(length=0,pad=4)
        ax.text(-.22,.58,model['label'],transform=ax.transAxes,fontsize=14,weight='bold')
        ax.text(-.22,.21,f"{len(rows)}区間・{model['n']}観測",transform=ax.transAxes,fontsize=10)
        ax.text(1.025,.56,"平均  %.1f mm"%model['mean'],transform=ax.transAxes,fontsize=12,weight='bold')
        ax.text(1.025,.2,"P95    %.1f mm"%model['p95'],transform=ax.transAxes)
    fig.text(.035,.027,'赤橙は通し教示 v0.2、青緑は個別録画。各区間の番号はビューアの対象別の並び順。各点は実測掌を基準に再予測した終点と教示終点の距離。',fontsize=10)
    fig.savefig(run/'open_loop/overview.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    index=build(root)
    preview(root,index)
    offline(root)
