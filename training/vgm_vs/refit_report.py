"""Generate paired, browser-local and Tailscale artifacts without touching the original."""
from pathlib import Path
import shutil
import sys

import numpy as np
from report import read, save, bundle, offline, LABELS

OPTIONS={'dual':'修正②　移動量と終点を併用','adapted':'修正①　RGB＋実測掌＋教示分布','rgb':'RGBのみ','fusion':'RGB＋実測掌','before':'修正前'}


def export(root):
    run=root/'refit'
    site=run/'site'
    old=root/'site'
    result=run/'open_loop'
    summary=read(result/'summary.json')
    index=read(old/'index.json')
    audit=read(run/'input-output.json')
    assert audit['dual_sha256']==summary['dual_sha256']
    index['diagnostic']=audit['scores']
    for name in ('input-output.json','future-reference-diagnostic.json'):
        if (run/name).exists():
            shutil.copyfile(run/name,site/name)
    site.mkdir(exist_ok=True)
    bundle(site)
    for f in ('position_predictions.csv','summary.json'):
        shutil.copyfile(result/f,site/f)
    index.update(options=OPTIONS,stats={},max=max(s['total']['all']['position_mm']['maximum'] for s in summary['scores'].values()))
    for mode,bygroup in summary['scores'].items():
        index['stats'][mode]={}
        for group in [*LABELS,'total']:
            stats=bygroup[group]
            index['stats'][mode][group]=dict(**stats['all']['position_mm'],near=stats['within30']['position_mm']['mean'],
                hold=stats['within30']['remaining_mm']['mean'], wins=stats['improved_over_hold_near'],
                nearCount=stats['within30']['count'])
    for c in index['clips']:
        key=c['key']
        (site/key).mkdir(exist_ok=True)
        for f in (old/key).iterdir():
            if f.suffix in ('.bin','.jpg') and not (site/key/f.name).exists():
                shutil.copyfile(f,site/key/f.name)
        e=read(old/key/'replay.json')
        e['trainingClips']=audit['samples'][key]['training_clips']
        e['variants']={}
        c['variants']={}
        with np.load(result/(key+'.npz')) as a:
            np.testing.assert_array_equal(a['stamp'],[int(t['ns']) for t in e['timing']])
            np.testing.assert_allclose(a['before'],e['pred'],atol=1e-9)
            for mode in OPTIONS:
                s=summary['clips'][key]['scores'][mode]
                e['variants'][mode]=dict(pred=a[mode].tolist(),err=a[mode+'_mm'].tolist(),rot=a[mode+'_deg'].tolist())
                c['variants'][mode]=dict(**s['all']['position_mm'],errors=e['variants'][mode]['err'],
                                        deg=s['all']['angle_deg']['mean'],last=s['last_mm'])
        for k in ('pred','err','rot'):del e[k]
        save(site/key/'replay.json',e)
        c.update(c['variants']['dual'])
    save(site/'index.json',index)
    offline(run)


if __name__=='__main__':
    export(Path(sys.argv[1]).resolve())
