from endpoint import *
import csv
def run():
    tr=data('train')
    avg=tr[7].mean(0)
    ref=torch.tensor(json.loads((SOURCE/'library/references/chasenCatchReal-33.json').read_bytes())['xyz'][-1],device='cuda')
    records=[]
    for split in ['validation','test']:
        x,y,m,ids,left,goal,term,_,_=data(split)
        active=left<=16
        with np.load(SOURCE/f'runs/dp3-xy/chasen/jitter/{split}.npz') as f:
            # Align original model outputs by episode and preclosure observation index.
            order=np.concatenate([np.flatnonzero(f['episode']==ep)[:int((ids==ep).sum())]
                                  for ep in ids.unique_consecutive().tolist()])
            assert np.array_equal(ids.cpu().numpy(),f['episode'][order])
            np.testing.assert_allclose(f['gt'][order][m.cpu().numpy()],y[m].cpu().numpy())
            base=torch.from_numpy(f['pred'][order]).cuda()
        for kind in ['baseline','weighted','vs','mean','reference']:
            epoch=16 if kind=='baseline' else 0
            if kind in ('weighted','vs'):
                ck=torch.load(kind+'.pt',map_location='cpu',weights_only=True)
                epoch=ck['epoch']
                net=Endpoint() if kind=='vs' else XYPolicy()
                net.load_state_dict(ck['model'])
                net.cuda().eval()
            if kind in ('baseline','weighted'):
                pred=base if kind=='baseline' else predict(net,x)
                end=pred[term][:,:3]
                trajectory=(pred-y)[m][:,:3].norm(dim=1).mean().item()*1000
                fourth=(pred-y)[m[:,3],3,:3].norm(dim=1).mean().item()*1000
                print(kind,split,epoch,'all / fourth',trajectory,fourth)
            elif kind=='vs':
                out=torch.cat([net(b) for b in x.split(32)])
                end=out[active]
                assert torch.isfinite(out).all()
            else:
                end=(avg if kind=='mean' else ref).expand_as(goal[active])
            delta=((end-goal[active])*1000).cpu().numpy()
            print(kind,split,epoch, 'end16',np.linalg.norm(delta,axis=1).mean())
            for ep in ids.unique().tolist():
                episode=ids[active].cpu().numpy()==ep
                for stage,k in [('four',4),('last',1),('eight',8),('sixteen',16)]:
                    ix=np.where(episode & (left[active].cpu().numpy()==k))[0]
                    assert len(ix)==1
                    e=delta[ix[0]]
                    records.append(dict(kind=kind,split=split,epoch=epoch,episode=ep,stage=stage,steps=k,
                                   x=e[0],y=e[1],z=e[2],mm=np.linalg.norm(e)))
    with open('comparison.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
if __name__=='__main__':
    with torch.inference_mode():run()
