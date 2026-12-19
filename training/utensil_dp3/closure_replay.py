"""Counterfactual only. Read two stored RGB-D captures. Never open a robot device."""
from pathlib import Path
import sys,json
import numpy as np

IDS=['68c320','dd04d7']
def capture():
    from closure_data import RUN,ROOT,FULL
    from closure_geometry import Arm
    sys.path.insert(0,str(ROOT))
    from kata.chasen_dp3 import object_frame,crop,observe
    g=np.load(FULL/'geometry.npz')
    arm=Arm()
    for id in IDS:
        path,=(ROOT/'runs').glob(id+'*')
        rec=ROOT/'runs/chasen-tilt'/path.name
        c=json.loads((rec/'cal.json').read_bytes())
        assert c['depth_intrinsics']==json.loads((RUN/'dataset/manifest.json').read_bytes())['camera']['calibration']['depth_intrinsics']
        shot=json.loads((path/'operator-chasen-grasp.json').read_bytes())
        last=json.loads((path/'step-4/chasen-dp3.json').read_bytes())[-1]
        center=np.array(shot['xyz_m'])
        axes,floor=object_frame(center,shot['quality']['table_plane'])
        io=[s for s in map(json.loads,(path/'robot-io.jsonl').read_text().splitlines()) if s.get('measured_ns')]
        obs=[];counts=[];skew=[]
        for ts in (int(shot['monotonic_ns']),int(last['ns'])):
            entry=min(io,key=lambda s:abs(int(s['measured_ns'])-ts))
            skew.append((int(entry['measured_ns'])-ts)*1e-6)
            assert abs(skew[-1])<50
            q=np.array(entry['measured'])
            pose=arm.fk(q[None])[-1][0]
            depth=np.ndarray((c['height'],c['width']),'<u2',(rec/f'd{ts}.raw').read_bytes(),strides=(c['stride'],2))[::2,::2]
            xyz=g['rays']*np.float32(c['scale'])*depth[...,None]+g['mount'][:3,3].astype('f')
            pts,mask=crop(xyz[depth>0],center,axes,floor,pose)
            cloud,_,count=observe(pts,mask,np.random.default_rng(42))
            obs.append(cloud);counts.append(count)
        assert counts[0][1]<16 and counts[1][1]>=16
        rot=axes.T@pose[:3,:3]
        base=np.r_[(pose[:3,3]-center)@axes,rot[:,0],rot[:,1],q[7:19]]
        print(id,counts,skew,'logged',last['object_points'],last['hand_points'],'h',base[2]-floor)
        np.savez(RUN/f'{id}-input.npz',cloud=obs,base=base,q=np.tile(q,(17,1)),axes=axes,floor=floor,
            origin=center,skew_ms=skew,counts=counts,stamps=[shot['monotonic_ns'],last['ns']])
def infer_stored():
    from closure_train import XYPolicy,torch,table_xy,infer,sha
    ck=torch.load('dp3.pt',weights_only=True,map_location='cpu')
    assert ck['config']['manifest_sha256']==sha(Path('dataset/manifest.json'))
    model=XYPolicy().cuda().eval()
    model.load_state_dict(ck['model'],strict=True)
    for id in IDS:
        d=np.load(id+'-input.npz')
        x=torch.tensor(np.r_[d['cloud'].reshape(-1),table_xy(d['origin'])],device='cuda')[None]
        out=infer(model,x,'dp3',43)[0].cpu().numpy()
        if ck['config'].get('finger_target')=='delta_rad_from_start':
            out[:,9:]+=d['base'][9:]
        np.save(id+'-output.npy',out)
def inspect():
    from closure_data import RUN
    from closure_geometry import Arm
    from closure_eval import solve,rotation,Rotation
    if '--relative' in sys.argv: RUN=RUN/'relative'
    arm=Arm()
    results={}
    for id in IDS:
        d=dict(np.load(RUN/f'{id}-input.npz'))
        pred=np.load(RUN/f'{id}-output.npy')
        q,stats=solve(arm,d,pred)
        delta=np.rad2deg(q[1]-q[0])
        height=(d['base'][2]-d['floor']+pred[:,2])*1000
        stats.update(delta_mm=(pred[-1,:3]*1000).tolist(),angle_deg=float(np.degrees(Rotation.from_matrix(rotation(pred[-1])).magnitude())),
            start_height_mm=float((d['base'][2]-d['floor'])*1000),min_height_mm=float(height.min()),
            first_step_finger_deg=delta[7:19].tolist(),end_finger_deg=np.degrees(q[-1,7:19]).tolist(),
            skew_ms=d['skew_ms'].tolist(),cloud_counts=d['counts'].tolist(),d435_ns=d['stamps'].tolist())
        print(id,*[np.round(stats[k],2) for k in ('delta_mm','angle_deg','start_height_mm','min_height_mm','min_mm','first_step_finger_deg','end_finger_deg')])
        results[id]=stats
        np.save(RUN/f'{id}-ik.npy',q)
    (RUN/'counterfactual.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    {'capture':capture,'infer':infer_stored,'inspect':inspect}[sys.argv[1]]()
