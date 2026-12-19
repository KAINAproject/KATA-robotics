"""Run inside reference-ik with runs mounted read-only at /data."""
import json,csv
from pathlib import Path
import numpy as np
from kata.trajectory import chasen_live
from kata.chasen_dp3 import object_frame
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
root=Path('/data')
print('run,tracking,command_gap,actual_gap,dx,dy,dz,target_height,height')
for rec in csv.DictReader(open(root/'table-xy/live.csv')):
    if rec['name']!='chasen' or rec['current']!='True':continue
    r=root/rec['run']
    shot=json.load(open(r/'operator-chasen-grasp.json'))
    c=np.array(shot['xyz_m'])
    axes,floor=object_frame(c,shot['quality']['table_plane'])
    cfg=json.load(open(r/'profiles/sadocomplete.json'))
    solver=TablePinocchioIK(np.eye(4),cfg['ik'])
    goal=chasen_live.training_poses(cfg['chasen_dp3']['guidance_sha256'],(c,axes),0)[1][-1,:3,3]
    t=json.load(open(next(r.glob('step-*/chasen-dp3.json'))))[-1]
    rows=[x for x in map(json.loads,open(r/'robot-io.jsonl')) if x['phase']=='chasen_dp3']
    sample=min(rows,key=lambda x:abs(int(x['measured_ns'])-t['ns']))
    assert abs(int(sample['measured_ns'])-t['ns'])<50000000
    cmd,actual=[solver.forward(np.asarray(sample[k]))[0,:3,3] for k in ('command','measured')]
    norm=np.linalg.norm
    print(r.name,*[round(v*1000,3) for v in (norm(actual-cmd),norm(cmd-goal),norm(actual-goal),*((actual-goal)@axes),((goal-c)@axes)[2]-floor,((actual-c)@axes)[2]-floor)],sep=',')
