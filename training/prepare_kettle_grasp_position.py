"""Pair one pre-approach kettle depth shot with left wrist masks and measured final palm XYZ."""
from pathlib import Path

import cv2
import numpy as np
import torch
from geometry import Camera
from rosbags.rosbag2 import Reader

from cup_path import encode
from kata.detection import NoTarget
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.recorded_grasps import aligned
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES
from policies.common.training_contract import sha256
from policies.reference_replay.pick_place_vision import localize_depth_kettle
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import FINAL_GRASP_XYZ, KETTLE_IN_PALM
from policies.wrist_dp.yakancatch_left_path import load_wrist_encoder
from training.wrist_dp.grasp_mask import KettleMask
from train_cup_grasp_position import checked, SOURCE, SPLITS, WORK

RECORDINGS = Path('/recordings')
GEOMETRY = SOURCE / 'library/kettle-grasp-d435.json'
DEPTH = '/camera/center/depth/image_raw'
WRIST = '/camera/wrist/left/rgb'


def depth_at(bag, session, channels, stamp, codec, geometry, mount):
    c, t, raw = next(bag.messages([channels[DEPTH]], start=stamp))
    cal = session['cameras']['d435']['calibration']
    m = codec.typestore.deserialize_cdr(raw, c.msgtype)
    if m.is_bigendian or m.encoding.lower() not in ('16uc1', 'mono16') or t-stamp > 400_000_000:
        raise ValueError('Missing fresh aligned Z16 in the selected episode')
    frame = dict(width=m.width, height=m.height, depth_stride=m.step, depth_z16=m.data,
                 calibration=cal, depth_scale=cal['depth_scale'])
    center, quality = localize_depth_kettle(frame, mount, geometry['planning'])
    return center, dict(depth_ns=int(t), center_m=center.tolist(), **quality)


def window_data(key, split, episode, stamps, palms, image, goal, center):
    latest = palms[:, -1]
    n = len(latest)
    return dict(keys=np.array([f'{key}/{t}' for t in stamps[:,-1]]), episodes=np.full(n, episode),
                split=np.repeat(split,n), timestamps_ns=stamps, palms=palms, image=image,
                tick=np.rint((stamps[:,-1]-stamps[0,-1])/1e8).astype(int),
                target=np.einsum('ni,nij->nj',goal-latest[:,:3,3],latest[:,:3,:3]).astype(np.float32),
                fixed_object_root_m=np.broadcast_to(center,(n,3)), goal_root_m=np.broadcast_to(goal,(n,3)))


class NoLift(ValueError):
    """The selected interval does not contain a unique grasp followed by a measured lift."""


def lifted_grasp(stamps, joints, center, solver):
    fingers = [KAINA_COMMAND_NAMES.index('left_'+j) for j in ('index_mp','index_pip','middle_mp','middle_pip')]
    flex = np.rad2deg(np.abs(joints[:,fingers]).mean(axis=1))
    poses = np.stack([solver.forward(q)[1,:3,3] for q in joints])
    rises = np.flatnonzero((flex[:-1]<14) & (flex[1:]>=14))+1
    candidates = []
    for rise in rises:
        close = np.flatnonzero((stamps>=stamps[rise]) & (stamps<=stamps[rise]+1_300_000_000) & (flex>=14))
        i = close[np.argmin(poses[close,2])]
        lifted = (stamps>stamps[i]) & (stamps<stamps[i]+3_500_000_000) & (flex>=14)
        if (-.015 < poses[i,2]-center[2] < .15 and np.linalg.norm(poses[i,:2]-center[:2]) < .18
                and np.count_nonzero(lifted & (poses[:,2] > poses[i,2]+.025)) >= 5):
            candidates.append(i)
    if not candidates or np.ptp(stamps[candidates])>1_000_000_000:
        raise NoLift('No unique closure at the kettle followed by a lift')
    return int(stamps[min(candidates,key=lambda i:poses[i,2])])


@torch.inference_mode()
def tea_take(name, ep, eid, split, start, stop, config, models, codec, geometry, mount):
    folder = RECORDINGS/name
    session = read(folder/'manifest.json')
    seg = min((s for s in session['segments'] if s['episode_index']==ep),key=lambda s:s['first_timestamp_ns'])
    path = folder/seg['name']
    checked(next(path.glob('*.mcap')),seg['sha256'])
    origin = seg['first_timestamp_ns']
    camera_serial = session['runtime_config']['environment']['wrist_cameras']['left_serial']
    if (origin + stop*10**9 > seg['last_timestamp_ns'] or camera_serial != config['cameras']['wrist']['left_serial']
            or session['cameras'].get('wrist_left',{}).get('serial',camera_serial) != camera_serial):
        raise ValueError('Tea take does not cover the left grasp')
    stamps, joints, wrist, frames = [], [], [], []
    with Reader(path) as bag:
        ch = {c.topic:c for c in bag.connections}
        center, depth = depth_at(bag,session,ch,origin+start*10**9,codec,geometry,mount)
        for c,t,msg in bag.messages([ch[WRIST],ch['/joint_states']],start=origin+start*10**9,stop=origin+stop*10**9):
            if c.topic == WRIST:
                wrist.append(t)
                frames.append(codec.deserialize_compressed_image(msg)['data'])
            else:
                stamps.append(t)
                joints.append(codec.deserialize_joint_state(msg,KAINA_POLICY_JOINT_NAMES)['joint_positions'])
    solver, camera, mask, encoder, enc_cfg, empty_feature = models
    stamps, joints, wrist = np.array(stamps), np.array(joints), np.array(wrist)
    if np.any(np.diff(stamps)<=0) or np.any(np.diff(wrist)<=0):
        raise ValueError('Non-monotonic tea observations')
    annotated = (name,ep) == (config['reference']['session'],config['reference']['episode'])
    if annotated:
        ref = config['reference']
        digest = config['grasp_control']['recording_sha256']
        annotation = read(checked(Path('/sadocomplete/grasp-approaches')/digest/'manifest.json',digest))['grasps']['kettle']
        commit = origin + round(annotation['grasp_frame']*1e9/ref['fps'])
        label = 'verified teaching grasp frame'
    else:
        commit = lifted_grasp(stamps,joints,center,solver)
        label = 'lowest measured left palm during the first finger closure, followed by lift'
    at, good = aligned(np.array([commit]),stamps,joints)
    if not good.all():
        raise ValueError('Missing measured kettle grasp')
    goal = solver.forward(at[0])[1,:3,3]
    if annotated:
        np.testing.assert_allclose(goal,annotation['grasp_xyz_m'],atol=.0001)
    lift = joints[(stamps>commit) & (stamps<commit+3_500_000_000)][::5]
    if not len(lift) or max(solver.forward(q)[1,2,3] for q in lift) < goal[2]+.025:
        raise ValueError('No measured lift after the kettle grasp')
    ticks = np.arange(origin+start*10**9,commit+1,100_000_000,dtype=np.int64)
    if wrist.size and annotated:
        # Train on every actual exposure in the demonstrated approach. Match the
        # older view to the same 100 ms history used by the live wrist reader.
        index = np.flatnonzero((wrist>depth['depth_ns']) & (wrist<=commit))
        times = wrist[index]
        q, good = aligned(times,stamps,joints)
    elif wrist.size:
        index = np.unique((wrist.searchsorted(ticks,side='right')-1).clip(0))
        times = wrist[index]
        q, good = aligned(times,stamps,joints)
    else:
        if seg['topic_counts'].get(WRIST,0) or name != 'SadoCupYakanv2':
            raise ValueError('Missing expected wrist frames')
        # Earlier tea sessions have true closures and RGB-D, but no wrist camera.
        # Use explicit missing-view examples with real joint timestamps in this branch.
        index = np.unique((stamps.searchsorted(ticks,side='right')-1).clip(0))
        times, q = stamps[index], joints[index]
        good = np.ones(len(times),bool)
    palms = np.stack([solver.forward(row)[1] for row in q])
    current = np.arange(1,len(times))
    before = np.searchsorted(times,times[current]-100_000_000).clip(0,len(times)-1)
    earlier = np.maximum(before-1,0)
    previous = np.where(abs(times[earlier]-times[current]+100_000_000) < abs(times[before]-times[current]+100_000_000),
                        earlier,before)
    dt = times[current]-times[previous]
    valid = ((times[previous]>depth['depth_ns']) & good[previous] & good[current] & (dt>=75e6) & (dt<=125e6)
             & (np.linalg.norm(palms[current,:3,3]-goal,axis=1)<=.15))
    pairs = np.column_stack([previous[valid],current[valid]])
    if not len(pairs):
        raise NoLift('No synchronized 10 Hz approach windows before the grasp')
    unique, inv = np.unique(pairs, return_inverse=True)
    features = []
    for first in range(0,len(unique),8):
        batch = unique[first:first+8]
        if not wrist.size:
            features.extend([empty_feature]*len(batch))
            continue
        rgb = np.stack([cv2.cvtColor(camera.decode(frames[index[i]],1),cv2.COLOR_BGR2RGB) for i in batch])
        with torch.autocast('cuda',dtype=torch.float16):
            binary = (mask(torch.as_tensor(rgb,device='cuda').permute(0,3,1,2))>0).cpu().numpy()
        features.extend(encode(encoder,enc_cfg,binary))
    chunk = window_data(name+'/'+str(ep),split,eid,times[pairs],palms[pairs],np.stack(features)[inv.reshape(pairs.shape)],goal,center)
    return chunk, dict(depth,session=name,episode=ep,split=split,rows=len(pairs),mcap_sha256=seg['sha256'],
                       wrist_source='observed left wrist mask' if wrist.size else 'missing view (empty mask), joint clock',
                       label=label,grasp_ns=commit,grasp_xyz_m=goal.tolist())


if __name__ == '__main__':
    torch.set_num_threads(2)
    dest = WORK/'dataset'
    dest.mkdir(exist_ok=True)
    if (dest/'manifest.json').exists() or (WORK/'goal.pt').exists():
        raise FileExistsError('Use a new output directory')
    config = read(SOURCE/'library/profiles/sadocomplete.json')
    geometry = read(GEOMETRY)
    checked(Path('/reference/d435_mount.json'),geometry['mount_sha256'])
    mount, codec = camera_mount(geometry,Path('/reference')), Ros2CdrCodec()
    mask_sha = config['grasps']['kettle']['mask_sha256']
    mask = KettleMask().cuda().eval().to(memory_format=torch.channels_last)
    mask.load_state_dict(torch.load(checked(Path('/sadocomplete/kettle-mask.pt'),mask_sha),map_location='cpu',weights_only=True)['model'])
    checked(Path('/reference/visual_servo_dp/camera.json'),config['camera_sha256'])
    checked(Path('/encoder/policy.pt'),config['encoder_sha256'])
    encoder, enc_cfg = load_wrist_encoder(Path('/encoder'),'cuda','left')
    empty = encode(encoder,enc_cfg,np.zeros((1,224,392),bool))[0]
    models = (TablePinocchioIK(np.eye(4),config['ik']),Camera(),mask,encoder,enc_cfg,empty)
    chunks, receipts = [], {}
    session_name = 'SadoCupYakanv2'
    source_manifest = RECORDINGS/session_name/'manifest.json'
    episodes = sorted({r['episode_index'] for r in read(source_manifest)['segments']})
    # The older tea session has a different stand and lacks wrist cameras. Its
    # measured grasps validate the missing-view branch only. Fit on paired real
    # masks and reserve the independent fully observed v0.2 session for the test.
    for ep in episodes:
        split = 'dev'
        try:
            chunk, receipt = tea_take(session_name,ep,ep,split,5,32,config,models,codec,geometry,mount)
        except (NoTarget, NoLift) as exc:
            receipts[str(ep)] = dict(session=session_name,episode=ep,split=split,excluded=str(exc))
            print(ep,split,str(exc),flush=True)
            continue
        chunks.append(chunk)
        receipts[str(ep)] = receipt
        print(ep,split,receipt['rows'],flush=True)
    tea = {}
    for name,ep,eid,split,start,stop in [('sadoCompletev0.1',6,1006,'train',33,57),('sadoCompletev0.2',0,1100,'test',25,49)]:
        chunk, tea[str(eid)] = tea_take(name,ep,eid,split,start,stop,config,models,codec,geometry,mount)
        chunks.append(chunk)
    data = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    splits = {s:sorted(set(data['episodes'][data['split']==s].tolist())) for s in SPLITS}
    rows = {s:int((data['split']==s).sum()) for s in SPLITS}
    if not all(rows.values()) or sum(map(len,splits.values()))!=len(set().union(*splits.values())):
        raise ValueError(f'Invalid kettle episode split: {splits}, {rows}')
    if len(np.unique(data['keys']))!=len(data['keys']) or not np.isfinite(data['target']).all():
        raise ValueError('Repeated observation timestamp or nonfinite kettle target')
    np.savez_compressed(dest/'windows.npz',**data)
    write(dest/'manifest.json',dict(schema='kata-kettle-body-final-xyz-v1',anchor='body_center',action_target=FINAL_GRASP_XYZ,
          observation_pose=KETTLE_IN_PALM,root_frame=config['ee_frame'],units='m',split=splits,rows=rows,
          reference_center_m=tea['1006']['center_m'],reference_grasp_m=tea['1006']['grasp_xyz_m'],
          episodes=receipts,tea_takes=tea,source_manifest_sha256=sha256(source_manifest),mask_sha256=mask_sha,
          encoder_sha256=config['encoder_sha256'],geometry_sha256=sha256(GEOMETRY),
          detector_sha256=sha256(SOURCE/'compat/replay/pick_place_vision.py'),preparer_sha256=sha256(Path(__file__)),
          windows_sha256=sha256(dest/'windows.npz')))
    print('Kettle windows',rows,'reference',tea['1006']['center_m'],flush=True)
