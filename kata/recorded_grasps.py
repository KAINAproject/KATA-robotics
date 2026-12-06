"""Import the original wrist frames, measured grasp positions and nominal approach paths."""
from hashlib import file_digest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from rosbags.rosbag2 import Reader
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def checked(path, checksum):
    if digest(path) != checksum:
        raise ValueError(f"Grasp import checksum differs: {path}")
    return path


def aligned(stamps, times, joints):
    hi = np.searchsorted(times, stamps)
    right = np.minimum(hi,len(times)-1)
    left = np.maximum(0,right-1)
    span = times[right]-times[left]
    good = ((stamps>=times[0]) & (stamps<=times[-1]) & ((span<=50_000_000) | (times[right]==stamps)))
    ratio = ((stamps-times[left])/np.maximum(1,span))[:,None]
    return joints[left] + ratio*(joints[right]-joints[left]), good


def import_approaches(platform, bundle, config, library):
    sys.path.insert(0,str(platform/"tools"))
    from reference_ee_kinematics import EE_LINKS, MODEL_SOURCE, V4_URDF, ReferenceKinematics
    ref = config["reference"]
    recording = json.loads(checked(bundle/'manifest.json',ref["bundle_sha256"]).read_bytes())
    folder = platform/'data/recordings'/ref['session']
    original = json.loads(checked(folder/'manifest.json',ref['recording_manifest_sha256']).read_bytes())
    spec = json.loads((library/'tasks/sadocomplete.json').read_bytes())['teaching_events']['verified']
    annotation = json.loads(checked(library/'annotations'/spec['file'],spec['sha256']).read_bytes())
    if annotation['reference']['sha256'] != recording['sha256']['trajectory.npz']:
        raise ValueError("Grasp landmarks do not match recorded joint commands")
    skills = json.loads((library/'skills.json').read_bytes())
    rows = {}
    for event in annotation['actions']:
        if event['action'] != 'grasp' or event['confidence'] == 'low':
            continue
        for skill in skills.values():
            match = skill.get('teaching_refinement')
            if not match or (match['hand'],match['object']) != (event['hand'],event['object']):
                continue
            name = match['grasp_window']
            if name not in config['grasps']:
                continue
            if name in rows:
                raise ValueError(f"Ambiguous taught grasp for {name}")
            rows[name] = dict(side=event['hand'], approach_frame=event['reference']['start_frame'],
                              grasp_frame=event['event_frame'], rejoin_frame=config['grasps'][name]['end_frame'],
                              recorded_until_frame=min(event['reference']['stop_frame']-1,
                                                       round(event['finger_change_s'][1]*ref['fps'])))
    if set(rows) != set(config['grasps']):
        raise ValueError("Every enabled grasp needs an observed teaching landmark")
    origin, period = recording['origin_ns'], 10**9//ref['fps']
    windows = {name:(origin+v['approach_frame']*period-350_000_000,origin+v['recorded_until_frame']*period+50_000_000)
               for name,v in rows.items()}
    images = {name:{} for name in rows}
    measured = {}
    codec = Ros2CdrCodec()
    for part in original['segments']:
        if part['episode_index'] != ref['episode']:
            continue
        bag = folder/part['name']
        checked(bag/(bag.name+'.mcap'),part['sha256'])
        with Reader(bag) as reader:
            topics = {'/joint_states','/camera/wrist/right/rgb','/camera/wrist/left/rgb'}
            for connection,stamp,payload in reader.messages(connections=[c for c in reader.connections if c.topic in topics]):
                if connection.topic == '/joint_states':
                    if any(lo-60_000_000<=stamp<=hi+60_000_000 for lo,hi in windows.values()):
                        measured[stamp] = codec.deserialize_joint_state(payload,KAINA_POLICY_JOINT_NAMES)['joint_positions']
                else:
                    for name, (lo,hi) in windows.items():
                        if lo<=stamp<=hi and connection.topic==f'/camera/wrist/{rows[name]["side"]}/rgb':
                            images[name][stamp] = bytes(codec.deserialize_compressed_image(payload)['data'])
    times = np.array(sorted(measured),dtype=np.int64)
    joints = np.array([measured[t] for t in times])
    kin = ReferenceKinematics()
    kin.require_calibration_frame(config['ee_frame'])
    with np.load(checked(bundle/'trajectory.npz',recording['sha256']['trajectory.npz'])) as data:
        replay = data['commands']
    parent = bundle/'grasp-approaches'
    parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=parent) as temporary:
        out = Path(temporary)/'content'
        out.mkdir()
        for name,row in rows.items():
            side = ('right','left').index(row['side'])
            link = EE_LINKS[side]
            stamps = np.array(sorted(images[name]),dtype=np.int64)
            q, good = aligned(stamps,times,joints)
            stamps, q = stamps[good], q[good]
            if len(stamps)<2:
                raise ValueError(f"Missing wrist history for {name}")
            jpegs = [images[name][t] for t in stamps]
            wrist = out/(name+'-wrist.npz')
            np.savez(wrist,stamps=stamps,joints=q,offsets=np.cumsum([0]+[len(j) for j in jpegs]),
                     jpegs=np.frombuffer(b''.join(jpegs),np.uint8))
            grasp, valid = aligned(np.array([origin+row['grasp_frame']*period]),times,joints)
            if not valid[0]:
                raise ValueError(f"Missing measured joints at the taught grasp for {name}")
            path = replay[row['approach_frame']:row['rejoin_frame']+1]
            row.update(grasp_xyz_m=kin.forward_xyz(grasp,link)[0].round(9).tolist(),
                       replay_xyz_m=kin.forward_xyz(path,link).round(9).tolist(), wrist_sha256=digest(wrist))
        result = dict(session=ref['session'],episode=ref['episode'],fps=ref['fps'],ee_frame=kin.root_frame,
                      reference_sha256=ref['bundle_sha256'], visual_grasps_sha256=annotation['annotation_sha256'],
                      urdf_sha256=digest(V4_URDF),joint_contract_sha256=digest(MODEL_SOURCE),grasps=rows)
        manifest = out/'manifest.json'
        manifest.write_text(json.dumps(result,sort_keys=True,allow_nan=False)+'\n')
        checksum = digest(manifest)
        expected = config['grasp_control'].get('recording_sha256')
        if expected and checksum != expected:
            raise ValueError(f"Grasp recording checksum differs: {checksum}")
        dest = parent/checksum
        if dest.exists():
            checked(dest/'manifest.json',checksum)
            for name,row in rows.items():
                checked(dest/(name+'-wrist.npz'),row['wrist_sha256'])
        else:
            out.rename(dest)
        print(f"Grasp recording {checksum}",flush=True)
