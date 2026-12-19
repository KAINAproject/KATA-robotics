"""D435 scene anchors and rigid warping of the recorded Pick&Place trajectory."""

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import numpy as np
from rosbags.rosbag2 import Reader

from kaina_policy.foreground_pointcloud import rigid_matrix
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.integrations.table_geometry import rotation_from_camera
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from tools.pointcloud_reference_baseline import dump, read, sha, smoothstep
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF
from .mcap_reference import file_hash, read_frames
from .pick_place_phases import FPS, OBS_STEPS, SIDES, find_phases, interpolate_pose
from .pick_place_vision import localize
from .pinocchio_ik import TablePinocchioIK, retime
from . import cupmovev3


ROOT = Path(__file__).resolve().parents[2]
MODE = 'd435_wrist_dp'
ROBOT_FRAME = 'R_shoulder_pitch_v4.0'


def is_cupmovev3(config):
    return config['planning'].get('task') == cupmovev3.TASK


def validate_config(config):
    spec, settings, cameras, wrist = (config[key] for key in ('reference', 'planning', 'cameras', 'refinement'))
    if type(spec['episode_index']) is not int or spec['episode_index'] < 0:
        raise ValueError('reference.episode_index must identify a recorded train episode')
    seconds = spec['scene_seconds']
    if isinstance(seconds, bool) or not np.isfinite(seconds) or seconds < 0:
        raise ValueError('reference.scene_seconds must be nonnegative')
    task = settings.get('task', 'pick_place')
    if task not in ('pick_place', cupmovev3.TASK) or wrist.get('task', 'pick_place') != task:
        raise ValueError('Scene and wrist refinement tasks must match')
    kind = wrist.get('kind', 'trajectory_dp')
    if kind not in ('trajectory_dp', 'visual_servo_dp'):
        raise ValueError('Unknown wrist refinement kind')
    model_input = wrist.get('model_input', 'wrist')
    if model_input not in ('wrist', 'umi') or (model_input == 'umi' and kind != 'visual_servo_dp'):
        raise ValueError('UMI inputs require the CupMovev3 visual-servo profile')
    if kind == 'visual_servo_dp':
        if task != cupmovev3.TASK or config['execution']['rate'] != 1.:
            raise ValueError('Wrist visual servo requires CupMovev3 at the recorded execution rate')
        update_hz = wrist.get('update_hz', 5)
        if type(update_hz) is not int or update_hz not in (5, 10):
            raise ValueError('refinement.update_hz must be 5 or 10')
        goal_update_weight = wrist.get('goal_update_weight', 1.)
        if type(goal_update_weight) not in (int, float) or not 0 < goal_update_weight <= 1:
            raise ValueError('refinement.goal_update_weight must be in (0, 1]')
        if model_input == 'umi':
            from .cupmovev3_umi_contract import SEED

            if not cameras.get('gemini336') or wrist.get('seed') != SEED:
                raise ValueError('UMI requires Gemini336 and the fixed-seed input contract')
    lead_frames = wrist.get('pick_handoff_lead_frames', {})
    if (not isinstance(lead_frames, dict) or not lead_frames.keys() <= set(SIDES)
            or any(type(value) is not int or value < 0 for value in lead_frames.values())
            or (lead_frames and kind != 'visual_servo_dp')):
        raise ValueError('refinement.pick_handoff_lead_frames expects nonnegative frame counts by hand for visual servo')
    for key in ('pick_handoff_distance_m', 'grasp_position_tolerance_m'):
        value = wrist.get(key)
        if value is not None and (kind != 'visual_servo_dp' or type(value) not in (int, float)
                                  or not np.isfinite(value) or value <= 0):
            raise ValueError(f'refinement.{key} must be positive for visual servo')
    completion = wrist.get('prediction_stop')
    if completion is not None:
        names = ('translation_m', 'rotation_deg')
        if (kind != 'visual_servo_dp' or not isinstance(completion, dict) or set(completion) != set(names)
                or any(type(completion[key]) not in (int, float)
                       or not np.isfinite(completion[key]) or completion[key] <= 0 for key in names)):
            raise ValueError('Prediction stop requires visual servo and positive translation and rotation thresholds')
    recovery = wrist.get('stall_recovery')
    if recovery is not None:
        names = ('watch_seconds', 'movement_m', 'lift_m', 'lift_seconds')
        if (model_input != 'umi' or wrist.get('grasp_position_tolerance_m') is None
                or not isinstance(recovery, dict) or set(recovery) != set(names)
                or any(type(recovery[key]) not in (int, float)
                       or not np.isfinite(recovery[key]) or recovery[key] <= 0 for key in names)):
            raise ValueError('DP stall recovery requires UMI, a grasp tolerance and four positive settings')
    if lead_frames and wrist.get('pick_handoff_distance_m') is not None:
        raise ValueError('Select either distance-based or frame-based pick handoff')
    bounds = ('workspace_xy_m', 'right_object_y_m')
    if is_cupmovev3(config):
        bounds += ('handover_object_y_m', 'cup_height_m', 'cup_diameter_m')
        table_xy = np.asarray(settings['table_anchor_xy_m'], float)
        if table_xy.shape != (2,) or not np.isfinite(table_xy).all():
            raise ValueError('planning.table_anchor_xy_m must contain two finite coordinates')
    else:
        bounds += ('basket_y_m', 'left_object_y_m')
        if type(settings['apply_meat_yaw']) is not bool:
            raise ValueError('planning.apply_meat_yaw must be boolean')
    for key in bounds:
        limits = np.asarray(settings[key], dtype=float)
        shape = (2, 2) if key == 'workspace_xy_m' else (2,)
        if limits.shape != shape or not np.isfinite(limits).all() or np.any(limits[0] >= limits[1]):
            raise ValueError(f'planning.{key} must specify increasing bounds')
    serials = [cameras['wrist'][f'{side}_serial'] for side in SIDES]
    if any(not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', value) for value in serials) or serials[0] == serials[1]:
        raise ValueError('Configure two distinct wrist camera serials')
    url = urlsplit(wrist['url'])
    if url.scheme != 'http' or not url.hostname or not url.port or url.path not in ('', '/wrist') or url.query or url.fragment or url.username is not None:
        raise ValueError('refinement.url must be an HTTP service endpoint with an explicit port')
    if type(config.get('detection_attempts')) is not int or config['detection_attempts'] < 1:
        raise ValueError('detection_attempts must be a positive integer')
    if type(wrist['seed']) is not int or not 0 <= wrist['seed'] < 2**32:
        raise ValueError('refinement.seed must be an unsigned 32-bit integer')
    if type(wrist['rejoin_frames']) is not int or wrist['rejoin_frames'] < 1:
        raise ValueError('refinement.rejoin_frames must be a positive frame count')
    gain = wrist['gain']
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not 0 < gain <= 1:
        raise ValueError('refinement.gain must be in (0, 1]')


def execution_phases(config, reference):
    """Move the DP handoff while keeping the recorded contact and hold landmarks."""
    settings = config['refinement']
    lead_frames = settings.get('pick_handoff_lead_frames', {})
    if not lead_frames:
        return reference.phases
    phases = [replace(phase, handoff=phase.handoff - lead_frames.get(phase.side, 0)) if phase.stage == 'pick' else phase
              for phase in reference.phases]
    if (phases[0].handoff < OBS_STEPS
            or any(a.hold_until >= b.handoff for a, b in zip(phases, phases[1:]))):
        raise ValueError('The DP handoff is too early for the selected recording')
    if is_cupmovev3(config):
        cupmovev3.refresh_frame(phases, settings['rejoin_frames'])
    return phases


def camera_mount(config):
    path = ROOT / config['reference']['robot_camera_prior']
    prior = read(path)
    if prior['coordinate_frame'] != ROBOT_FRAME:
        raise ValueError('D435 mount must be calibrated in the native v4 root frame')
    transform = np.eye(4)
    transform[:3, :3] = rotation_from_camera(prior['camera'])
    transform[:3, 3] = prior['camera']['position']
    return path, rigid_matrix(transform)


class Recording:
    """Pins the synchronized joint grid to the very same raw recording as D435."""

    def __init__(self, config):
        self.spec = config['reference']
        self.directory = ROOT / self.spec['dataset']
        self.dataset = read(self.directory / 'manifest.json')
        self.session = ROOT / self.dataset['source']
        manifest_path = self.session / 'manifest.json'
        self.manifest = read(manifest_path)
        self.manifest_sha256 = sha(manifest_path)
        if (not self.manifest.get('clean_shutdown') or self.manifest.get('drops') or self.dataset['fps'] != FPS
                or self.dataset['action_names'] != list(KAINA_COMMAND_NAMES)):
            raise ValueError('Expected the finalized, validated v2.3 recording and canonical 10 Hz joints')
        recorded = {row['name']: row['sha256'] for row in self.manifest['segments']}
        if any(recorded.get(row['source_segment']) != row['source_mcap_sha256']
               for rows in self.dataset['splits'].values() for row in rows):
            raise ValueError('Recorder and synchronized wrist dataset segment hashes differ')
        self.prior_path, self.robot_from_d435 = camera_mount(config)

    def select(self, episode=None):
        if episode is None:
            rows = self.dataset['splits']['train']
            episode = self.spec['episode_index']
        else:
            rows = [row for split in self.dataset['splits'].values() for row in split]
        selected = [row for row in rows if row['episode_id'] == episode]
        if len(selected) != 1:
            raise ValueError(f'No unique recorded Pick&Place episode {episode}')
        return selected[0]

    def joints(self, row, *, executable=True):
        path = self.directory / row['path']
        if sha(path) != row['sha256']:
            raise ValueError('Synchronized joint episode hash differs')
        with np.load(path, allow_pickle=False) as frames:
            action, state, ticks = (frames[key] for key in ('action', 'state', 'tick'))
        if (len(ticks) < 2 or action.shape != (len(ticks), 38) or state.shape != action.shape or not np.isfinite(action).all()
                or not np.isfinite(state).all() or (executable and np.max(np.abs(action)) > 3.14)
                or not np.all(np.diff(ticks) == 10**9 // FPS)):
            raise ValueError('Invalid 10 Hz wrist recording joint trajectory')
        return action, state

    def read_scene(self, row, *, frame_index=None):
        segment, = [s for s in self.manifest['segments'] if s['name'] == row['source_segment']]
        path = self.session / segment['name'] / (segment['name'] + '.mcap')
        if segment['sha256'] != row['source_mcap_sha256'] or file_hash(path) != segment['sha256']:
            raise ValueError('D435 MCAP hash does not match synchronized joint episode')
        timestamp = segment['first_timestamp_ns'] + int(self.spec['scene_seconds'] * 1e9)
        if frame_index is not None:
            with np.load(self.directory / row['path'], allow_pickle=False) as frames:
                timestamp = int(frames['tick'][frame_index])
        with Reader(path) as reader:
            return read_frames(reader, self.manifest, timestamp, 0, Ros2CdrCodec(), cameras=('d435',))['d435']


@dataclass
class Reference:
    row: dict
    phases: list
    joints: np.ndarray
    poses: np.ndarray
    anchors: dict
    camera_timestamp_ns: int
    source_manifest_sha256: str
    dataset_source_manifest_sha256: str


def load_reference(config, recording=None):
    spec = config['reference']
    cup = is_cupmovev3(config)
    pick_start_frames = None
    if recording is None and 'bundle' in spec:
        path = ROOT / spec['bundle']
        if sha(path) != spec['bundle_sha256']:
            raise ValueError('AnchorReplay reference bundle hash differs')
        bundle = read(path)
        expected = dict(schema='kaina-anchorreplay-reference-v1', reference_key=config['reference_key'],
                        ee_frame=ROBOT_FRAME, fps=FPS, command_names=list(KAINA_COMMAND_NAMES),
                        urdf_sha256=sha(V4_URDF), joint_contract_sha256=sha(MODEL_SOURCE))
        if any(bundle.get(key) != value for key, value in expected.items()):
            raise ValueError('AnchorReplay reference frame, URDF or joint contract differs')
        row = bundle['reference_episode']
        joints = np.asarray(bundle['commands_rad'], dtype=float)
        if (joints.ndim != 2 or joints.shape[1] != len(KAINA_COMMAND_NAMES) or len(joints) < 2
                or not np.isfinite(joints).all() or np.max(np.abs(joints)) > 3.14):
            raise ValueError('Invalid AnchorReplay reference joints')
        names = cupmovev3.ANCHORS if cup else ('right', 'left', 'basket')
        anchors = {name: rigid_matrix(bundle['anchors'][name]) for name in names}
        timestamp = int(bundle['reference_timestamp_ns'])
        source_digest = bundle['source_manifest_sha256']
        dataset_digest = bundle['dataset_source_manifest_sha256']
        pick_start_frames = bundle.get('pick_start_frames')
    else:
        recording = recording if recording is not None else Recording(config)
        row = recording.select()
        joints, _ = recording.joints(row)
        frame = recording.read_scene(row)
        if cup:
            phases = find_phases(joints)
            refresh = cupmovev3.refresh_frame(phases, config['refinement']['rejoin_frames'])
            later = recording.read_scene(row, frame_index=refresh)
            anchors, _ = cupmovev3.localize(frame, recording.robot_from_d435, config['planning'])
            at_handover, _ = cupmovev3.localize(later, recording.robot_from_d435, config['planning'], handover=True)
            anchors['handover_cup'] = at_handover['handover_cup']
        else:
            anchors, _ = localize(frame, recording.robot_from_d435, config['planning'])
        timestamp = frame['timestamp_ns']
        source_digest = recording.manifest_sha256
        dataset_digest = recording.dataset['source_manifest_sha256']
    phases = find_phases(joints, pick_start_frames=pick_start_frames)
    if cup:
        cup_replay_frames(config, phases)
    if any(a.hold_until >= b.handoff for a, b in zip(phases, phases[1:])):
        raise ValueError('The selected reference contains overlapping wrist refinement phases')
    solver = TablePinocchioIK(np.eye(4), config['ik'])
    poses = np.stack([solver.forward(q) for q in joints])
    return Reference(row, phases, joints, poses, anchors, timestamp, source_digest, dataset_digest)


def export_reference(config, output):
    recording = Recording(config)
    reference = load_reference(config, recording)
    bundle = dict(schema='kaina-anchorreplay-reference-v1', reference_key=config['reference_key'],
                  ee_frame=ROBOT_FRAME, fps=FPS, command_names=list(KAINA_COMMAND_NAMES),
                  urdf_sha256=sha(V4_URDF), joint_contract_sha256=sha(MODEL_SOURCE),
                  reference_episode={key: reference.row[key] for key in ('episode_id', 'source_segment', 'source_mcap_sha256')},
                  commands_rad=reference.joints.tolist(), reference_timestamp_ns=str(reference.camera_timestamp_ns),
                  source_manifest_sha256=reference.source_manifest_sha256,
                  dataset_source_manifest_sha256=reference.dataset_source_manifest_sha256,
                  anchors={name: pose.tolist() for name, pose in reference.anchors.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(bundle, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return reference


def recorded_scenes(config, recording, row):
    frame = recording.read_scene(row)
    handover = None
    if is_cupmovev3(config):
        commands, _ = recording.joints(row, executable=False)
        refresh = cupmovev3.refresh_frame(find_phases(commands), config['refinement']['rejoin_frames'])
        handover = recording.read_scene(row, frame_index=refresh)
    return frame, handover


def warp_reference(poses, phases, recorded, current):
    offsets = {name: rigid_matrix(current[name]) @ np.linalg.inv(rigid_matrix(recorded[name]))
               for name in ('right', 'left', 'basket')}
    goals = poses.copy()
    for side_index, side in enumerate(SIDES):
        pick, place = (phase for phase in phases if phase.side == side)
        place_alignment = ((place.handoff, offsets['basket']),)
        if side == 'left':
            # Finish the recorded lift before basket alignment folds the left elbow inward.
            place_alignment = ((place.handoff, np.eye(4)), (place.commit, offsets['basket']))
        landmarks = ((0, np.eye(4)), (pick.handoff, offsets[side]), (pick.hold_until, offsets[side]),
                     *place_alignment, (place.hold_until, offsets['basket']),
                     (len(poses) - 1, np.eye(4)))
        for (begin, start), (end, finish) in zip(landmarks, landmarks[1:]):
            selection = slice(begin, end + 1)
            weights = smoothstep(np.linspace(0., 1., end - begin + 1))
            goals[selection, side_index] = interpolate_pose(start, finish, weights) @ poses[selection, side_index]
    return goals, offsets


def timing(config, commands):
    settings = config['execution']
    speed = settings['max_speed_rad_s']
    if speed is None:
        return np.arange(len(commands), dtype=float) / (FPS * settings['rate'])
    return retime(commands, FPS, settings['rate'], speed)


def live_localize(config, frame, robot_from_d435):
    detector = cupmovev3.localize if is_cupmovev3(config) else localize
    return detector(frame, robot_from_d435, config['planning'])


def cup_replay_frames(config, phases):
    planning = config['planning']
    refresh = cupmovev3.refresh_frame(phases, config['refinement']['rejoin_frames'],
                                     frame=planning.get('handover_observation_frame'))
    protected = planning.get('kettle_reference_frames')
    if protected is not None:
        if (not isinstance(protected, list) or len(protected) != 2
                or any(type(frame) is not int for frame in protected)
                or not phases[1].hold_until < protected[0] < protected[1] < refresh):
            raise ValueError('The kettle replay must fit between the right cup release and the handover observation')
    return refresh, protected


def plan(config, reference, frame, output, source, *, handover_frame=None, detection=None, on_ik_failure=None):
    phases = execution_phases(config, reference)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prior_path, robot_from_d435 = camera_mount(config)
    report = dict(schema='kaina-table-reference-plan-v1', planning_mode=MODE, source=source,
                  ee_frame=ROBOT_FRAME, command_names=list(KAINA_COMMAND_NAMES),
                  reference_key=config['reference_key'], reference_episode=reference.row,
                  reference_timestamp_ns=str(reference.camera_timestamp_ns), phases=[asdict(p) for p in phases],
                  source_manifest_sha256=reference.source_manifest_sha256,
                  dataset_source_manifest_sha256=reference.dataset_source_manifest_sha256,
                  robot_from_table=np.eye(4).tolist(), d435_mount_sha256=sha(prior_path),
                  status='planning', robot_commands_sent=False)
    cup = is_cupmovev3(config)
    protected = None
    try:
        if source['kind'] == 'bundled_smoke' and detection is None:
            current = {name: pose.copy() for name, pose in reference.anchors.items()}
            right, left, destination = cupmovev3.ANCHORS if cup else ('right', 'left', 'basket')
            current[right][:3, 3] += [.015, -.010, 0.]
            current[left][:3, 3] += [-.015, .010, 0.]
            if not cup:
                current[destination][:3, 3] += [.010, -.012, 0.]
        else:
            current, quality = detection if detection is not None else live_localize(config, frame, robot_from_d435)
            report['d435'] = dict(timestamp_ns=str(frame['timestamp_ns']), sequence=frame['sequence'],
                                 session_id=frame['session_id'], detections=quality)
        if cup:
            report['task'] = cupmovev3.TASK
            if source['kind'] == 'live' and config['refinement'].get('kind') == 'visual_servo_dp':
                cupmovev3.record_cup_detection(output, frame, current['right_cup'])
            refresh, protected = cup_replay_frames(config, phases)
            report['cup_handover_refresh_frame'] = refresh
            if protected:
                report['kettle_reference_frames'] = protected
            if handover_frame is not None:
                measured, quality = cupmovev3.localize(handover_frame, robot_from_d435, config['planning'], handover=True)
                current['handover_cup'] = measured['handover_cup']
                report['handover_d435'] = dict(timestamp_ns=str(handover_frame['timestamp_ns']), detections=quality)
            elif 'handover_cup' not in current:
                table_delta = current['table'] @ np.linalg.inv(reference.anchors['table'])
                current['handover_cup'] = table_delta @ reference.anchors['handover_cup']
            goals, offsets = cupmovev3.warp(reference.poses, reference.phases, reference.anchors, current, refresh,
                                           right_end=protected[0] if protected else None)
        else:
            goals, offsets = warp_reference(reference.poses, reference.phases, reference.anchors, current)
        report['anchors'] = {name: {'recorded': reference.anchors[name].tolist(), 'current': current[name].tolist(),
                                    'transform': offsets[name].tolist()} for name in offsets}
        solver = TablePinocchioIK(np.eye(4), config['ik'])
        if protected:
            # Reserve the original joint commands through the kettle and the post-kettle observation.
            commands, records = reference.joints.copy(), []
            for begin, end in ((0, protected[0]), (refresh + 1, len(commands))):
                options = {} if on_ik_failure is None else dict(on_failure=lambda f, s, e: on_ik_failure(begin+f, s, e))
                commands[begin:end], solved = solver.solve_trajectory(goals[begin:end], reference.joints[begin:end], **options)
                records.extend({**row, 'frame': row['frame'] + begin} for row in solved)
        else:
            options = {} if on_ik_failure is None else dict(on_failure=on_ik_failure)
            commands, records = solver.solve_trajectory(goals, reference.joints, **options)
        times = timing(config, commands)
        np.savez_compressed(output / 'trajectory.npz', commands=commands, time_s=times,
                            ee_root_poses=goals, reference_ee_root_poses=reference.poses)
        dump(output / 'ik.json', {'solver': 'pinocchio', 'ee_frame': ROBOT_FRAME, 'frames': records})
        report.update(status='ready' if on_ik_failure is None else 'preflight', frames=len(commands), duration_seconds=float(times[-1]),
                      max_ik_position_error_mm=max((row['position_error_m'] for row in records), default=0.) * 1000,
                      urdf_sha256=sha(V4_URDF), joint_contract_sha256=sha(MODEL_SOURCE),
                      trajectory_sha256=sha(output / 'trajectory.npz'), planned_at_ns=str(time.time_ns()))
        return report
    except Exception as exc:
        report.update(status='blocked', error=str(exc))
        raise
    finally:
        dump(output / 'plan.json', report)
