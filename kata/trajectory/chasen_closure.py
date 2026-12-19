"""Object-frame DP3 wrist motion with learned or recorded finger closure."""
from time import monotonic_ns
from scipy.spatial.transform import Rotation

import numpy as np
from policies.reference_replay.pinocchio_ik import IKError
from policies.reference_replay.segments import smoothstep

from kata.chasen_dp3 import MIN_HAND_POINTS, crop, observe, pack_pair
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.modules import log_recognition, step_dir, write
from . import chasen_live as live, preview
from .catchreal_fingers import finger_commands
from .kettle_return import limited_times


def object_pose(pose, center, axes):
    rotation = axes.T @ pose[:3, :3]
    return np.r_[(pose[:3, 3] - center) @ axes, rotation[:, 0], rotation[:, 1]]


def plan(config, solver, frame, start, measured, prediction):
    """Compute the complete wrist and finger trajectory before sending its first sample."""
    rule = config['chasen_dp3']
    axes = frame[1]
    absolute = rule['closure'].get('output') == 'absolute_command'
    recorded = rule['closure'].get('finger_source') == 'recorded'
    if prediction.shape != (16, 21) or not np.isfinite(prediction).all():
        raise ObservationUnavailable('握り込みDP3の出力が不正です')
    base = solver.forward(start)[0]
    lower = min(live.ee_height(base[:3, 3], frame), rule['min_ee_height_m'])
    rows = np.tile(start, (17, 1))
    xyz = [base[:3, 3]]
    current = base
    for i, pred in enumerate(prediction, 1):
        u, v = pred[3:6], pred[6:9]
        normal = np.cross(u, v)
        if min(np.linalg.norm(u), np.linalg.norm(normal)) < .5:
            raise ObservationUnavailable('握り込みDP3の回転が不正です')
        u = u / np.linalg.norm(u)
        normal /= np.linalg.norm(normal)
        rotation = np.column_stack((u, np.cross(normal, u), normal))
        if absolute:
            # The service has already composed the residual with the last command.
            target = frame[0] + axes @ pred[:3]
            rot = axes @ rotation
        else:
            target = base[:3, 3] + axes @ pred[:3]
            rot = axes @ rotation @ axes.T @ base[:3, :3]
        # Discard unavailable downward motion before sharing the step budget with XY.
        target += axes[:, 2] * max(0., lower + .00015 - live.ee_height(target, frame))
        goal = live.bounded_goal(target, rot, current, rule)
        previous = rows[i-1]
        try:
            solved, _ = solver.solve(goal, previous, previous, 0, position_tolerance_m=.0001)
        except IKError:
            if not absolute:
                raise
            # Near full extension, prioritize the commanded translation in the
            # optimizer. Both position and rotation acceptance limits still apply.
            solved, _ = solver.solve(goal, previous, previous, 0, position_tolerance_m=.0001,
                                     rotation_weight=.005)
        rows[i, :7] = solved[:7]
        # With recorded fingers, keep the handoff angles until the 50 Hz path is joined.
        if not recorded:
            if absolute:
                rows[i, 7:19] = pred[9:]
            else:
                progress = smoothstep(np.asarray([i / 16.]))[0]
                rows[i, 7:19] = start[7:19] + pred[9:] + progress * (measured[7:19] - start[7:19])
        current = solver.forward(rows[i])[0]
        midpoint = solver.forward((rows[i]+previous)*.5)[0]
        if min(live.ee_height(p[:3, 3], frame) for p in (midpoint, current)) < lower-1e-6:
            raise GraspNotConverged('茶筅を握り込む途中で右EE高さが下限を下回ります')
        xyz.append(current[:3, 3])
    limits = config['utensil_feedback']
    clock = np.linspace(0., rule['closure']['duration_s'], 17)
    clock = limited_times(rows[:, :7], clock, limits['joint_speed_rad_s'])
    travel = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    clock = np.r_[0., np.cumsum(np.maximum(np.diff(clock), travel / limits['speed_m_s']))]
    return rows, clock, np.asarray(xyz)


def recorded_grip(rows, clock, path, stamps, indices, fingers=None):
    """Retain all recorded finger samples and arm waypoints on a shared clock."""
    end = indices[-1]
    recorded = stamps[:end+1] - stamps[0]
    if end < 1 or not np.isfinite(recorded).all() or not np.all(np.diff(recorded) > 0):
        raise ObservationUnavailable('茶筅の握り込み録画の時刻が不正です')
    # Slow the shorter trajectory to match the longer one, preserving arm speed limits.
    duration = max(recorded[-1], clock[-1])
    arm_times = np.round(clock * (duration / clock[-1]), 12)
    source_times = np.round(recorded * (duration / recorded[-1]), 12)
    times = np.union1d(arm_times, source_times)
    if fingers is not None:
        # Start at the actual handoff command, then replay every absolute target.
        finger_times = np.round(np.linspace(0., duration, len(fingers) + 1), 12)
        times = np.union1d(times, finger_times)
    grip = np.empty((len(times), path.shape[1]), dtype=float)
    for j in range(7):
        grip[:, j] = np.interp(times, arm_times, rows[:, j])
    if fingers is not None:
        # Replay the original teaching for the little, ring and middle fingers.
        for j in range(7, 13):
            grip[:, j] = np.interp(times, source_times, path[:end+1, j])
        for j, targets in enumerate(fingers[:, 6:].T, 13):
            grip[:, j] = np.interp(times, finger_times, np.r_[rows[0, j], targets])
    for j in range(7 if fingers is None else 19, path.shape[1]):
        grip[:, j] = np.interp(times, source_times, path[:end+1, j])
    grip[0] = rows[0]
    return grip, times, np.searchsorted(times, source_times[indices])


def join_lift(rows, clock, path, stamps, indices, end_frame, *, recorded_fingers=False, fingers=None):
    """Keep the final grip through the lift. Rejoin only the arm."""
    original = np.arange(len(path)) if indices is None else indices
    end = original[end_frame]
    if recorded_fingers:
        grip, times, grip_indices = recorded_grip(rows, clock, path, stamps, original[:end_frame+1], fingers)
    else:
        # Retain all learned knots and ceremony frame boundaries for Foxglove.
        frames = np.linspace(0, 1, end_frame + 1)
        knots = np.linspace(0, 1, len(rows))
        ticks = np.unique(np.round(np.r_[frames, knots], 12))
        times = np.interp(ticks, knots, clock)
        grip = np.stack([np.interp(ticks, knots, col) for col in rows.T], axis=1)
        grip[:, 19:] = np.stack([np.interp(ticks, frames, col)
                                 for col in path[original[:end_frame+1], 19:].T], axis=1)
        grip_indices = np.searchsorted(ticks, frames.round(12))
    tail = path[end:].copy()
    lift_time = stamps[end:] - stamps[end]
    if len(tail) > 1:
        decay = 1. - smoothstep(lift_time / lift_time[-1])
        tail[:, :7] += decay[:, None] * (grip[-1, :7] - tail[0, :7])
        tail[:, 7:19] = grip[-1, 7:19]
    idx = np.r_[grip_indices, original[end_frame+1:] - end + len(grip)-1]
    return np.vstack((grip, tail[1:])), np.r_[times, times[-1]+lift_time[1:]], idx


def play(job, config, motion, solver, anchor, frame, check, contact, end_frame, path, stamps, indices):
    """Use a fresh measured pair after the approach check, with the original reference cloud."""
    from .taught_replay import warn_grip_height
    rule = config['chasen_dp3']
    spec = rule['closure']
    recorded = spec.get('finger_source') == 'recorded'
    source = spec.get('finger_recording') if recorded else None
    fingers = finger_commands(source) if source is not None else None
    center, axes, floor, ref = frame
    after = max(int(check['observed_ns']), int(motion.last_receipt['sent_ns']))
    motion.check()
    shot = job.ask('observe-chasen-cloud', target='chasen', session_id=anchor['session_id'],
                   center=center.tolist(), after_ns=after)
    stamp = shot['monotonic_ns']
    def fresh():
        motion.check()
        if (shot['session_id'] != anchor['session_id'] or stamp <= after
                or not 0 <= monotonic_ns()-stamp <= config['cameras']['max_age_ms']*1e6):
            raise ObservationUnavailable('握り込みDP3のD435観測が古いか、セッションが変わりました')
    fresh()
    absolute = spec.get('output') == 'absolute_command'
    samples = []
    q = live.measured_at(job, stamp, samples=samples, causal=absolute)
    pose = solver.forward(q)[0]
    measured_height = live.ee_height(pose[:3, 3], frame)
    if 'left_shift_m' in check:
        check['after_left_measured_xyz_m'] = pose[:3, 3].tolist()
    else:
        distance = np.linalg.norm(pose[:3, 3]-check['target_xyz_m'])
        check["closure_warning"] = preview.residual_warning(motion, stamp, "茶筅の握り込み",
            ("位置差", distance*1000, check["position_tolerance_m"]*1000, "mm"))
    cloud, _, counts = observe(*crop(live.points(shot), center, axes, floor, pose), np.random.default_rng(42))
    if cloud is None or counts[1] < MIN_HAND_POINTS:
        raise ObservationUnavailable('握り込みDP3の直前に手の点群を見失いました')
    if check.get("closure_warning") or check.get("warning") or check.get("qwen_approved"):
        # Stay on the acknowledged arm command during an offset grasp.
        from . import taught_replay
        fresh()
        start = np.asarray(motion.last_receipt["command"], float)
        if live.ee_height(solver.forward(start)[0, :3, 3], frame) < rule["min_ee_height_m"]:
            raise GraspNotConverged("茶筅の握り込み前に右EE高さが不足しています")
        warn_grip_height(job, "chasen", live.ee_height(solver.forward(q)[0, :3, 3], frame),
                         rule["min_ee_height_m"], stamp)
        rows = np.stack((start, start))
        commands, times, knots = join_lift(rows, np.array([0., spec["duration_s"]]), path, stamps,
                                          indices, end_frame, recorded_fingers=True, fingers=fingers)
        taught_replay.hold_for_grip(commands, start, 0, int(knots[end_frame]))
        motion.check()
        motion.segment("taught_reference", commands, times, first_frame=contact, preview_indices=knots)
        check.update(finger_only=True, settled_ns=stamp)
        return
    warn_grip_height(job, "chasen", measured_height, live.closure_height(rule, "normal"), stamp)
    subject = '茶筅の握り込み（腕はDP3・指は教示再生）' if recorded else '茶筅の握り込み'
    if source is not None:
        subject = f"茶筅の握り込み（腕はDP3・親指・人差し指は{source['session']} 実演{source['episode']}・残り3指は元の教示）"
    log_recognition(job, 'chasen', 'dp3', 'dp3_started', 'AI補正中', subject=subject)
    try:
        start = np.asarray(motion.last_receipt['command'], float)
        pair = pack_pair(ref, cloud)
        inputs = {}
        if absolute:
            inputs = dict(measured_state=np.r_[object_pose(pose, center, axes), q[:19]].tolist(),
                          base_pose=object_pose(solver.forward(start)[0], center, axes).tolist())
        requested = monotonic_ns()
        resp = job.ask('predict-chasen-dp3', pair=pair, origin=center.tolist(), closure=True, **inputs)
        latency = (monotonic_ns()-requested)/1e6
        fresh()
        if resp.get('sha256') != spec['sha256']:
            raise ObservationUnavailable('茶筅の握り込みDP3の重みが一致しません')
        key = 'closure_command' if absolute else 'closure_delta'
        prediction = np.asarray(resp.get(key), float)
        rows, clock, xyz = plan(config, solver, frame, start, q, prediction)
        commands, times, knots = join_lift(rows, clock, path, stamps, indices, end_frame,
                                          recorded_fingers=recorded, fingers=fingers)
        end = int(knots[end_frame])
        if recorded:
            rows, clock = commands[:end+1], times[:end+1]
            xyz = np.stack([solver.forward(row)[0, :3, 3] for row in rows])
        info = dict(epoch=spec['epoch'], sha256=spec['sha256'], duration_s=float(clock[-1]),
                    observation_ns=stamp, hand_points=counts[1], inference_ms=latency,
                    measured_height_m=measured_height, finger_source='recorded' if recorded else 'dp3')
        if source is not None:
            info.update(finger_recording=source['session'], finger_episode=source['episode'],
                        middle_ring_pinky_recording=config['recorded_grasp']['library_bundle'],
                        finger_recording_sha256=source['sha256'])
        elif recorded:
            info['finger_recording'] = config['recorded_grasp']['library_bundle']
        if absolute:
            info.update(output=spec['output'], measured_ns=max(t for t, _ in samples))
            info['model_clipped_values' if recorded else 'clipped_values'] = resp['clipped_values']
            np.savez(step_dir(job)/'chasen-closure-input.npz', cloud=pair, origin=center, axes=axes, floor=floor,
                     state=inputs['measured_state'], base_command=np.r_[inputs['base_pose'], start[7:19]],
                     timestamp_ns=stamp, measured_ns=info['measured_ns'])
            trace = dict(closure_command=prediction.tolist(), raw_fingers_rad=resp['raw_fingers_rad'], **inputs)
        else:
            trace = dict(delta=prediction.tolist())
        write(step_dir(job)/'chasen-closure.json', dict(**info, **trace, xyz_m=xyz.tolist(),
              start_command=start.tolist(), measured=q.tolist(), commands=rows.tolist(), times=clock.tolist()))
        preview.prediction(job, 'right', xyz, stamp)
        fresh()
        motion.segment('chasen_dp3', commands[:end+1], times[:end+1], first_frame=contact,
                       preview_indices=knots[:end_frame+1])
        check['closure_dp3'] = info
    finally:
        log_recognition(job, 'chasen', 'dp3', 'dp3_ended', 'AI補正終了', subject=subject)
    if end+1 < len(commands):
        motion.segment('taught_reference', commands[end:], times[end:]-times[end], first_frame=contact+end_frame,
                       preview_indices=knots[end_frame:]-end)


def move_before_close(config, motion, solver, frame, check):
    """Finish any remaining grasp rotation smoothly during the left shift."""
    rule = config['chasen_dp3']
    edit = rule['before_close']
    delta = frame[1][:, 1] * edit['left_m']
    start = np.asarray(motion.last_receipt['command'], float)
    base = solver.forward(start)[0]
    lower = min(live.ee_height(base[:3, 3], frame), rule['min_ee_height_m'])
    target = live.grip_rotation(rule, frame[1], base[:3, :3])
    residual = Rotation.from_matrix(target @ base[:3, :3].T).as_rotvec()
    rows = np.tile(start, (41, 1))
    for i, fraction in enumerate(smoothstep(np.linspace(0., 1., len(rows)))[1:], 1):
        goal = base.copy()
        goal[:3, :3] = Rotation.from_rotvec(fraction * residual).as_matrix() @ base[:3, :3]
        goal[:3, 3] += fraction * delta
        prev = rows[i-1]
        solved, _ = solver.solve(goal, prev, prev, 0, position_tolerance_m=.0001)
        rows[i, :7] = solved[:7]
        for q in (rows[i], (rows[i]+prev)*.5):
            if live.ee_height(solver.forward(q)[0, :3, 3], frame) < lower-.00015:
                raise GraspNotConverged('茶筅の左移動中に右EE高さが下限を下回ります')
    times = limited_times(rows, np.linspace(0., edit['duration_s'], len(rows)),
                          config['utensil_feedback']['joint_speed_rad_s'])
    motion.segment('chasen_before_close_left', rows, times)
    return dict(check, left_shift_m=edit['left_m'], left_duration_s=float(times[-1]))
