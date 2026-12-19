"""Object-relative DP3 approaches. Switch at hand entry in the fixed initial object frame."""
import base64
import json
from pathlib import Path
from time import monotonic_ns
import numpy as np
from scipy.spatial.transform import Rotation

from kata.chasen_dp3 import BOWL_AXES, bowl_crop, crop, observe, object_frame, MIN_HAND_POINTS, pack_pair, utensil_crop
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import GRASP_NAMES, GraspConvergence
from kata.modules import log_recognition, step_dir, write
from . import preview, recovery


MIN_APPROACH_PREDICTIONS = 10


class ReplanWithIK(GraspNotConverged):
    """Reject one DP3 path without discarding a usable taught approach."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code_id = code


def points(shot):
    return np.frombuffer(base64.b64decode(shot.pop('points'), validate=True), '<f4').reshape(-1,3)


def measured_at(job, stamp, *, samples=None, causal=False):
    sample = job.ask('read-joints', history=True)
    history = sample['history'] + [(sample['stamp'], sample['joints'])]
    if causal:
        history = [row for row in history if row[0] <= stamp]
        if not history:
            raise ObservationUnavailable('握り込みDP3の深度時刻以前の関節実測がありません')
    t, q = min(history, key=lambda row: abs(row[0]-stamp))
    q = np.asarray(q, float)
    if abs(t-stamp) > 50_000_000 or q.shape != (38,) or not np.isfinite(q).all():
        raise ObservationUnavailable('物体座標系DP3の深度と関節実測の同期に失敗しました')
    if samples is not None:
        samples.extend((ts, row) for ts, row in history if ts <= t)
    return q


def stationary_window(gate, history, solver, hand, after):
    """Only count consecutive, distinct joint measurements after the DP3 switch."""
    result = None
    for stamp, row in history:
        if stamp <= after or (gate.last_ns is not None and stamp <= gate.last_ns):
            continue
        q = np.asarray(row, float)
        if q.shape != (38,) or not np.isfinite(q).all():
            raise ObservationUnavailable('静止判定の関節実測が不正です')
        pose = solver.forward(q)[hand]
        result = gate.update(stamp, pose[:3, 3], rotation=pose[:3, :3])
    return result


def initial(job, solver, after, name="chasen", *, config, motion=None):
    if name == "kettle":
        from kata.kettle_dp3 import HandleNotDetected
        return recovery.read_again(job, "Y01", "やかんの本体と取っ手",
                                   lambda cutoff: _initial(job, solver, max(after, cutoff), name, config),
                                   failures=(HandleNotDetected,), motion=motion)
    return _initial(job, solver, after, name, config)


def _initial(job, solver, after, name, config):
    from kata import taught

    anchor = taught.observe_tool(job, config, name, after)
    # DP3 uses the measured depth even when the replay uses a taught height.
    center = np.asarray(anchor.get("measured_xyz_m", anchor["xyz_m"]), dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ObservationUnavailable("DP3の対象中心が不正です")
    axes, floor = object_frame(center, anchor["quality"]["table_plane"])
    cutoff = max(after, anchor["monotonic_ns"], anchor.get("recheck", {}).get("monotonic_ns", 0))
    cloud = job.ask(f"observe-{name}-cloud", target=name, center=center.tolist(),
                    session_id=anchor["session_id"], after_ns=cutoff, initial_cloud=True)
    if cloud["session_id"] != anchor["session_id"] or cloud["monotonic_ns"] <= cutoff:
        raise ObservationUnavailable("DP3の初期点群の時刻またはD435セッションが不正です")
    pose = solver.forward(measured_at(job, cloud["monotonic_ns"]))[int(name=='kettle')]
    xyz = points(cloud)
    if name == 'kettle':
        from kata.kettle_dp3 import handle_frame, kettle_crop
        floor = handle_frame(xyz, center, axes)
        pts, mask = kettle_crop(xyz, center, axes, pose, *floor)
    elif name in ('chakin','caddy'):
        pts, mask, background = utensil_crop(xyz,center,axes,floor,pose,name)
        floor = (floor,background)
    else:
        pts, mask = crop(xyz, center, axes, floor, pose)
    ref, _, counts = observe(pts, mask, np.random.default_rng(42))
    if counts[0] < 470 or counts[1] >= MIN_HAND_POINTS:
        raise ObservationUnavailable('手が入る前の対象の点群を取得できません')
    return dict(anchor, cloud_monotonic_ns=cloud["monotonic_ns"]), (center, axes, floor, ref)


def grip_rotation(rule, axes, fallback):
    source = rule.get('closure', {}).get('finger_recording', {})
    if 'measured_start_rotation_6d' not in source:
        return fallback
    u, v = np.asarray(source['measured_start_rotation_6d'], float).reshape(2, 3)
    rotation = np.column_stack((u, v, np.cross(u, v)))
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError('Invalid recorded grasp orientation')
    return axes @ rotation


def training_poses(checksum, frame, hand):
    from kata import taught

    filename = ('chasenCatchReal-33.json', 'yakanCatchReal-0.json')[hand]
    asset = Path(__file__).resolve().parents[2]/'library/references'/filename
    data = json.loads(taught.checked(asset, checksum).read_bytes())
    center, axes = frame[:2]
    poses = np.tile(np.eye(4), (len(data['times']), 1, 1))
    poses[:,:3,3] = np.asarray(data['xyz']) @ axes.T + center
    poses[:,:3,:3] = axes @ np.asarray(data['rotation'])
    return data, poses


def training_path(rule, frame, solver, start, *, hand=0):
    from .bowl_placement import limit_palm_clock

    data, poses = training_poses(rule['training_reference_sha256'], frame, hand)
    times = np.asarray(data['times'])
    path = np.tile(np.asarray(start, float), (len(times), 1))
    base = 19*hand
    arm = slice(base, base+7)
    path[:,base:base+19] = data[('right','left')[hand]]
    for row, pose in zip(path, poses):
        row[arm] = solver.solve(pose, row, row, hand, position_tolerance_m=.0005)[0][arm]
    # Blend from the previous ceremony step before the recorded hand entry.
    u = np.clip(times/times[data['entry']], 0., 1.)
    path = start + (path-start)*(u*u*(3.-2.*u))[:,None]
    clock = limit_palm_clock(path, times, solver, hand, .10, .45)
    return path, clock, poses


def right_guide(local, frame, contact):
    xyz = np.asarray(local) @ frame[1].T + frame[0]
    phase = np.linspace(0., 1., len(xyz))
    xyz += (phase**2 * (3. - 2.*phase))[:, None] * (contact - xyz[-1])
    reference = np.tile(np.eye(4), (len(xyz), 1, 1))
    reference[:, :3, 3] = xyz
    return reference


def ensure_clearance(motion, solver, rows, frame, minimum, code):
    """Re-solve low right-arm samples before sending any part of the section."""
    repaired = False
    for i, row in enumerate(rows):
        goal = solver.forward(row)[0].copy()
        height = ee_height(goal[:3, 3], frame)
        if height < minimum:
            if i == 0:
                label = "茶巾への接近" if code == "F01" else "IK復帰"
                raise GraspNotConverged(f"{label}の開始位置が低いため右EE高さを維持できません")
            goal[:3, 3] += frame[1][:, 2] * (minimum + .002 - height)
            solved, _ = solver.solve(goal, row, rows[i-1], 0, position_tolerance_m=.0005)
            row[:7] = solved[:7]
            if ee_height(solver.forward(row)[0, :3, 3], frame) < minimum:
                raise GraspNotConverged("再計算しても右EE高さが不足しています")
            repaired = True
        if i and ee_height(solver.forward((rows[i-1] + row)*.5)[0, :3, 3], frame) < minimum-1e-6:
            raise GraspNotConverged("IK補間中に右EE高さが下限を下回ります")
    if repaired:
        recovery.warn(motion, code, "右手先が低いため、高さを補正してIKを解き直しました。")


def catchreal_reach(data, frame, solver, path, minimum, *, contact=None, motion=None):
    """Blend in Cartesian space from the last command to the measured CatchReal reach."""
    from scipy.spatial.transform import Slerp
    from .bowl_placement import limit_palm_clock

    center, axes = frame[:2]
    times = np.asarray(data['times'])
    # Only the entry buffer may play before hand detection. Keep the full
    # retargeted reach available for IK if the hand disappears after switching.
    cutoff = data['entry_s'] + .5
    reference = None
    if contact is not None:
        entry = np.searchsorted(times, data['entry_s'])
        local = np.array(data['xyz'])
        reference = right_guide(local[entry:], frame, contact)
        local[entry:] = (reference[:, :3, 3] - center) @ axes
        if minimum is not None:
            # Match the 2 mm IK reserve used by limit_descent.
            local[:, 2] = np.maximum(local[:, 2], minimum + .002 - ee_height(center, frame))
        data = dict(data, xyz=local)
    ticks = np.linspace(0., times[-1] if reference is not None else min(times[-1], cutoff), len(path))
    entry_stop = int(np.searchsorted(ticks, cutoff, side='right'))
    u = np.clip(ticks / data['entry_s'], 0., 1.)
    weight = u*u*(3.-2.*u)
    def sample(key):
        return np.column_stack([np.interp(ticks, times, col) for col in np.asarray(data[key]).T])

    rows = path.copy()
    start = solver.forward(rows[0])[0].copy()
    xyz = sample('xyz') @ axes.T + center
    xyz = start[:3, 3] + weight[:, None]*(xyz-start[:3, 3])
    recorded = Slerp(times, Rotation.from_matrix(axes @ np.asarray(data['rotation'])))(ticks)
    turn = (recorded * Rotation.from_matrix(start[:3, :3]).inv()).as_rotvec()
    rotations = Rotation.from_rotvec(weight[:, None]*turn).as_matrix() @ start[:3, :3]
    rows[:, 7:19] = rows[0, 7:19] + weight[:, None]*(sample('fingers')-rows[0, 7:19])
    for i in range(1, len(rows)):
        goal = np.eye(4)
        goal[:3, 3], goal[:3, :3] = xyz[i], rotations[i]
        prev = rows[i-1]
        rows[i, :7] = solver.solve(goal, prev, prev, 0, position_tolerance_m=.0005)[0][:7]
    if minimum is not None:
        ensure_clearance(motion, solver, rows, frame, minimum, "F01")
    return rows, limit_palm_clock(rows, ticks, solver, 0, .10, .45), entry_stop, reference


def smooth_caddy_entry(path, stamps):
    """Ease the fitted right arm from the held chasen pose into the moving recording."""
    rows = path.copy()
    elapsed = np.asarray(stamps) - stamps[0]
    duration = min(2., elapsed[-1])
    if duration > 0:
        prefix = elapsed < duration
        u = elapsed[prefix, None] / duration
        # Zero first and second weight derivatives at both ends of the join.
        weight = u**3 * (10. - 15.*u + 6.*u**2)
        rows[prefix, :7] = path[0, :7] + weight * (path[prefix, :7] - path[0, :7])
    return rows


def guided_right_reach(job, config, motion, solver, anchor, frame, path, stamps, first, indices, contact, name):
    """Map a training reach to the detected object and the existing grasp handoff."""
    from kata import taught
    from . import catchreal_fingers
    rule = config[name+'_dp3']
    source = rule.get('finger_recording', {})
    entry_stop = reference = None
    if 'approach_sha256' in source:
        reach = catchreal_fingers.approach_recording(source)
        path, stamps, entry_stop, reference = catchreal_reach(
            reach, frame, solver, path, rule.get('min_ee_height_m'),
            contact=None if rule.get('endpoint_only') else contact, motion=motion)
    elif name == 'caddy':
        path = smooth_caddy_entry(path, stamps)
    if name == 'chakin' and source and 'wrist_sha256' not in source:
        catchreal_fingers.curl_chakin(source, path, stamps)
    if rule.get('endpoint_only'):
        # The learned endpoint occurs partway through the recorded pinch.
        reference = solver.forward(path[-1])[:1].copy()
        if 'wrist_sha256' in source:
            offsets, rotations, _ = catchreal_fingers.wrist(source, frame)
            reference[0, :3, :3] = rotations[0]
            config = {**config, name+'_dp3': dict(rule, pinch_start_m=offsets[0])}
        reference[0, :3, 3] = contact
        return approach(job, config, motion, solver, anchor, frame, path, stamps, first, indices,
                        contact, rule['closure_tolerance_m'], name=name, reference=reference)
    if reference is None:
        asset = Path(__file__).resolve().parents[2]/'library/references'/f'{name}-dp3-guide.json'
        data = json.loads(taught.checked(asset,rule['guidance_sha256']).read_bytes())
        if data['target'] != name or data['session'] != rule['session']:
            raise ValueError('DP3の参照実演が対象と一致しません')
        reference = right_guide(data['xyz'], frame, contact)
    return approach(job, config, motion, solver, anchor, frame, path, stamps, first, indices, contact,
                    rule['closure_tolerance_m'], name=name, reference=reference, entry_stop=entry_stop)


def guided_action(action, rule, current, poses, center, axes, *, pregrasp=False):
    # Follow the local approach direction even if the policy repeats a stationary target.
    xyz = poses[:,:3,3]
    difference = xyz-current[:3,3]
    if 'min_ee_height_m' in rule:
        # The enforced table offset must not pin progress to an earlier, higher knot.
        difference = difference @ axes[:,:2]
    nearest = np.argmin(np.linalg.norm(difference, axis=1))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    index = min(len(xyz)-1, np.searchsorted(arc, arc[nearest]+.015))
    guided = action.copy()
    row = guided[rule['lookahead']-1]
    nominal = axes.T @ (xyz[index]-center)
    residual = row[:3]-nominal
    # The weighted model predicts the last open pose even at the final guide knot.
    radius = .008 if pregrasp else min(.008, .5*(arc[-1]-arc[index]))
    row[:3] = nominal + residual*min(1., radius/max(np.linalg.norm(residual), 1e-9))
    return guided, int(index)


def cup_state(pose, center):
    return (BOWL_AXES.T @ (pose[:3, 3] - center)).tolist()


def cup_endpoint(response, rule, center):
    row = np.asarray(response.get("action"), float)
    if (response.get("sha256") != rule["sha256"] or row.shape != (9,)
            or not np.isfinite(row).all()):
        raise ObservationUnavailable("茶碗DP3の重みまたは出力が不正です")
    u = row[3:6]
    w = np.cross(u, row[6:9])
    if min(np.linalg.norm(u), np.linalg.norm(w)) < .5:
        raise ObservationUnavailable("茶碗DP3の回転が不正です")
    u, w = u / np.linalg.norm(u), w / np.linalg.norm(w)
    return center + BOWL_AXES @ row[:3], BOWL_AXES @ np.column_stack((u, np.cross(w, u), w))


# A stationary palm may finish a near miss without further tracking.
CUP_STILL_RADIUS = .015
CUP_STILL_SPREAD = .0015


def cup_speed(remaining, entry, rule, slow, *, brake_start=.090):
    # Finish braking at 15 mm independently of the tighter closure tolerance.
    near = .015
    phase = np.clip((remaining-near)/(brake_start-near), 0., 1.)
    peak = np.clip(entry, slow, rule["approach_speed_m_s"])
    return float(slow + (peak-slow)*phase**2*(3-2*phase))


def cup_waypoint(reference, contact, rotation, pose, current, rule, trace):
    # Retarget the end of the taught approach, preserving the entry path.
    xyz = reference[:, :3, 3]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    weight = np.clip(1 - (arc[-1] - arc) / rule['max_prediction_gap_m'], 0, 1)
    guide = xyz + (weight**2 * (3 - 2*weight))[:, None] * (contact - xyz[-1])
    nearest = np.argmin(np.linalg.norm(guide - current[:3, 3], axis=1))
    index = min(len(guide)-1, np.searchsorted(arc, arc[nearest] + max(.015, 1.5*rule["max_step_m"])))
    trace.update(reference_index=int(index), guided_xyz_m=guide[index].tolist())
    bounded_goal(guide[index], rotation, pose, rule)
    return bounded_goal(guide[index], rotation, current, rule, trace)


def waypoint(action, center, axes, current, rule, *, diagnostics=None):
    if action.shape != (16,21) or not np.isfinite(action).all():
        raise ObservationUnavailable('物体座標系DP3の軌道が不正です')
    row = action[rule['lookahead']-1]
    u, v = row[3:6], row[6:9]
    w = np.cross(u,v)
    if min(np.linalg.norm(u),np.linalg.norm(w)) < .5:
        raise ObservationUnavailable('物体座標系DP3の回転が不正です')
    u = u/np.linalg.norm(u)
    w = w/np.linalg.norm(w)
    target = axes @ np.column_stack((u,np.cross(w,u),w))
    return bounded_goal(center + axes @ row[:3], target, current, rule, diagnostics)


def bounded_goal(xyz, target, current, rule, diagnostics=None):
    rot = Rotation.from_matrix(target @ current[:3,:3].T).as_rotvec()
    delta = xyz - current[:3,3]
    dist = np.linalg.norm(delta)
    angle = np.linalg.norm(rot)
    if not np.isfinite([dist, angle]).all():
        raise ObservationUnavailable('物体座標系DP3の予測位置または姿勢が不正です')
    if diagnostics is not None:
        diagnostics.update(prediction_gap_m=float(dist), prediction_angle_rad=float(angle))
    if rule.get('stop_on_prediction_gap', True) and (
            dist > rule['max_prediction_gap_m'] or angle > rule['max_prediction_angle_rad']):
        raise ReplanWithIK("D10", '物体座標系DP3の予測が現在のEE姿勢から離れ過ぎています')
    goal = current.copy()
    goal[:3,3] += delta * min(1.,rule['max_step_m']/max(dist,1e-9))
    goal[:3,:3] = Rotation.from_rotvec(rot*min(1.,rule['max_rotation_rad']/max(angle,1e-9))).as_matrix() @ current[:3,:3]
    return goal


def ee_height(xyz, frame):
    center, axes, floor, _ = frame
    if isinstance(floor, tuple):  # Utensil crops also retain the background cloud.
        floor, _ = floor
    height = float((np.asarray(xyz)-center) @ axes[:,2] - floor)
    if not np.isfinite(height):
        raise ObservationUnavailable('卓上面からのEE高さが不正です')
    return height


def closure_height(rule, reason):
    minimum = rule.get('min_ee_height_m')
    if minimum is not None:
        minimum -= rule.get('measured_height_allowance_m', 0.)
    if minimum is not None and reason == 'stationary':
        minimum -= rule.get('stationary_height_allowance_m', 0.)
    return minimum


def limit_descent(goal, current, measured_height, frame, rule):
    """Preserve tangential travel within the existing per-update translation budget."""
    normal = frame[1][:,2]
    height = ee_height(current[:3,3], frame)
    minimum = rule['min_ee_height_m']
    # Reserve 2 mm for tracking and IK. If already low, recover in bounded steps.
    required = minimum + .002 + np.clip(height-measured_height, 0., .008)
    step = rule['max_step_m']
    delta = goal[:3,3]-current[:3,3]
    vertical = float(delta @ normal)
    rise = min(step, max(vertical, required-height))
    lateral = delta - normal*vertical
    budget = np.sqrt(max(0., step**2-rise**2))
    goal[:3,3] = current[:3,3] + normal*rise + lateral*min(1.,budget/max(np.linalg.norm(lateral),1e-12))
    return min(required, height+step)


def hand_retries(motion, rule):
    """Hold position and leave time for a new depth frame between attempts."""
    for retry in range(1, 4):
        motion.stop.wait(1 / rule["replan_hz"])
        motion.check()
        yield retry


def recent_spread(window, point):
    window.append(np.asarray(point, float).copy())
    del window[:-3]
    return max(float(np.linalg.norm(a-b)) for a in window for b in window)


def prediction_ready(window, point, limit, row):
    spread = recent_spread(window, point)
    row.update(prediction_count=len(window), prediction_spread_m=spread)
    return len(window) == 3 and spread <= limit


def command_remaining(sent, contact, frame, minimum, measured_height):
    delta = contact - sent[:3, 3]
    if minimum is not None:
        # Match limit_descent when the table clamp raises the learned endpoint.
        normal = frame[1][:, 2]
        height = ee_height(sent[:3, 3], frame)
        required = minimum + .002 + np.clip(height-measured_height, 0., .008)
        delta = delta + normal * max(0., required-height-delta @ normal)
    return float(np.linalg.norm(delta))


def stationary_feedback(config, motion, solver, hand, name, goal, *, after=0):
    """Drain the last command first, then require a completely new measured window."""
    from .kettle_return import fresh_feedback, settle_settings
    rule = config[name.replace("-", "_") + "_dp3"]
    control = dict(config["grasp_control"], settled_spread_m=CUP_STILL_SPREAD)
    control.update(rule.get("stationary_closure", {}))
    tolerance = rule.get("closure_tolerance_m", control["settled_radius_m"])
    execution = config["execution"]
    gate = GraspConvergence(control, None, execution["command_hz"])
    sent = solver.forward(np.asarray(motion.last_receipt["command"]))[hand, :3, 3]
    boundary = max(after, motion.last_receipt["sent_ns"])
    for q, stamp in fresh_feedback(motion, settle_settings(motion, execution), after=boundary):
        pose = solver.forward(q)[hand]
        xyz = pose[:3, 3]
        still = gate.update(stamp, xyz, rotation=pose[:3, :3])["converged"]
        error = float(np.linalg.norm(xyz-goal))
        preview.convergence(motion, stamp, error, tolerance, final=still, metric="把持目標誤差")
        if still:
            motion.check()
            warning = preview.residual_warning(motion, stamp, GRASP_NAMES.get(name, "茶碗") + "把持",
                ("指令との差", np.linalg.norm(xyz-sent)*1000, tolerance*1000, "mm"),
                ("把持目標との差", error*1000, tolerance*1000, "mm"))
            if warning:
                motion.hold_grip_ns = stamp
            return q, stamp
    raise GraspNotConverged("指令送信後に掌の静止を確認できませんでした")


def approach(job, config, motion, solver, anchor, frame, path, stamps, first, indices, contact, tolerance, name='chasen', reference=None, entry_stop=None):
    center, axes, floor, ref = frame
    rule = config[name.replace('-', '_')+'_dp3']
    # Bowl XYZ is projected onto the taught path before IK. Check distance
    # on that target against both measured and commanded poses, not the raw XYZ.
    guided_bowl = name in ('right-cup', 'left-cup') and reference is not None
    live = job.get("mode") == "live"
    live_caddy = name == "caddy" and live
    cup = guided_bowl and rule.get("table_xy") == "cup_pose"
    raw_rule = dict(rule, max_prediction_gap_m=np.inf) if guided_bowl else rule
    hand = int(name in ('kettle', 'left-cup'))
    side = ('right','left')[hand]
    minimum = rule.get('min_ee_height_m')
    sphere_center = center
    if name == "kettle":
        from kata.kettle_dp3 import kettle_crop
        sphere_center = center + axes @ floor[0]
    limits = config['utensil_feedback']
    interval_ns = round(1e9 / rule['replan_hz'])
    if interval_ns < 100_000_000:
        raise ValueError('物体座標系DP3の再推論周期が短すぎます')
    rng = np.random.default_rng(43)
    trace = []
    artifact = step_dir(job)/f'{name}-dp3.json'
    last = anchor.get('cloud_monotonic_ns', anchor['monotonic_ns'])
    max_age_ns = round(config['cameras']['max_age_ms'] * 1e6)
    live_cup = cup and job.get("mode") == "live"

    def fresh(stage=None):
        age = monotonic_ns() - last
        if 0 <= age <= max_age_ns:
            return True
        # Only a late, otherwise valid live bowl approach can be re-observed.
        if live_cup and stage and age > max_age_ns:
            trace[-1].setdefault("expired_at", stage)
            trace[-1]["age_ms"] = age / 1e6
            return False
        raise ObservationUnavailable('物体座標系DP3の観測期限を超えました')

    entry_points = rule['entry_hand_points'] if guided_bowl else MIN_HAND_POINTS
    entry_frames = rule['entry_consecutive_frames'] if guided_bowl else 1
    if live_caddy:
        entry_points = rule.get("entry_hand_points", 64)
        entry_frames = rule.get("entry_consecutive_frames", 2)
    streak = 0

    def capture(samples=None, *, entering=False):
        nonlocal last, streak
        motion.check()
        shot = job.ask(f'observe-{name}-cloud', target=name, session_id=anchor['session_id'],
                       center=sphere_center.tolist(), after_ns=last)
        if shot['session_id'] != anchor['session_id'] or shot['monotonic_ns'] <= last:
            raise ObservationUnavailable('物体座標系DP3のD435セッションまたは時刻が不正です')
        last = shot['monotonic_ns']
        q = measured_at(job,last,samples=samples)
        joints_ns = monotonic_ns()
        pose = solver.forward(q)[hand]
        xyz = points(shot)
        if name.endswith("-cup"):
            background = ref if name == "left-cup" and not entering else None
            pts, mask = bowl_crop(xyz, center, pose, left_background=background)
        elif name == "kettle":
            pts, mask = kettle_crop(xyz,center,axes,pose,*floor)
        elif name in ('chakin','caddy'):
            pts, mask, _ = utensil_crop(xyz,center,axes,floor[0],pose,name,floor[1])
        else:
            pts, mask = crop(xyz,center,axes,floor,pose)
        cloud, sampled_mask, counts = observe(pts,mask,rng)
        fresh()
        trace.append(dict(ns=last,hand_points=counts[1],object_points=counts[0]))
        if guided_bowl:
            trace[-1].update(joints_ns=joints_ns, sampled_ns=monotonic_ns())
            if entering:
                streak = streak + 1 if counts[1] >= entry_points else 0
                trace[-1]['entry_streak'] = streak
            preview.bowl_cloud(artifact.parent, side, last, cloud, sampled_mask, center, axes,
                               counts[1], entry_points, streak, entry_frames, entering)
            trace[-1]["preview_ns"] = monotonic_ns()
        return cloud, counts[1], pose, q

    flowing = cup and "approach_speed_m_s" in rule
    prefetched = None
    entry_speed = None

    def predict_cup(cloud, pose):
        state = cup_state(pose, center)
        pair = pack_pair(ref, cloud)
        if not fresh("before_prediction"):
            return None
        requested = monotonic_ns()
        timing = {}
        trace[-1].update(request_ns=requested, dialog_ns=timing)
        response = job.ask(f'predict-{name}-dp3', pair=pair, origin=center.tolist(),
                           measured_state=state, deadline_ns=last + max_age_ns, _timing=timing)
        received = monotonic_ns()
        trace[-1].update(response_ns=received, inference_ms=(received-requested)/1e6)
        motion.check()
        if not fresh("before_dispatch" if response.get("expired") else "after_prediction"):
            return None
        endpoint, rotation = cup_endpoint(response, rule, center)
        angle = Rotation.from_matrix(rotation @ pose[:3,:3].T).magnitude()
        trace[-1].update(measured_state=state, endpoint_xyz_m=endpoint.tolist(),
                         endpoint_rotation=rotation.tolist(), angle_rad=float(angle),
                         epoch=rule['epoch'], checkpoint_sha256=rule['sha256'])
        return endpoint, rotation, angle, requested

    def entered():
        nonlocal prefetched, streak
        _, count, pose, _ = capture(entering=True)
        if live_caddy or 'pinch_start_m' in rule:
            streak = streak + 1 if count >= entry_points else 0
            trace[-1]['entry_streak'] = streak
            return streak >= (entry_frames if live_caddy else 2)
        if guided_bowl:
            if streak < entry_frames:
                return False
            if flowing:
                # Keep playing only the open-hand approach while obtaining
                # the first feedback frame. Recheck visibility with the policy
                # crop (including left background removal) before inference.
                trace[-1]['switch'] = True
                sample = capture()
                cloud, count, pose, _ = sample
                prediction = None
                if cloud is not None and count >= MIN_HAND_POINTS:
                    prediction = predict_cup(cloud, pose)
                    trace[-1]['inference_during_replay'] = prediction is not None
                prefetched = sample, prediction
            return True
        return count >= MIN_HAND_POINTS and (name != "kettle" or
            np.linalg.norm(pose[:3,3]-sphere_center) <= rule['entry_ee_radius_m'])

    def ready_to_resume():
        nonlocal streak
        # Use the inference crop (including left-bowl background removal).
        # No inference or queued prediction while IK still owns the arm.
        cloud, count, pose, _ = capture()
        visible = cloud is not None and count >= entry_points
        if name == "kettle":
            visible = visible and np.linalg.norm(pose[:3,3]-sphere_center) <= rule["entry_ee_radius_m"]
        streak = streak + 1 if visible else 0
        trace[-1].update(ik_replay=True, entry_streak=streak)
        return streak >= max(2, entry_frames)

    label = name+'_training_reference' if 'training_reference_sha256' in rule and reference is not None else 'taught_reference'
    if 'approach_sha256' in rule.get('finger_recording', {}):
        label = name + '_training_reference'
    if entry_stop is not None and indices is not None:
        indices = np.asarray(indices)[np.asarray(indices) < entry_stop]
    hit = motion.segment(label, path[:entry_stop], stamps[:entry_stop], first_frame=first,
                         preview_indices=indices, until=entered)
    if hit is None and guided_bowl and (not trace or trace[-1]["object_points"] < MIN_HAND_POINTS):
        # The open-hand reference has finished. Recheck in place, never replay it.
        peak = max((row['hand_points'] for row in trace), default=0)
        missing = GraspNotConverged(
            f'茶碗の半径10 cm内で手を{entry_points}点以上、{entry_frames}回連続で確認できませんでした（最大{peak}点）')
        last = max(last, recovery.recheck(job, "B04", "茶碗と手の進入", missing, motion))
        streak = 0
        for _ in range(entry_frames):
            capture(entering=True)
        if trace[-1]["object_points"] < MIN_HAND_POINTS:
            raise missing
        if streak >= entry_frames:
            hit = (stamps[-1], motion.last_command)
            entry_speed = 0.
    if hit is None:
        if ((guided_bowl or (live_caddy and entry_stop is None)) and trace
                and trace[-1]["object_points"] >= MIN_HAND_POINTS):
            # The uninterrupted IK reference has already reached contact.
            if guided_bowl:
                log_bowl_fallback(job, name)
            trace[-1]["fallback"] = "ik"
            write(artifact, trace)
            return "ik"
        write(artifact,trace)
        raise GraspNotConverged('対象領域の半径10 cm以内に手が入らないため握りを停止しました')
    if prefetched is None:
        trace[-1]['switch'] = True
        write(artifact,trace)
    # Robot I/O interpolates independently at 50 Hz. Keep exactly one waypoint
    # in flight while acquiring and decoding the next observation.
    active = None
    endpoint_command = None

    def finish_active(*, cut=True):
        nonlocal active
        if active is not None:
            receipt = motion.waypoint_receipt(active, cut=cut)
            motion.last_receipt = receipt
            motion.last_command = np.asarray(receipt['command'], float)
            active = None

    def rejoin(*, until=None):
        # Use the retargeted command path. The DP guide can have a different
        # length, and a rejected prediction must never become the new goal.
        begin = 0 if guided_bowl else max(0, np.searchsorted(stamps, hit[0], side="right") - 1)
        poses = reference if guided_bowl else np.stack([solver.forward(row)[hand] for row in path[begin:]])
        clearance = (frame, minimum) if minimum is not None else None
        return resume_ik(motion, solver, np.asarray(path), np.asarray(stamps), poses, config, hand,
                         name.replace("-", "_") + "_ik_fallback", begin, clearance=clearance, until=until)

    direct = rule.get('endpoint_only', False)
    handoff = rule.get("stationary_handoff", False) and job.get("mode") == "live"
    control = dict(config["grasp_control"], settled_spread_m=CUP_STILL_SPREAD)
    control.update(rule.get("stationary_closure", {}))
    gate = GraspConvergence(control, contact, config["execution"]["command_hz"])
    if direct:
        if name not in ('chasen', 'chakin', 'caddy') or reference is None:
            raise ValueError('Missing utensil endpoint reference')
        target_rotation = grip_rotation(rule, axes, reference[-1,:3,:3])
        nominal = contact.copy()
        left_m = float(rule.get('endpoint_left_m', 0.))
        if not np.isfinite(left_m):
            raise ValueError('Invalid chasen endpoint offset')
    pregrasp = False
    correcting = False
    subject = {"right-cup": "茶碗（右）", "left-cup": "茶碗（左）", "kettle": "やかん", "chakin": "茶巾", "chasen": "茶筅", "caddy": "棗"}[name]
    switched = monotonic_ns()
    predictions = []
    contact_errors = []
    due = switched
    expiry_retries = 0
    warned_period = False
    reset_window = True

    def reacquire_cup():
        nonlocal expiry_retries, reset_window, last, due, gate, entry_speed, endpoint_command
        # Hold the actual cut command. Never include the pause in a stillness
        # window, blend across the gap, or reuse a queued observation.
        finish_active()
        motion.check()
        if expiry_retries:
            error = ObservationUnavailable('茶碗DP3の再観測でも観測期限を超えました')
            if expiry_retries >= 2:
                raise error
            recovery.recheck(job, "B05", "茶碗接近中の新しい点群", error, motion)
        expiry_retries += 1
        endpoint_command = None
        predictions.clear()
        contact_errors.clear()
        gate = GraspConvergence(control, contact, config["execution"]["command_hz"])
        reset_window = True
        entry_speed = 0.
        last = due = monotonic_ns()
        trace[-1]["reacquire_after_ns"] = last
        write(artifact, trace)

    try:
        tick = 0
        reentries = 0
        while tick < rule['max_updates']:
            motion.stop.wait(max(0., (due - monotonic_ns()) / 1e9))
            motion.check()
            started = monotonic_ns()
            # Missed cycles never queue extra requests.
            due = started + interval_ns
            history = []
            cached, prefetched = prefetched, None
            if cached:
                (cloud, count, pose, measured), prediction = cached
                if not fresh("after_replay_cut"):
                    reacquire_cup()
                    continue
                if prediction is not None:
                    due = prediction[3] + interval_ns
            else:
                cloud, count, pose, measured = capture(history)
            if (guided_bowl or live_caddy) and (cloud is None or count < MIN_HAND_POINTS):
                # Stop interpolation before reacquiring. Never reuse an old cloud or prediction.
                finish_active()
                predictions.clear()
                if live_caddy:
                    contact_errors.clear()
                    endpoint_command = None
                    gate = GraspConvergence(control, contact, config["execution"]["command_hz"])
                    reset_window = True
                    last = max(last, monotonic_ns())
                trace[-1]['hand_missing'] = True
                for retry in hand_retries(motion, rule):
                    history = []
                    started = monotonic_ns()
                    due = started + interval_ns
                    cloud, count, pose, measured = capture(history)
                    trace[-1]['hand_retry'] = retry
                    if cloud is not None and count >= MIN_HAND_POINTS:
                        break
                    trace[-1]['hand_missing'] = True
                if (guided_bowl and (cloud is None or count < MIN_HAND_POINTS)
                        and trace[-1]["object_points"] < MIN_HAND_POINTS):
                    error = ObservationUnavailable(f"{subject}の接近中に手と対象の点群を見失いました")
                    last = max(last, recovery.recheck(job, "B06", "接近中の茶碗と手の点群", error, motion))
                    history = []
                    entry_speed = 0.
                    contact_errors.clear()
                    gate = GraspConvergence(control, contact, config["execution"]["command_hz"])
                    reset_window = True
                    endpoint_command = None
                    started = monotonic_ns()
                    due = started + interval_ns
                    cloud, count, pose, measured = capture(history)
                    trace[-1]["qwen_recheck"] = "B06"
                    if trace[-1]["object_points"] < MIN_HAND_POINTS:
                        raise error
            if cloud is None or count < MIN_HAND_POINTS:
                finish_active()
                if trace[-1]["object_points"] < MIN_HAND_POINTS:
                    raise ObservationUnavailable(f"{subject}の接近中に手と対象の点群を見失いました")
                trace[-1].update(hand_missing=True, fallback="ik")
                if correcting:
                    log_recognition(job, name, "dp3", "dp3_ended", "AI補正終了", subject=subject)
                    correcting = False
                if guided_bowl:
                    log_bowl_fallback(job, name)
                else:
                    log_recognition(job, name, "dp3", "ik_fallback",
                                    f"{subject}：手の点群が不足したためIK再生に戻ります")
                # A cut before the first prediction does not advance tick.
                monitor = live and reentries < rule["max_updates"]
                streak = 0
                last = max(last, monotonic_ns())
                resumed = rejoin(until=ready_to_resume if monitor else None)
                if not monitor or resumed is None:
                    return "ik"
                reentries += 1
                trace[-1].update(switch=True, reentry=reentries)
                write(artifact, trace)
                predictions.clear()
                contact_errors.clear()
                endpoint_command = None
                entry_speed = 0.
                gate = GraspConvergence(control, contact, config["execution"]["command_hz"])
                reset_window = True
                last = due = max(last, monotonic_ns())
                continue
            if direct:
                requested = monotonic_ns()
                response = job.ask(f'predict-{name}-dp3', pair=pack_pair(ref, cloud),
                                   origin=center.tolist())
                received = monotonic_ns()
                motion.check()
                fresh()
                xyz = np.asarray(response.get('endpoint_xyz_m'), float)
                if (response['sha256'] != rule['sha256'] or xyz.shape != (3,)
                        or not np.isfinite(xyz).all()):
                    raise ObservationUnavailable(f'{subject}の握り開始位置の予測が不正です')
                # Offset each fresh prediction once in the initial object frame.
                # Closure already starts from the last approach command.
                corrected = xyz + np.array([0., left_m, 0.])
                endpoint = center + axes @ corrected + rule.get("pinch_start_m", 0.)
                gap = float(np.linalg.norm(endpoint - nominal))
                trace[-1].update(endpoint_xyz_m=xyz.tolist(), reference_world_m=nominal.tolist(),
                                 endpoint_world_m=endpoint.tolist(), reference_distance_m=gap)
                # Only the chasen endpoint is constrained by the ceremony reference.
                if name == 'chasen' and gap > rule.get('max_endpoint_reference_distance_m', gate.radius):
                    raise GraspNotConverged(f'{subject}の予測把持点が参照位置から離れ過ぎています')
                # The caller rechecks this same goal before closing the fingers.
                contact[:] = endpoint
                gate.target = tuple(endpoint)
                trace[-1].update(corrected_endpoint_xyz_m=corrected.tolist(),
                    endpoint_left_m=left_m, epoch=rule['epoch'],
                    checkpoint_sha256=response['sha256'], table_xy_m=response['table_xy_m'],
                    origin_m=center.tolist(), request_ns=requested, response_ns=received,
                    inference_ms=(received-requested)/1e6)
                preview.prediction(job, side, np.stack((pose[:3,3], endpoint)), last)
            if cup:
                if not cached or prediction is None:
                    prediction = predict_cup(cloud, pose)
                if prediction is None:
                    reacquire_cup()
                    continue
                endpoint, target_rotation, angle, _ = prediction
                # Prefetch may run while the reference segment is still in flight.
                # Decide on recovery only after its cut receipt is available.
                if np.linalg.norm(endpoint-reference[-1,:3,3]) > rule['max_prediction_gap_m']:
                    raise ReplanWithIK("B07", '茶碗DP3の終点が参照把持点から離れ過ぎています')
                if angle > rule['max_prediction_angle_rad']:
                    raise ReplanWithIK("B08", '茶碗DP3の予測姿勢が現在のEEから離れ過ぎています')
                contact[:] = endpoint
                if not flowing:
                    preview.prediction(job, side, np.stack((pose[:3,3], endpoint)), last)
            error = np.linalg.norm(pose[:3,3]-contact)
            if name == "chakin":
                preview.convergence(motion, last, error, tolerance, metric="把持目標誤差")
            contact_errors.append(float(error))
            trace[-1].update(cycle_ns=started, contact_error_m=float(error))
            if minimum is not None:
                measured_height = ee_height(pose[:3,3], frame)
                trace[-1]['measured_height_m'] = measured_height
            if "pinch_start_m" in rule:
                trace[-1]["wrist_error_rad"] = float(Rotation.from_matrix(target_rotation @ pose[:3,:3].T).magnitude())
            # During replanning, a quiet arm ends tracking even if the model keeps
            # requesting the same unreachable displacement. All callers verify a
            # second full window *after* the final I/O receipt before closing.
            check = stationary_window(gate, history, solver, hand, switched) if active is not None else None
            still = bool(check and check["converged"])
            if check:
                trace[-1]["stationary_dwell_ns"] = check["dwell_ns"]
            # A nominal endpoint may end planning only when the path clears the table.
            above_table = minimum is None or measured_height >= closure_height(rule, "normal")
            planned_end = above_table and error <= tolerance and (not cup or angle <= rule["closure_rotation_rad"])
            # Endpoint and cup policies already produced this cycle's prediction.
            # Trajectory policies predict below, after the normal arrival check.
            ready_to_finish = tick + int(direct or cup) >= MIN_APPROACH_PREDICTIONS
            if not handoff and ready_to_finish and (still or planned_end):
                finish_active(cut=False)
                motion.check()
                if flowing:
                    motion.cup_stationary = still
                    if hand == 0 or still:
                        motion.cup_arrival = (last, target_rotation.copy(), trace[-1]['hand_points'])
                    preview.prediction(job, side, np.stack((pose[:3,3], endpoint)), last)
                if still:
                    trace[-1].update(closure_reason="stationary", handoff="stationary")
                    return "stationary"
                return

            if not direct and not cup:
                # Latch at the first measured entry so tracking noise cannot swap models back.
                if "pregrasp" in rule and error <= rule["pregrasp"]["switch_radius_m"]:
                    pregrasp = True
                policy = rule["pregrasp"] if pregrasp else rule
                requested = monotonic_ns()
                args = {"pair": pack_pair(ref, cloud)}
                if pregrasp:
                    args["pregrasp"] = True
                if "table_xy" in rule:
                    args["origin"] = center.tolist()
                if policy.get("table_xy") == "ee_xyz":
                    args["measured_state"] = ((pose[:3, 3] - center) @ axes).tolist()
                    trace[-1]["measured_state"] = args["measured_state"]
                response = job.ask(f'predict-{name}-dp3', **args)
                received = monotonic_ns()
                motion.check()
                fresh()
                if response['sha256'] != policy['sha256']:
                    raise ObservationUnavailable('物体座標系DP3の重みが一致しません')
                if "table_xy" in rule:
                    trace[-1].update(table_xy_m=response["table_xy_m"], origin_m=args["origin"])
                action = np.asarray(response['action'],float)
                # Log the raw prediction error before guidance and per-step limiting.
                waypoint(action,center,axes,pose,raw_rule,diagnostics=trace[-1])
                trace[-1].update(epoch=policy['epoch'], pregrasp=pregrasp, checkpoint_sha256=policy['sha256'],
                                 request_ns=requested, response_ns=received,
                                 inference_ms=(received-requested)/1e6, action=action.tolist())
            if handoff:
                # Cloth predicts a trajectory. Compare the same raw lookahead before guidance.
                point = contact if cup or direct else center + axes @ action[rule["lookahead"]-1, :3]
                ready = prediction_ready(predictions, point, config["grasp_control"]["prediction_translation_m"], trace[-1])
                if active is not None:
                    planned = solver.forward(endpoint_command)[hand]
                    feedback = max(minimum, measured_height) if minimum is not None else None
                    remaining = command_remaining(planned, contact, frame, minimum, feedback)
                    trace[-1]["planned_remaining_m"] = remaining
                    # A prediction can end planning, but never authorizes finger
                    # closure. A measured standstill also ends a stalled approach.
                    if tick + 1 >= MIN_APPROACH_PREDICTIONS and (still or (ready and remaining <= rule["max_step_m"])):
                        finish_active(cut=False)
                        motion.check()
                        trace[-1].update(handoff="stationary" if still else "stable_prediction", command_remaining_m=remaining,
                                         closure_reason="stationary" if still else "end_of_approach")
                        return "stable_prediction"
            if (not handoff and not direct and rule.get("stop_on_no_progress", True)
                    and tick + 1 >= MIN_APPROACH_PREDICTIONS and len(contact_errors) >= 11):
                if min(contact_errors[-5:]) >= contact_errors[-11]-.002:
                    finish_active(cut=False)
                    motion.check()
                    trace[-1]["handoff"] = "no_progress"
                    return "grasp_check"

            # Rebase on the actual last transmitted command, not the old endpoint
            # or the pose captured while the arm was moving.
            finish_active()
            start = np.asarray(motion.last_receipt['command'], float)
            current = solver.forward(start)[hand]
            speed = limits['speed_m_s']
            if cup:
                step_rule = rule
                if flowing:
                    if entry_speed is None:
                        prior, dt = motion.before_cut
                        entry_speed = (np.linalg.norm(current[:3,3]-solver.forward(prior)[hand,:3,3])/dt
                                       if dt > 0 else speed)
                    remaining = min(error, np.linalg.norm(contact-current[:3,3]))
                    speed = cup_speed(remaining, entry_speed, rule, speed,
                                      brake_start=.035 if name == "right-cup" else .090)
                    # Two updates at most, even when the next inference stalls.
                    step_rule = dict(rule, max_step_m=speed*2*interval_ns/1e9)
                    trace[-1].update(entry_speed_m_s=float(entry_speed), speed_m_s=speed,
                                     remaining_m=float(remaining), step_limit_m=step_rule['max_step_m'])
                goal = cup_waypoint(reference, contact, target_rotation, pose, current, step_rule, trace[-1])
            elif direct:
                goal = bounded_goal(contact, target_rotation, current, rule, trace[-1])
            else:
                if reference is not None:
                    waypoint(action,center,axes,current,raw_rule)
                    action, index = guided_action(action, rule, current, reference, center, axes, pregrasp=pregrasp)
                    trace[-1].update(reference_index=index, guided_xyz_m=action[rule['lookahead']-1,:3].tolist())
                if guided_bowl:
                    waypoint(action, center, axes, pose, rule)
                goal = waypoint(action,center,axes,current,rule)
            options = {}
            if minimum is not None:
                required = limit_descent(goal,current,measured_height,frame,rule)
                options["position_tolerance_m"] = .0005
            # Bound local stalls and iteration exhaustion by the active phase limit.
            if name in ("caddy", "chasen"):
                limit = config["ik"].get("position_limit_m", .010)
                options.update(stalled_tolerance_m=limit, residual_tolerance_m=limit)
            solved, info = solver.solve(goal, start, start, hand, **options)
            if info and (info.get("stalled") or info.get("position_error_m", 0.) > config["ik"]["position_tolerance_m"]):
                trace[-1]["ik_stall"] = info
                if not getattr(motion, "_ik_warning", False):
                    import logging
                    logging.warning("%s DP3の中間IK残差 %.2f mm", subject, info["position_error_m"]*1000)
                    motion._ik_warning = True
            if minimum is not None:
                solved_height = ee_height(solver.forward(solved)[hand,:3,3],frame)
                if solved_height < required-.00051:
                    raise ReplanWithIK("D12", 'DP3の右EE高さを維持できません')
                trace[-1].update(goal_height_m=ee_height(goal[:3,3],frame), solved_height_m=solved_height)
            target = start.copy()
            arm = slice(19,26) if hand else slice(0,7)
            target[arm] = solved[arm]
            travel = np.linalg.norm(current[:3,3]-goal[:3,3])
            joint_speed = limits['joint_speed_rad_s']
            if not np.isfinite([travel, speed, joint_speed]).all() or min(speed, joint_speed) <= 0:
                raise GraspNotConverged('物体座標系DP3の移動量または速度が不正です')
            period = np.max([.1, travel/speed, np.max(abs(target-start))/joint_speed])
            if not np.isfinite(period):
                raise GraspNotConverged('物体座標系DP3のIK補正が不正です')
            if period > 1. and not warned_period:
                recovery.warn(motion, "D11", f"{subject}の補正に{period:.2f}秒必要なため、速度上限を守って分割します。")
                warned_period = True
            # Bound motion even if the next camera or GPU request stalls.
            duration = min(period, 1., 2*interval_ns/1e9)
            endpoint = start + (target-start)*(duration/period)
            if minimum is not None:
                lower = min(minimum,ee_height(current[:3,3],frame))
                for fraction in (.5,1.):
                    sample = start + fraction*(endpoint-start)
                    if ee_height(solver.forward(sample)[hand,:3,3],frame) < lower-1e-6:
                        raise ReplanWithIK("D13", 'DP3の補間中に右EE高さが下限を下回ります')
            if not fresh("before_command"):
                reacquire_cup()
                continue
            if flowing:
                # The first sample is sent on the NEXT command tick. Avoid
                # sending the cut receipt a second time at each replacement.
                advance = 1./config['execution']['command_hz']
                start = start + (endpoint-start)*(advance/duration)
                duration -= advance
            endpoint_command = endpoint.copy()
            active = motion.begin_waypoint(name+'_dp3', start, endpoint, duration)
            tick += 1
            if reset_window:
                switched = monotonic_ns()
                reset_window = False
            if flowing:
                preview.prediction(job, side, np.stack((pose[:3,3], contact)), last)
            if not correcting and job.get("mode") == "live":
                log_recognition(job, name, "dp3", "dp3_started", "AI補正中", subject=subject)
                correcting = True
            trace[-1].update(segment_id=active, command_ns=monotonic_ns(), duration_s=duration)
            if not direct and not cup:
                preview.prediction(job,side,action[:,:3]@axes.T+center,last)
            write(artifact,trace)
        # Reaching the update budget ends planning. The owning skill still has
        # to observe fresh, stationary joints before it can perform the grasp.
        if active is None:
            raise ReplanWithIK("D14", "DP3の有効な接近指令がありません")
        finish_active(cut=False)
        motion.check()
        trace[-1]["handoff"] = "update_limit"
        return "grasp_check"
    except ReplanWithIK as exc:
        if not live:
            raise
        finish_active()
        motion.check()
        trace[-1].update(fallback="ik", warning_code=exc.code_id)
        recovery.warn(motion, exc.code_id, f"{subject}：{exc}。最後の送信位置からIK軌道に切り替えます。")
        rejoin()
        motion.check()
        contact[:] = solver.forward(np.asarray(motion.last_receipt["command"]))[hand, :3, 3]
        return "grasp_check" if cup else "ik"
    finally:
        try:
            finish_active()
            write(artifact,trace)
        finally:
            if correcting:
                log_recognition(job, name, "dp3", "dp3_ended", "AI補正終了", subject=subject)


def bowl_reach(job, config, motion, solver, name, anchor, path, stamps, first, indices):
    hand = int(name == "left-cup")
    rule = config[name.replace("-", "_") + "_dp3"]
    center = np.asarray(anchor["xyz_m"], float)
    shot = job.ask(f"observe-{name}-cloud", target=name, center=center.tolist(),
                   session_id=anchor["session_id"], after_ns=anchor["monotonic_ns"])
    if shot["session_id"] != anchor["session_id"] or shot["monotonic_ns"] <= anchor["monotonic_ns"]:
        raise ObservationUnavailable("茶碗の初期点群の時刻またはセッションが不正です")
    local, mask = bowl_crop(points(shot), center)
    if len(local) < MIN_HAND_POINTS:
        raise ObservationUnavailable("茶碗の初期点群が不足しています")
    ref = observe(local, mask, np.random.default_rng(43))[0]
    frame = center, BOWL_AXES, None, ref
    poses = np.stack([solver.forward(q)[hand] for q in path])
    goal = poses[-1, :3, 3].copy()
    result = approach(job, config, motion, solver, shot, frame, path, stamps, first, indices,
                      goal, rule["closure_tolerance_m"], name=name, reference=poses)
    if result == "stable_prediction":
        motion.cup_prediction_goal = goal.copy()
    if result == "grasp_check" and rule.get("table_xy") == "cup_pose":
        # After a cut the arm may only now come to rest. The caller still
        # requires a fresh stationary window and a new point-cloud prediction.
        motion.cup_stationary = True
    if result == "ik":
        return poses[-1, :3, 3].copy(), None
    return goal, ref


def log_bowl_fallback(job, name):
    side = "左" if name == "left-cup" else "右"
    log_recognition(job, name, "dp3", "ik_fallback",
                    f"茶碗（{side}）：手の点群が不足したためIKに切り替えました")


def resume_ik(motion, solver, path, stamps, poses, config, hand, label, offset=0, *, clearance=None, until=None):
    """Rejoin the retargeted IK path from the last transmitted waypoint."""
    from .kettle_return import limited_times
    from .taught_replay import rejoin_section
    motion.check()
    start = np.asarray(motion.last_receipt["command"], float)
    if not np.isfinite(start).all() or not np.isfinite(path).all():
        raise GraspNotConverged("IK復帰の指令が不正です")
    if np.array_equal(start, path[-1]):
        if clearance is not None:
            ensure_clearance(motion, solver, start[None], *clearance, "F02")
        return
    if len(path) < 2 or len(stamps) != len(path) or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise GraspNotConverged("IK復帰の経路または時刻が不正です")
    current = solver.forward(start)[hand, :3, 3]
    nearest = int(np.argmin(np.linalg.norm(poses[:, :3, 3]-current, axis=1)))
    begin = min(offset + nearest, len(path)-2)
    # Keep fingers and the opposite arm stationary until wait_for_grasp succeeds.
    arm = slice(19, 26) if hand else slice(0, 7)
    rows = np.tile(start, (len(path)-begin, 1))
    rows[:, arm] = rejoin_section(path[begin:, arm], start[arm], config["rejoin_frames"])
    speed = config["utensil_feedback"]["joint_speed_rad_s"]
    if clearance is not None:
        from .bowl_placement import limit_palm_clock
        # Rejoining from the actual cut command changes the first IK samples.
        ensure_clearance(motion, solver, rows, *clearance, "F02")
    clock = limited_times(rows, stamps[begin:], speed)
    if clearance is not None:
        clock = limit_palm_clock(rows, clock, solver, hand, .10, speed)
    motion.check()
    if until is not None:
        return motion.segment(label, rows, clock, until=until)
    motion.segment(label, rows, clock)


class BowlClosureObservation(ObservationUnavailable):
    def __init__(self, code, message):
        super().__init__(message)
        self.code_id = code


def bowl_closure(job, config, motion, solver, name, anchor, ref, after, *, previous=None):
    """Use a fresh cloud after settling, including any recovery correction."""
    from .bowl_grip import decode
    rule = config[name.replace("-", "_") + "_dp3"]
    center = np.asarray(anchor["xyz_m"], float)
    from itertools import chain
    attempts = []
    artifact = step_dir(job)/f"{name}-grip.json"
    for retry in chain((0,), hand_retries(motion, rule)):
        try:
            shot = job.ask(f"observe-{name}-cloud", target=name, center=center.tolist(),
                           session_id=anchor["session_id"], after_ns=after)
        except ObservationUnavailable as exc:
            raise BowlClosureObservation("B09", str(exc)) from exc
        stamp = shot["monotonic_ns"]
        if shot["session_id"] != anchor["session_id"] or stamp <= after:
            raise BowlClosureObservation("B09", "茶碗の握り込み点群の時刻またはセッションが不正です")
        after = stamp
        measured = measured_at(job, stamp)
        hand = int(name == "left-cup")
        pose = solver.forward(measured)[hand]
        local, mask = bowl_crop(points(shot), center, pose,
                                left_background=ref if name == "left-cup" else None)
        cloud, _, counts = observe(local, mask, np.random.default_rng(43))
        attempts.append(dict(ns=stamp, hand_points=counts[1], hand_retry=retry))
        if cloud is not None and counts[1] >= MIN_HAND_POINTS:
            break
    else:
        if cloud is not None and counts[0] >= MIN_HAND_POINTS:
            if not 0 <= monotonic_ns()-stamp <= config["cameras"]["max_age_ms"]*1e6:
                raise BowlClosureObservation("B09", "握り込み前の点群の観測期限を超えました")
            motion.check()
            write(artifact, dict(observations=attempts, fallback="ik"))
            log_bowl_fallback(job, name)
            return None
        write(artifact, dict(observations=attempts))
        raise BowlClosureObservation("B10", f"握り込み前に手を{retry}回再観測しましたが、{counts[1]}点です（必要な点数は{MIN_HAND_POINTS}点）")
    cup = rule.get("table_xy") == "cup_pose"
    extra = dict(measured_state=cup_state(pose, center)) if cup else {}
    response = job.ask(f"predict-{name}-dp3", pair=pack_pair(ref, cloud), origin=center.tolist(), **extra)
    motion.check()
    if response["sha256"] != rule["sha256"]:
        raise ObservationUnavailable("茶碗DP3の重みが一致しません")
    if cup:
        endpoint, rotation = cup_endpoint(response, rule, center)
        angle = Rotation.from_matrix(rotation @ pose[:3,:3].T).magnitude()
        distance = np.linalg.norm(endpoint-pose[:3,3])
        extra.update(tolerance_m=rule["closure_tolerance_m"], rotation_limit_rad=rule["closure_rotation_rad"])
        if rule.get("stationary_handoff") and previous is not None:
            extra.update(stationary_handoff=True, prediction_shift_m=float(np.linalg.norm(endpoint-previous)))
        extra["warning"] = preview.residual_warning(motion, stamp, "茶碗の握り込み",
            ("位置差", distance*1000, rule["closure_tolerance_m"]*1000, "mm"),
            ("姿勢差", angle, rule["closure_rotation_rad"], "rad"),
            ("再予測のずれ", extra.get("prediction_shift_m", 0.)*1000,
             config["grasp_control"]["prediction_translation_m"]*1000 if "prediction_shift_m" in extra else None, "mm"))
        from .bowl_grip import recording
        from .catchreal_fingers import finger_commands
        source = recording(rule, anchor, name)
        grip = finger_commands(source, name)
        extra.update(finger_recording=source, position_error_m=float(distance), angle_rad=float(angle))
    else:
        grip = decode(rule, response["action"])
    if not 0 <= monotonic_ns()-stamp <= config["cameras"]["max_age_ms"]*1e6:
        raise BowlClosureObservation("B09", "握り込み前の点群の観測期限を超えました")
    write(artifact, dict(ns=stamp, observations=attempts, grip_rad=grip.tolist(),
          grip_sha256=source["sha256"] if cup else rule["grip_sha256"], checkpoint_sha256=rule["sha256"], **extra))
    return grip
