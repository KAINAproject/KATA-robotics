"""Control the right wrist during the first cup grasp."""
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay.pick_place_phases import FINGER_JOINTS
from policies.reference_replay.segments import smoothstep
from policies.reference_replay.pinocchio_ik import ARM_INDICES, IKError, IKFrames


YAW = KAINA_COMMAND_NAMES.index("right_wrist_yaw")
RIGHT_FINGERS = [j for j in FINGER_JOINTS if KAINA_COMMAND_NAMES[j].startswith("right_")]


def center_held_bowl(rows, knots, solver, measured, center):
    """Project the D435 bowl center through the measured grasp and landing pose."""
    from scipy.interpolate import PchipInterpolator
    grasp = solver.forward(measured)[0]
    landing = solver.forward(rows[knots[268]])[0]
    local = grasp[:3,:3].T @ (center-grasp[:3,3])
    predicted = landing[:3,3] + landing[:3,:3] @ local
    # Both shoulder pitch axes have their midpoint at Y = 50 mm.
    shift = float(np.clip(.050-predicted[1], -.050, .050))
    # Blend only in flight, hold through opening, rejoin the old withdrawal.
    frames = np.r_[np.arange(150,241,3),268,310,np.arange(311,326)]
    ids = knots[frames]
    phase = np.clip(np.minimum((frames-150)/90.,(325-frames)/15.),0.,1.)
    offsets = []
    for i,w in zip(ids,smoothstep(phase)):
        q = rows[i]
        goal = solver.forward(q)[0].copy()
        goal[1,3] += shift*w
        corrected = solver.solve(goal,q,q,0,position_tolerance_m=.0001)[0]
        offsets.append(corrected[:7]-q[:7])
    # Interpolate by ceremony frame, including the high-rate retreat samples.
    ticks = np.arange(ids[0],ids[-1]+1)
    rows[ticks,:7] += PchipInterpolator(frames,offsets)(np.interp(ticks,knots,np.arange(len(knots))))
    actual = solver.forward(rows[knots[268]])[0]
    return dict(grasp_center_m=center.tolist(), predicted_center_m=predicted.tolist(),
                shift_y_m=shift, target_y_m=.050, planned_center_m=(actual[:3,3]+actual[:3,:3]@local).tolist())


def smooth_right_transfer(path, clock, end, solver, *, lift=False, rate=1.):
    """Retain the actual grasp and release endpoints and leave other joints alone."""
    from scipy.ndimage import gaussian_filter1d

    rows = path[:end+1]
    t = clock[:end+1] - clock[0]
    if len(t) < 3 or t[-1] <= 0:
        return
    arm = rows[:, :7]
    u = t/t[-1]
    if lift:
        # Avoid rejoining the recorded pre-closure wrist while holding the cup.
        # Start vertically, then curve towards the recorded carry posture.
        start, goal = (solver.forward(row)[0] for row in (rows[0],rows[-1]))
        via = start.copy()
        via[2,3] += np.clip(goal[2,3]-start[2,3], 0., .035)
        control = solver.solve(via,rows[0],rows[0],0,position_tolerance_m=.0005)[0][:7]
        v = (u**3*(10-15*u+6*u*u))[:,None]
        arm[:] = (1-v)**2*arm[0] + 2*v*(1-v)*control + v**2*arm[-1]
    else:
        # Use distance along the teaching so recorded pauses and uneven sampling
        # do not translate into stops. Include wrist-only travel in the metric.
        xyz = np.stack([solver.forward(row)[0,:3,3] for row in rows])
        length = np.linalg.norm(np.diff(np.c_[xyz,.04*arm],axis=0),axis=1)
        arc = np.r_[0.,np.cumsum(np.maximum(length,1e-10))]
        if arc[-1] < .001:
            return
        grid = np.linspace(0.,arc[-1],max(30,int(np.ceil(arc[-1]/.001))))
        sigma = min(.009,arc[-1]/15)/(grid[1]-grid[0])
        # Cosine acceleration and braking, constant travel in the middle.
        ramp = min(.35/t[-1],.25)
        edge = np.minimum(u,1-u)
        progress = np.where(edge < ramp, .5*(edge-ramp/np.pi*np.sin(np.pi*edge/ramp)),
                            edge-.5*ramp)/(1-ramp)
        target = np.where(u < .5,progress,1-progress)*arc[-1]
        pad = int(np.ceil(4*sigma))
        for col in arm.T:
            samples = np.interp(grid,arc,col)
            padded = np.pad(samples,pad,mode='reflect',reflect_type='odd')
            smooth = gaussian_filter1d(padded,sigma)[pad:-pad]
            col[1:-1] = np.interp(target[1:-1],grid,smooth)
    # Stretch the whole section if necessary, never individual samples.
    xyz = np.stack([solver.forward(row)[0,:3,3] for row in rows])
    dt = np.diff(t)
    scale = max(1., np.max(np.linalg.norm(np.diff(xyz,axis=0),axis=1)/dt)/.23,
                np.max(abs(np.diff(arm,axis=0))/dt[:,None])/1.5)
    scale /= rate
    clock[end+1:] += (scale-1)*t[-1]
    clock[:end+1] = clock[0] + scale*t


def pace_right_reach(path, clock, solver, speed=.060):
    """Time the filtered reach by palm distance, with short endpoint ramps."""
    xyz = np.stack([solver.forward(row)[0,:3,3] for row in path])
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    length = distance[-1]
    if length < .001:
        return
    ramp = min(.35, length/speed)
    edge = np.minimum(distance,length-distance)
    # Invert the distance travelled under constant acceleration, then cruise.
    elapsed = np.where(edge < .5*speed*ramp, np.sqrt(2*ramp*edge/speed),
                       edge/speed + .5*ramp)
    ticks = np.where(distance <= length/2, elapsed, length/speed+ramp-elapsed)
    # Preserve angular bounds on near-pure wrist rotations.
    minimum = np.max(abs(np.diff(path[:,:7],axis=0)),axis=1)/1.5
    dt = np.maximum(np.diff(ticks),np.maximum(minimum,1.e-8))
    clock[1:] = clock[0] + np.cumsum(dt)


def smooth_approach(path, stamps, end, rule, solver):
    """Filter on a uniform clock because recorded and ceremony knots interleave."""
    from scipy.ndimage import gaussian_filter1d

    if end < 1:
        return
    clock = stamps[:end+1]
    grid = np.linspace(clock[0], clock[-1], max(2, round((clock[-1]-clock[0])*50)+1))
    sigma = rule["sigma_s"] / (grid[1] - grid[0])
    pad = max(1, int(4*sigma + .5))
    for joint in ARM_INDICES[0]:
        samples = np.interp(grid, clock, path[:end+1, joint])
        extended = np.pad(samples, pad, mode="reflect", reflect_type="odd")
        filtered = gaussian_filter1d(extended, sigma)[pad:-pad]
        path[1:end, joint] = np.interp(clock[1:-1], grid, filtered)
    # Keep the taught timing in slow sections. Ease into the palm speed cap
    # over the same time window used for smoothing the joint references.
    dt = np.diff(clock) / rule["rate"]
    if "palm_speed_m_s" not in rule:
        # Saved profiles from the rate-only edit keep their original timing.
        paced = clock[0] + np.cumsum(dt)
        stamps[end+1:] += paced[-1] - clock[-1]
        stamps[1:end+1] = paced
        return
    xyz = np.array([solver.forward(row)[0, :3, 3] for row in path[:end+1]])
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / dt
    stretch = np.maximum(1., speed / rule["palm_speed_m_s"])
    centers = (clock[:-1] + clock[1:]) * .5
    eased = stretch.copy()
    for index in np.flatnonzero(stretch > 1.):
        distance = np.abs(centers - centers[index]) / rule["sigma_s"]
        near = distance < 1.
        weight = .5 + .5 * np.cos(np.pi * distance[near])
        eased[near] = np.maximum(eased[near], 1. + weight * (stretch[index] - 1.))
    paced = clock[0] + np.cumsum(dt * eased)
    stamps[end+1:] += paced[-1] - clock[-1]
    stamps[1:end+1] = paced


def bent_angle(taught_angle, rule):
    """The command convention for the right cup teaching is positive in the bend direction."""
    angle = taught_angle + np.deg2rad(rule["additional_degrees"])
    if not np.isfinite(angle).all() or np.any(np.abs(angle) > 3.14):
        raise ValueError("右手首Yawの曲げ角が関節指令の範囲外です")
    return angle


def bend_path(path, recorded_yaw, times, knots, first, spec, rule, sent_yaw, blend_frames):
    entry = spec["approach_frame"]
    full, hold, rejoin = (rule[k] for k in ("full_by_frame", "hold_until_frame", "rejoin_frame"))
    if not entry < full <= spec["start_frame"] < spec["grasp_frame"] <= hold < rejoin:
        raise ValueError("右手首Yawの曲げを適用する教示区間が無効です")
    frames = np.interp(times, times[knots], first + np.arange(len(knots)))
    weight = smoothstep(np.clip((frames-entry)/(full-entry), 0., 1.))
    weight *= smoothstep(np.clip((rejoin-frames)/(rejoin-hold), 0., 1.))
    yaw = path[:, YAW]
    yaw += weight * (bent_angle(recorded_yaw, rule) - yaw)
    if first == spec["grasp_frame"]:
        # DP can converge before issuing a waypoint. Join the exact last sent angle once.
        yaw += (sent_yaw-yaw[0]) * smoothstep(np.clip(1.-(frames-first)/blend_frames, 0., 1.))
    yaw[0] = sent_yaw


def raise_for_grasp(motion, degrees):
    """Positive upward tilt decreases the right wrist yaw command on v4."""
    start = np.asarray(motion.last_receipt["command"], float)
    phase = np.linspace(0., 1., 31)
    rows = np.tile(start, (len(phase), 1))
    rows[:, YAW] = bent_angle(start[YAW], {"additional_degrees": -degrees*smoothstep(phase)})
    motion.segment("right_cup_yaw_up", rows, phase*.6)


def table_plane(rule, bowl):
    observed = (bowl or {}).get("quality", {}).get("table_plane") or {}
    for plane, source in ((observed, "d435"), (rule["recorded_table_plane"], "teaching")):
        normal = np.asarray(plane.get("normal"), dtype=float)
        offset = plane.get("plane_offset")
        if (normal.shape == (3,) and np.isfinite(normal).all() and normal[2] > 0.
                and isinstance(offset, (float, int)) and np.isfinite(offset)):
            magnitude = np.linalg.norm(normal)
            return normal / magnitude, offset / magnitude, source
    raise ValueError("右手首のYaw軸を合わせる机面が無効です")


def level_pose(palm, normal, offset, rule, weight=1.):
    # R_wrist_ver6_Revolute-8 rotates about the Z axis of its child, R_hand_base_ver.6.
    # The shortest rotation onto the plane preserves the axis heading and the palm position.
    axis = palm[:3, 2]
    cross = np.cross(normal, axis)
    horizontal = np.linalg.norm(cross)
    if horizontal < 1e-8:
        cross = np.cross(normal, palm[:3, 0])
    angle = np.arctan2(axis @ normal, horizontal)
    goal = palm.copy()
    goal[:3, :3] = Rotation.from_rotvec(cross * (weight * angle / np.linalg.norm(cross))).as_matrix() @ palm[:3, :3]
    # The remaining twist about yaw does not change the leveled shaft. Use only as much as necessary
    # to keep the taught open and closed finger envelope above the observed table.
    up = normal @ goal[:3, :3]
    height = normal @ goal[:3, 3] + offset
    bounds = np.asarray(rule["hand_bounds_m"])
    clearance = rule["table_clearance_m"]

    def gap(twist):
        c, s = np.cos(twist), np.sin(twist)
        local_up = np.array([up[0]*c + up[1]*s, up[1]*c - up[0]*s, up[2]])
        return height + np.min(bounds * local_up, axis=0).sum() - clearance

    if gap(0.) < 0.:
        # The fingers extend along palm -X. Turn toward fingers-up, stopping at the first clearance.
        azimuth = np.arctan2(up[1], up[0])
        limit = azimuth - np.copysign(np.pi, azimuth)
        if gap(limit) < 0.:
            raise IKError("右手首のYaw軸を机と平行にした位置で指の高さを確保できません")
        twist = brentq(gap, min(0., limit), max(0., limit))
        goal[:3, :3] = goal[:3, :3] @ Rotation.from_rotvec([0., 0., twist]).as_matrix()
    return goal


def level_path(path, times, knots, first, spec, rule, normal, offset, solver):
    entry = spec["approach_frame"]
    level, hold, rejoin = (rule[k] for k in ("level_by_frame", "hold_until_frame", "rejoin_frame"))
    if not entry < level <= spec["start_frame"] < spec["grasp_frame"] <= hold < rejoin:
        raise ValueError("右手首のYaw軸を水平にする教示区間が無効です")
    frames = np.interp(times, times[knots], first + np.arange(len(knots)))
    weight = smoothstep(np.clip((frames-entry)/(level-entry), 0., 1.))
    weight *= smoothstep(np.clip((rejoin-frames)/(rejoin-hold), 0., 1.))
    result = path.copy()
    arm = ARM_INDICES[0]
    # The first command is the exact home pose or the last command sent by wrist DP.
    checks = IKFrames(solver)
    for i in np.flatnonzero(weight[1:] > 0.) + 1:
        pose = solver.forward(path[i])[0]
        goal = level_pose(pose, normal, offset, rule, weight[i])
        seed = path[i].copy()
        seed[arm] += result[i-1, arm] - path[i-1, arm]
        solved = checks.solve(round(frames[i]), goal, path[i], seed, 0, position_tolerance_m=.0003)
        result[i, arm] = solved[arm]
    checks.finish()
    # Allow the initial rotation enough time without increasing the peak arm speed of the descent.
    if first == entry:
        dt = np.diff(times)
        descent = frames[1:] <= spec["start_frame"]
        old_step = np.max(np.abs(np.diff(path[:, arm], axis=0)), axis=1)
        speed = np.max(old_step[descent] / dt[descent])
        if speed > 0.:
            new_step = np.max(np.abs(np.diff(result[:, arm], axis=0)), axis=1)
            dt[descent] = np.maximum(dt[descent], new_step[descent] / speed)
            times = np.r_[times[0], times[0] + np.cumsum(dt)]
    return result, times
