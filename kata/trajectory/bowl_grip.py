"""CupCatchReal finger samples and legacy kernel-based grasp trajectories."""
import hashlib
from pathlib import Path

import numpy as np

from kata.detection import ObservationUnavailable


class BowlHeightOutOfRange(ObservationUnavailable):
    pass


def predict(action, features, trajectories, bandwidth):
    action = np.asarray(action, float)
    if action.shape != (16, 21) or not np.isfinite(action).all():
        raise ValueError("Invalid bowl DP3 action")
    distance = np.mean((features - action[:4, 9:].mean(0))**2, axis=1)
    weights = np.exp((distance.min() - distance)/(2*bandwidth**2))
    return np.einsum('i,ijk->jk', weights/weights.sum(), trajectories)


def recording(rule, anchor, name):
    """Classify the unobstructed D435 bowl by its measured vertical extent."""
    key = 'right_cup' if name == 'right-cup' else 'handover_cup'
    bounds = np.asarray(anchor.get('quality', {}).get(key, {}).get('bounds'), float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ObservationUnavailable('茶碗の寸法が取得できないため指の録画を選択できません')
    height = bounds[1, 2] - bounds[0, 2]
    low, small, large, high = rule['height_edges_m']
    if not low <= height <= high:
        raise BowlHeightOutOfRange('茶碗の高さが録画の対象範囲外です')
    kind = 1 if height >= large else 2 if height >= small else 3
    sources = [item for item in rule['finger_recordings'] if item['cup_type'] == kind]
    if len(sources) != 1:
        raise BowlHeightOutOfRange('茶碗の高さに対応する指の録画を一つに決められません')
    return sources[0]


def decode(rule, action):
    digest = rule['grip_sha256']
    path = Path('/kata/library/references') / f'bowl-grip-{digest[:12]}.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Bowl grip model checksum mismatch")
    with np.load(path) as model:
        if str(model['sha256']) != rule['sha256']:
            raise ValueError("Bowl grip model and approach checkpoint differ")
        grip = predict(action, model['features'], model['trajectories'], float(model['bandwidth']))
    if grip.shape != (16, 12) or not np.isfinite(grip).all():
        raise ValueError("Invalid bowl grip trajectory")
    return grip


def open_for_approach(motion, path, hand, grip, speed, settings):
    """Open MPA and MPF at rest, then keep them open through the IK/DP3 handoff."""
    from .cup_fingers import wait_for_thumb
    joints = [35, 36] if hand else [16, 17]
    angles = grip[0, 9:11]
    start = path[0]
    delta = angles - start[joints]
    duration = max(.02, np.max(abs(delta)) / speed)
    rows = np.stack((start, start))
    rows[-1, joints] = angles
    motion.segment('left_cup_thumb_open' if hand else 'right_cup_thumb_open', rows, [0., duration])
    wait_for_thumb(motion, settings, joints, angles, settings['home_tolerance_rad'],
                   '茶碗への接近前の親指MPA・MPF',
                   after_ns=motion.last_receipt['sent_ns'])
    approach = path.copy()
    approach[:, joints] = angles
    return approach


def close(motion, hand, grip, speed, duration=None, *, settings=None):
    from .kettle_return import limited_times
    start = np.asarray(motion.last_receipt['command'], float)
    fingers = slice(26, 38) if hand else slice(7, 19)
    rows = np.tile(start, (len(grip)+1, 1))
    rows[1:, fingers] = grip
    # Ease into the first measured shape from the actual approach receipt.
    blend = np.array([.2, .5, .8, 1.])[:, None]
    rows[1:5, fingers] = (1-blend)*start[fingers] + blend*grip[:4]
    if duration is not None:
        # The first recorded sample is the open pose at t=0.
        rows[1:, fingers.start+9:fingers.start+11] = grip[:, 9:11]
        # Compress the slow thumb lead-in while retaining the Real joint order.
        # Keep the first transition and the subsequent finger squeeze at normal pace.
        mpa = fingers.start + 9
        closing = np.flatnonzero(np.diff(rows[:, mpa]) > .005)
        if not len(closing):
            raise ValueError("Missing recorded thumb MPA closure")
        intervals = np.r_[.02, np.full(len(grip) - 1, duration / (len(grip) - 1))]
        intervals[1:closing[0]] /= 8.
        limits = np.full(rows.shape[1], speed, dtype=float)
        limits[mpa] = 5.
        if not hand:
            # The right recordings flex MPF before MPA. Remove that early
            # motion from the timing budget as well as from the commands.
            mpf = mpa + 1
            opened, closed = rows[1, mpf], rows[-1, mpf]
            rows[1:, mpf] = opened
        minimum = (np.abs(np.diff(rows, axis=0)) / limits).max(axis=1)
        clock = np.r_[0., np.cumsum(np.maximum(intervals, minimum))]
        if not hand:
            from .cup_fingers import wait_for_thumb
            # Smoothstep peaks at 1.5 times the mean speed.
            partial = (start[mpa] + rows[-1,mpa]) / 2
            lead_s = max(.10, 1.5 * abs(partial-start[mpa]) / limits[mpa])
            ramp = .06
            bend_s = abs(closed-opened)/4. + ramp
            span = lead_s + bend_s
            ticks = np.union1d(clock[clock < span], np.r_[np.linspace(0.,lead_s,1+int(np.ceil(lead_s/.02))),
                               np.linspace(lead_s,span,1+int(np.ceil(bend_s/.02)))])
            lead = np.column_stack([np.interp(ticks,clock,col) for col in rows.T])
            u = np.minimum(ticks/lead_s,1.)
            lead[:,mpa] = start[mpa] + (partial-start[mpa])*u*u*(3-2*u)
            t = np.clip(ticks-lead_s,0.,bend_s)
            edge = np.minimum(t,bend_s-t)
            travel = np.where(edge < ramp, edge**2/(2*ramp), edge-ramp/2)
            phase = np.where(t < bend_s/2, travel/(bend_s-ramp), 1-travel/(bend_s-ramp))
            lead[:,mpf] = opened + phase*(closed-opened)
            lead[-1,mpf] = closed
            # Resume the recorded MPA curve at the new starting angle.
            k = np.flatnonzero(rows[:,mpa] > partial)[0]-1
            flex = rows[k:,mpa].copy()
            flex[0] = partial
            flex_t = np.r_[0.,np.cumsum(np.maximum(np.diff(clock[k:]),abs(np.diff(flex))/5.))]
            rest = np.union1d(clock[clock > span]-span, flex_t)
            remaining = np.column_stack([np.interp(rest+span,clock,col) for col in rows.T])
            remaining[:,mpa] = np.interp(rest,flex_t,flex)
            remaining[:,mpf] = closed
            remaining[0] = lead[-1]
            split = np.searchsorted(ticks, lead_s)
            motion.segment('right_cup_mpa_half', lead[:split+1], ticks[:split+1])
            wait_for_thumb(motion, settings, [mpa], np.array([partial]), np.deg2rad(5.),
                           '右親指MPAの中間位置',
                           after_ns=motion.last_receipt['sent_ns'])
            motion.segment('right_cup_mpf_close', lead[split:], ticks[split:]-lead_s)
            wait_for_thumb(motion, settings, [mpf], np.array([closed]), np.deg2rad(5.),
                           '右親指MPFの曲げ',
                           after_ns=motion.last_receipt['sent_ns'])
            rows, clock = remaining, rest
    else:
        clock = limited_times(rows, np.arange(len(rows)) * .1, speed)
    motion.segment('left_cup_dp3_close' if hand else 'right_cup_dp3_close', rows, clock)


def hold(rows, frames, fingers, pose, release, rejoin):
    phase = np.clip((frames-release)/(rejoin-release), 0., 1.)
    weight = (phase**2*(3-2*phase))[:, None]
    rows[:, fingers] = (1-weight)*pose + weight*rows[:, fingers]


def carry(motion, path, first, knots):
    state = getattr(motion, 'bowl_grip', None)
    if not isinstance(state, dict):
        return
    fingers = slice(26, 38) if state['hand'] else slice(7, 19)
    frames = first + np.interp(np.arange(len(path)), knots, np.arange(len(knots)))
    hold(path, frames, fingers, state['pose'], state['release'], state['rejoin'])
    if not state['hand']:
        # The old release recording still contains MPF samples above full flexion.
        path[:,17:19] = np.minimum(path[:,17:19], 1.2)
    if frames[-1] >= state['rejoin']:
        motion.bowl_grip = None
