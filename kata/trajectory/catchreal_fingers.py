"""Pinned CatchReal command recordings for object-specific grasp handoffs."""
import json
from pathlib import Path

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES

from kata import taught
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.modules import log_recognition, step_dir, write


class ClothClosureTooLow(GraspNotConverged):
    """A future cloth closure sample is below the table clearance limit."""


SOURCES = {
    'right-cup': ('CupCatchRealRight', slice(7, 19)),
    'left-cup': ('CupCatchRealLeft', slice(26, 38)),
    'kettle': ('yakanCatchReal', slice(26, 38)),
    'chakin': ('ChakinCatchReal', slice(7, 19)),
    'chasen': ('chasenCatchReal', slice(7, 19)),
    'caddy': ('NatsumeCatchReal', slice(7, 19)),
}


def finger_commands(source, target='chasen'):
    """Require the selected session, hand and absolute commands in native order."""
    session, joints = SOURCES[target]
    episode = source['episode']
    if source['session'] != session or type(episode) is not int or episode < 0:
        raise ValueError(f'Invalid {target} finger recording')
    cup = target.endswith('-cup')
    suffix = 'thumb-fingers' if cup else 'fingers'
    asset = Path(__file__).resolve().parents[2] / 'library/references' / f'{session}-{episode}-{suffix}.json'
    samples = source['samples'] if cup else 16
    data = json.loads(taught.checked(asset, source['sha256']).read_bytes())
    commands = np.asarray(data['commands'], float)
    if (data['session'] != session or data['episode'] != episode
            or data['topic'] != '/kaina/kainacommand/command' or data['units'] != 'rad'
            or data['joint_names'] != list(KAINA_COMMAND_NAMES[joints])
            or commands.shape != (samples, 12) or not np.isfinite(commands).all() or np.max(np.abs(commands)) > 3.14):
        raise ValueError(f'Unexpected {target} finger command recording')
    if cup:
        duration = (data['end_ns'] - data['start_ns']) / 1e9
        if (duration <= 0 or source['duration_s'] != duration or samples != 1 + int(np.ceil(50*duration))
                or not np.allclose(commands[0, 9:11], np.deg2rad([-15, 0]), atol=np.deg2rad(2))
                or not np.allclose(commands[-1, 9:11], np.deg2rad([90, 70]), atol=np.deg2rad(3))):
            raise ValueError('Invalid CupCatchReal thumb motion or recording duration')
    if target == 'right-cup':
        # Full flexion on the physical right thumb. Keep the recorded
        # lead-in and blend the PIP correction over the final squeeze.
        closed = 1.2
        mpf = data['joint_names'].index('right_thumb_mpf')
        pip = data['joint_names'].index('right_thumb_pip')
        commands[:,mpf] = np.minimum(commands[:,mpf], closed)
        commands[-1,mpf] = closed
        phase = np.clip((np.arange(samples)/(samples-1) - .75)*4., 0., 1.)
        commands[:,pip] += (closed-commands[-1,pip])*phase**2*(3.-2.*phase)
        commands[:,pip] = np.minimum(commands[:,pip], closed)
        commands[-1,pip] = closed
    if target == 'chakin' and 'wrist_sha256' not in source:
        # Keep the three supporting fingers curled through the thumb/index pinch.
        for i, joint in enumerate(data['joint_names']):
            if joint.startswith(('right_middle_', 'right_ring_', 'right_pinky_')):
                commands[:, i] = np.maximum.accumulate(commands[:, i])
    return commands


def approach_recording(source):
    asset = Path(__file__).resolve().parents[2] / 'library/references' / (
        f"{source['session']}-{source['episode']}-approach.json")
    data = json.loads(taught.checked(asset, source['approach_sha256']).read_bytes())
    if (data['session'], data['episode']) != (source['session'], source['episode']):
        raise ValueError('CatchReal approach and closure recordings differ')
    return data


def curl_chakin(source, path, stamps):
    # Use the final playback clock so a slower reach still curls the PIPs in 0.6 s.
    closed = finger_commands(source, 'chakin')[-1]
    hand = SOURCES['chakin'][1]
    phase = np.clip((np.asarray(stamps) - stamps[0]) / .6, 0., 1.)
    weight = phase**2 * (3. - 2. * phase)
    for i, joint in enumerate(KAINA_COMMAND_NAMES[hand]):
        if joint in ('right_middle_pip', 'right_ring_pip', 'right_pinky_pip'):
            column = hand.start + i
            initial = path[0, column]
            path[:, column] = initial + weight * (closed[i] - initial)


def validate(config):
    for target in SOURCES:
        rule = config.get(target.replace('-', '_') + '_dp3', {})
        if rule.get('table_xy') == 'cup_pose':
            for recording in rule['finger_recordings']:
                finger_commands(recording, target)
        if target == 'chasen':
            rule = rule.get('closure', {})
            if rule.get('finger_source') != 'recorded':
                continue
        if 'finger_recording' in rule:
            finger_commands(rule['finger_recording'], target)
            if 'approach_sha256' in rule['finger_recording']:
                approach_recording(rule['finger_recording'])


def _finger_clock(commands, duration):
    # Keep each move below 5 rad/s. Borrow time from the quieter parts of
    # the grasp first, including when the recorded hand starts partly flexed.
    minimum = np.maximum(.020, np.max(np.abs(np.diff(commands, axis=0)), axis=1) / 5.)
    slack = np.maximum(0., duration / len(minimum) - minimum)
    if minimum.sum() < duration:
        minimum += slack * ((duration - minimum.sum()) / slack.sum())
    return np.r_[0., np.cumsum(minimum)]


def wrist(source, frame):
    path = Path(__file__).resolve().parents[2] / 'library/references' / (
        f"{source['session']}-{source['episode']}-wrist.json")
    data = json.loads(taught.checked(path, source['wrist_sha256']).read_bytes())
    if (data['session'], data['episode']) != (source['session'], source['episode']):
        raise ValueError('CatchReal wrist and finger recordings differ')
    axes = frame[1]
    return np.asarray(data['offset_m']) @ axes.T, axes @ np.asarray(data['rotation']), data['duration_s']


def replay(job, target, source, start, path, times, knots, end, *, ee_guard=None, solver=None, frame=None, minimum=None, hold_arm=False):
    """Overlay one hand, retaining every arm waypoint and the preview frame mapping."""
    _, joints = SOURCES[target]
    fingers = np.vstack((start[joints], finger_commands(source, target)))
    clock = np.asarray(times) - times[0]
    if not 0 < end < len(clock) or not np.isfinite(clock).all() or not np.all(np.diff(clock) > 0):
        raise ValueError(f'Invalid {target} finger closure interval')
    recorded = not hold_arm and 'wrist_sha256' in source
    if recorded:
        offsets, rotations, seconds = wrist(source, frame)
    ticks = _finger_clock(fingers, max(clock[end], seconds) if recorded else clock[end])
    # If even the shortest safe replay takes longer, slow only the closure.
    duration = max(ticks[-1], clock[end])
    clock[end+1:] += duration - clock[end]
    clock[:end+1] *= duration / clock[end]
    clock, ticks = np.round(clock, 12), np.round(ticks, 12)
    full = np.union1d(clock, ticks)
    result = np.column_stack([np.interp(full, clock, col) for col in path.T])
    result[:, joints] = np.column_stack([np.interp(full, ticks, col) for col in fingers.T])
    if recorded:
        initial = solver.forward(start)[0]
        xyz = initial[:3, 3] + offsets - offsets[0]
        stop = np.searchsorted(full, ticks[-1])
        arm = [start[:7]]
        prev = start
        for rotation, position in zip(rotations[1:], xyz[1:]):
            goal = np.eye(4)
            goal[:3, :3] = rotation
            goal[:3, 3] = position
            prev, _ = solver.solve(goal, prev, prev, 0, position_tolerance_m=.0005)
            arm.append(prev[:7].copy())
        result[:stop+1, :7] = np.column_stack([
            np.interp(full[:stop+1], ticks, col) for col in np.asarray(arm).T])
        if stop < len(full)-1:
            u = (full[stop:] - full[stop]) / (full[-1] - full[stop])
            shift = result[stop, :7] - path[end, :7]
            result[stop+1:, :7] += (1 - u[1:]**2 * (3-2*u[1:]))[:, None] * shift
        if ee_guard is not None:
            ee_guard['targets_xyz_m'] = [solver.forward(q)[0, :3, 3].tolist() for q in result]
    elif ee_guard is not None:
        # Keep the caddy guard synchronized with the arm, including extra finger knots.
        xyz = np.asarray(ee_guard['targets_xyz_m'])
        ee_guard['targets_xyz_m'] = np.column_stack([np.interp(full, clock, col) for col in xyz.T]).tolist()
    if target == 'chakin' and minimum is not None:
        from .chasen_live import ee_height

        closure = result[:np.searchsorted(full, clock[end], side='right')]
        # A settled, finger-only grip must never introduce a new arm command.
        fixed = hold_arm and np.all(closure[:, :7] == start[:7])
        for row in closure:
            height = ee_height(solver.forward(row)[0, :3, 3], frame)
            if not np.isfinite(height):
                raise ObservationUnavailable("茶巾の握り込み軌道の右EE高さが不正です")
            if height < minimum and not fixed:
                raise ClothClosureTooLow(
                    f'茶巾の握り込みで右EE高さが不足しています（{height*1000:.6f} mm、下限{minimum*1000:.3f} mm）')
    indices = np.searchsorted(full, clock if knots is None else clock[knots])
    info = dict(finger_source='recorded', finger_recording=source['session'], finger_episode=source['episode'],
                finger_recording_sha256=source['sha256'], duration_s=float(duration))
    if recorded:
        info.update(wrist_sha256=source['wrist_sha256'])
    write(step_dir(job) / f'{target}-closure.json', dict(**info, times=ticks.tolist(), commands=fingers.tolist()))
    log_recognition(job, target, 'dp3', 'finger_replay',
                    f"握り込み · {source['session']} 実演{source['episode']}の指令を再生", **info)
    return result, full + times[0], indices
