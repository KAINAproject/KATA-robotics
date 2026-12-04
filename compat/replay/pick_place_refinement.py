"""Bridge palm-only DP corrections into reference replay."""

import base64
from concurrent.futures import Future
from dataclasses import replace
import json
from pathlib import Path
import threading
import time

import numpy as np

from kaina_policy.integrations.wrist_cameras import RING_SLOTS
from kata.http_client import request_json
from tools.pointcloud_reference_baseline import dump, read, smoothstep
from . import cupmovev3
from .pick_place_hybrid import ROOT, execution_phases, timing
from .pick_place_phases import ACTION_STEPS, FINGER_JOINTS, FPS, REFINEMENT_SCHEMA, SIDES, interpolate_pose, palm_goals
from .pinocchio_ik import ARM_INDICES, IKError, TablePinocchioIK


class WristClient:
    def __init__(self, settings):
        self.url = settings['url']
        self.seed = settings['seed']
        self.timeout = settings['timeout_seconds']
        checkpoint = read(ROOT / settings['checkpoint'] / 'refinement.json')
        self.task = settings.get('task', 'pick_place')
        if checkpoint.get('task', 'pick_place') != self.task:
            raise ValueError('Wrist refinement checkpoint is for a different task')
        self.digest = checkpoint['policy_sha256']

    def health(self):
        report = request_json('GET', self.url + '/health', timeout=min(2., self.timeout))
        if (report.get('status'), report.get('schema'), report.get('checkpoint_sha256'), report.get('action_steps')) != (
                'ok', REFINEMENT_SCHEMA, self.digest, ACTION_STEPS):
            raise ValueError('Wrist DP service does not match the configured checkpoint or action contract')
        if report.get('task', 'pick_place') != self.task:
            raise ValueError('Wrist DP service is for a different task')
        return report

    def infer(self, phase, jpegs):
        response = request_json('POST', self.url + '/infer', {
            'observation': {'wrist_jpegs_b64': [base64.b64encode(jpeg).decode('ascii') for jpeg in jpegs]},
            'context': {'side': phase.side, 'phase': phase.stage, 'seed': self.seed},
        }, timeout=self.timeout)
        if (response.get('schema'), response.get('checkpoint_sha256'), response.get('seed')) != (
                REFINEMENT_SCHEMA, self.digest, self.seed):
            raise ValueError('Wrist DP response contract or checkpoint changed')
        return response


def recent_wrist_frames(camera_config, side, after_ns, *, limit=8):
    settings = camera_config['wrist']
    serial = settings[f'{side}_serial']
    directory = Path('/dev/shm') / f'kaina-wrist-{serial}'
    head = read(directory / 'latest.json')
    latest = head['frame_number']
    frames = []
    for sequence in range(latest, max(0, latest - limit), -1):
        try:
            metadata, jpeg = (directory / f'{sequence % RING_SLOTS:02d}.frame').read_bytes().split(b'\n', 1)
            frame = json.loads(metadata)
        except (FileNotFoundError, ValueError):
            break  # A writer restart may leave part of the prior ring unavailable.
        if (frame['session_id'] != head['session_id'] or frame['frame_number'] != sequence
                or frame['camera_name'] != f'wrist_{side}' or frame['serial'] != serial
                or any(frame.get(key) != settings[key] for key in ('width', 'height', 'rotation_degrees'))
                or not jpeg.startswith(b'\xff\xd8')):
            break
        timestamp = frame['monotonic_ns']
        if timestamp < after_ns or not 0 <= time.monotonic_ns() - timestamp <= camera_config['max_age_ms'] * 10**6:
            break
        frames.append((frame, jpeg))
    return frames


def wrist_history(camera_config, side, after_ns, stop, *, single=False):
    period_ns = 10**9 // FPS
    deadline = time.monotonic() + camera_config['wait_seconds']
    while time.monotonic() < deadline and not stop.is_set():
        try:
            frames = recent_wrist_frames(camera_config, side, after_ns, limit=1 if single else 8)
            if single and frames:
                return (frames[0],)
            if len(frames) > 1:
                newest = frames[0]
                previous = min(frames[1:], key=lambda frame: abs(newest[0]['monotonic_ns'] - frame[0]['monotonic_ns'] - period_ns))
                if abs(newest[0]['monotonic_ns'] - previous[0]['monotonic_ns'] - period_ns) <= 25_000_000:
                    return previous, newest
        except (FileNotFoundError, KeyError, ValueError):
            pass  # Retry a writer restart or an incomplete frame within the capture window.
        stop.wait(.02)
    if stop.is_set():
        raise InterruptedError('Stopped while waiting for wrist images')
    observation = 'wrist image' if single else '10 Hz wrist image history'
    raise ValueError(f'{side}: no fresh {observation} after handoff')


def refine_phase(solver, commands, nominal, recorded_joints, phase, measured, response, settings, *, rejoin_by=None):
    side = SIDES.index(phase.side)
    arms = ARM_INDICES[side]
    current = solver.forward(measured)[side]
    predicted = palm_goals(current, response['action'])
    gain = settings['gain']
    corrected = np.stack([interpolate_pose(nominal[frame, side], goal, gain)
                          for frame, goal in zip(range(phase.handoff + 1, phase.commit + 1), predicted)])
    correction = corrected[-1] @ np.linalg.inv(nominal[phase.commit, side])
    rejoin = min(rejoin_by if rejoin_by is not None else len(commands) - 1,
                 phase.hold_until + settings['rejoin_frames'])
    planned = commands.copy()
    records = []
    for frame in range(phase.handoff + 1, rejoin):
        target = nominal[frame, side]
        weight = 1.
        if frame <= phase.commit:
            target = corrected[frame - phase.handoff - 1]
        else:
            weight = 1. - smoothstep((frame - phase.hold_until) / (rejoin - phase.hold_until))
            target = interpolate_pose(target, correction @ target, weight)
        seed = planned[frame].copy()
        seed[arms] += weight * (planned[frame - 1, arms] - commands[frame - 1, arms])
        try:
            solved, info = solver.solve(target, recorded_joints[frame], seed, side)
        except IKError as exc:
            raise IKError(f'{phase.side} {phase.stage} refinement at frame {frame}: {exc}') from exc
        planned[frame, arms] = solved[arms]
        records.append(info)
    return planned, dict(side=phase.side, phase=phase.stage, handoff=phase.handoff, commit=phase.commit,
                         rejoin=rejoin, anchor=current.tolist(), palm_local_actions=response['action'],
                         nominal_commit=nominal[phase.commit, side].tolist(), refined_commit=corrected[-1].tolist(),
                         inference_ms=response['inference_ms'], checkpoint_sha256=response['checkpoint_sha256'],
                         max_ik_error_m=max(info['position_error_m'] for info in records))


def play_segment(send, phase, commands, times, settings, settle=0., *, phase_windows=(), until=None):
    start = time.monotonic()
    first = times[0]
    times = times - first
    period = 1. / settings['command_hz']
    ticks = int(np.ceil((times[-1] + settle) / period - 1e-9))
    for tick in range(ticks + 1):
        elapsed = times[-1] if tick == ticks else min(tick * period, times[-1])
        target = np.array([np.interp(elapsed, times, values) for values in commands.T])
        # Keep an exact frame boundary in the new phase despite float rounding.
        at = first + elapsed + 1e-9
        label = next((label for begin, end, label in phase_windows if begin <= at < end), phase)
        send(target, label, start + tick * period)
        if until is not None and until():
            return first + elapsed, target


def while_holding(work, send, joints, phase, command_hz):
    result = Future()

    def compute():
        try:
            result.set_result(work())
        except Exception as error:
            result.set_exception(error)

    threading.Thread(target=compute, daemon=True).start()
    while not result.done():
        send(joints, phase, time.monotonic() + 1. / command_hz)
    return result.result()


def play(config, output, reference, client, commands, times, stream, send, stop, *, observe_handover=None):
    with np.load(Path(output) / 'trajectory.npz', allow_pickle=False) as data:
        nominal = data['ee_root_poses']
    solver = TablePinocchioIK(np.eye(4), config['ik'])
    settings = config['execution']
    cursor = 0
    rejoin_window = None
    refinement = config['refinement']
    visual_servo = refinement.get('kind') == 'visual_servo_dp'
    phases = execution_phases(config, reference)
    releases = [phase for phase in phases if visual_servo and phase.stage == 'place']
    handoff_distance = refinement.get('pick_handoff_distance_m')
    grasp_tolerance = refinement.get('grasp_position_tolerance_m')
    hold_during_pick = any(value is not None for value in (
        handoff_distance, grasp_tolerance, refinement.get('prediction_stop')))
    period = 1. / settings['command_hz']

    def replay_until(last, settle=0., *, until=None):
        windows = []
        if rejoin_window is not None:
            first, end, label = rejoin_window
            windows.append((times[first], times[end], label))
        windows.extend((times[phase.handoff], times[phase.hold_until + 1], f'{phase.side}_place_replay')
                       for phase in releases)
        return play_segment(send, 'd435_replay', commands[cursor:last + 1], times[cursor:last + 1], settings, settle,
                            phase_windows=windows, until=until)

    if observe_handover is not None:
        plan = read(Path(output) / 'plan.json')
        refresh = plan['cup_handover_refresh_frame']
        anchors = {name: np.asarray(value['current']) for name, value in plan['anchors'].items()}
    with (Path(output) / 'wrist_refinement.jsonl').open('x', buffering=1) as log:
        for index, phase in enumerate(phases):
            handoff, commit = phase.handoff, phase.commit
            label = f'{phase.side}_{phase.stage}'
            following = phases[index + 1:index + 2]
            rejoin_by = following[0].handoff if following else len(commands) - 1
            if observe_handover is not None and (phase.side, phase.stage) == ('left', 'pick'):
                replay_until(refresh)
                cursor = refresh
                after_ns = time.monotonic_ns()

                def update_handover():
                    measured, scene = observe_handover(after_ns)
                    updated, goals, transform = cupmovev3.update_left(solver, reference, commands, nominal,
                                                                    anchors, refresh, measured)
                    return updated, goals, {**scene, 'frame': refresh, 'transform': transform.tolist()}

                try:
                    commands, nominal, scene = while_holding(update_handover, send, commands[refresh],
                                                              'd435_handover_observation', settings['command_hz'])
                except Exception as error:
                    dump(Path(output) / 'cup_handover.json', {'status': 'blocked', 'error': str(error)})
                    raise
                dump(Path(output) / 'cup_handover.json', {'status': 'ready', **scene})
                times = timing(config, commands)
            if visual_servo and phase.stage == 'pick' and handoff_distance is not None:
                hand = SIDES.index(phase.side)
                goal = nominal[commit, hand, :3, 3]

                def within_handoff_distance():
                    measured = solver.forward(stream.feedback())[hand, :3, 3]
                    return np.linalg.norm(measured - goal) <= handoff_distance

                last_approach = commit - 1
                reached = replay_until(last_approach, until=within_handoff_distance)
                if reached is None:
                    boundary = commands[last_approach]
                    while not within_handoff_distance():
                        send(boundary, f'{label}_replay', time.monotonic() + period)
                    reached = times[last_approach], boundary
                reached_time, boundary = reached
                handoff = int(np.searchsorted(times, reached_time + 1e-9, side='right') - 1)
                # Seed DP from the exact replay command, including switches between recorded frames.
                commands, times = commands.copy(), times.copy()
                commands[handoff] = boundary
                times[handoff] = reached_time
                phase = replace(phase, handoff=handoff)
            else:
                replay_until(handoff)
            if visual_servo and phase.stage == 'pick':
                from .visual_servo_dp import play_pick

                send_pick = send
                if hold_during_pick:
                    held_fingers = commands[handoff, FINGER_JOINTS].copy()

                    def send_with_held_fingers(command, label, deadline):
                        target = command.copy()
                        target[FINGER_JOINTS] = held_fingers
                        send(target, label, deadline)

                    send_pick = send_with_held_fingers

                def write_update(info):
                    log.write(json.dumps(info, allow_nan=False) + '\n')

                try:
                    commands, rejoin = play_pick(config, solver, reference, client, phase, commands, nominal,
                                                 times, stream, send_pick, stop, write_update, rejoin_by,
                                                 update_from=(handoff if handoff_distance is not None
                                                              else reference.phases[index].handoff))
                except Exception as exc:
                    write_update(dict(side=phase.side, phase=phase.stage, error=str(exc)))
                    raise
                if hold_during_pick:
                    # Rejoin the recorded finger motion during its existing grasp interval.
                    grasp_blend = slice(commit, phase.hold_until)
                    count = phase.hold_until - commit
                    weight = smoothstep(np.arange(count) / count)[:, None]
                    recorded = commands[grasp_blend, FINGER_JOINTS]
                    commands[grasp_blend, FINGER_JOINTS] = (1. - weight) * held_fingers + weight * recorded
                times = timing(config, commands)
                cursor = commit
                rejoin_window = (commit, rejoin, f'{label}_dp_rejoin')
                continue
            if visual_servo:
                cursor = handoff
                continue
            after_ns = time.monotonic_ns()

            def refine():
                history = wrist_history(config['cameras'], phase.side, after_ns, stop)
                measured, received = stream.feedback_sample()
                if abs(received - history[-1][0]['monotonic_ns']) > 100_000_000:
                    raise ValueError('Wrist image and palm feedback are out of sync at handoff')
                response = client.infer(phase, [image for _, image in history])
                planned, info = refine_phase(solver, commands, nominal, reference.joints, phase,
                                             measured, response, refinement, rejoin_by=rejoin_by)
                info['observations'] = [{key: frame[key] for key in ('session_id', 'sequence', 'monotonic_ns')}
                                        for frame, _ in history]
                return planned, info

            try:
                commands, info = while_holding(refine, send, commands[handoff], f'{label}_observation',
                                               settings['command_hz'])
            except Exception as exc:
                log.write(json.dumps(dict(side=phase.side, phase=phase.stage, error=str(exc))) + '\n')
                raise
            log.write(json.dumps(info, allow_nan=False) + '\n')
            times = timing(config, commands)
            play_segment(send, f'{label}_wrist_dp', commands[handoff:commit+1], times[handoff:commit+1], settings)
            cursor = commit
            rejoin_window = (commit, info['rejoin'], f'{label}_dp_rejoin')
        replay_until(len(commands) - 1, settings['settle_seconds'])
