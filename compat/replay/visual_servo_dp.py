"""Receding-horizon wrist target updates within the taught CupMovev3 pickup."""
import base64
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
from kata.detection import wrist_target
from scipy.spatial.transform import Rotation

from kata.http_client import request_json
from .pick_place_phases import FPS, SIDES, interpolate_pose
from .segments import play_segment, smoothstep, while_holding
from .pinocchio_ik import ARM_INDICES, IKError, TablePinocchioIK


SCHEMA = 'kaina-wrist-visual-servo-dp-v1'


class VisualServoClient:
    def __init__(self, settings):
        self.url = settings['url']
        self.timeout = settings['timeout_seconds']
        from .pick_place_hybrid import ROOT
        from kata.modules import read
        manifest = read(ROOT / settings['checkpoint'] / 'refinement.json')
        self.expected = dict(name='wrist_visual_servo_dp', task='cupmovev3', schema=SCHEMA, action_steps=1,
                             checkpoint_sha256=manifest['policy_sha256'], detector_sha256=manifest['detector_sha256'])

    def validate(self, response):
        if any(response.get(key) != value for key, value in self.expected.items()):
            raise ValueError('CupMovev3 visual-servo response differs from the configured model')

    def health(self):
        response = request_json('GET', self.url + '/health', timeout=self.timeout)
        self.validate(response)
        if response.get('status') != 'ok':
            raise ValueError('CupMovev3 visual-servo model is unavailable')
        return response

    def infer(self, side, jpeg):
        body = {'observation': {'wrist_jpeg_b64': base64.b64encode(jpeg).decode('ascii')},
                'context': {'side': side}}
        response = request_json('POST', self.url + '/infer', body, timeout=self.timeout)
        return self.result(side, response)

    def result(self, side, response):
        self.validate(response)
        if response.get('side') != side:
            raise ValueError('CupMovev3 visual-servo service returned the wrong wrist')
        status = response.get('status')
        if status == 'target_not_visible' and response.get('action') is None:
            return None, response
        local = np.asarray(response.get('action'), dtype=float)
        if status != 'visual_target' or local.shape != (6,) or not np.isfinite(local).all():
            raise ValueError('Expected one finite visual-servo XYZ/rotvec target')
        return local, response


def local_goal(palm, local):
    delta = np.eye(4)
    delta[:3, 3] = local[:3]
    delta[:3, :3] = Rotation.from_rotvec(local[3:]).as_matrix()
    return palm @ delta


def solve_arm(solver, target, commands, recorded, previous, hand, frame, weight=1.):
    indices = ARM_INDICES[hand]
    command = commands[frame].copy()
    seed = command.copy()
    seed[indices] += weight * (previous[indices] - commands[frame - 1, indices])
    try:
        solution, info = solver.solve(target, recorded[frame], seed, hand)
    except IKError as exc:
        raise IKError(f'{SIDES[hand]} visual-servo correction at frame {frame}: {exc}') from exc
    command[indices] = solution[indices]
    return command, info['position_error_m']


def approach_chunk(solver, commands, nominal, recorded, hand, begin, end, commit, q_start, offset):
    """Connect the already committed joint command to the updated grasp target."""
    if offset is None:
        return commands[begin:end + 1], None
    prepared = [q_start.copy()]
    start_delta = solver.forward(q_start)[hand] @ np.linalg.inv(nominal[begin, hand])
    errors = []
    for frame in range(begin + 1, end + 1):
        weight = (frame - begin) / (commit - begin)
        pose = nominal[frame, hand]
        target = interpolate_pose(start_delta @ pose, offset @ pose, weight)
        q, error = solve_arm(solver, target, commands, recorded, prepared[-1], hand, frame)
        prepared.append(q)
        errors.append(error)
    return np.asarray(prepared), max(errors)


def rejoin_grasp(solver, commands, nominal, recorded, phase, limit, offset, q_commit):
    hand = SIDES.index(phase.side)
    q = q_commit
    out = []
    for frame in range(phase.commit + 1, limit):
        weight = 1. - smoothstep((frame - phase.hold_until) / (limit - phase.hold_until))
        pose = nominal[frame, hand]
        target = interpolate_pose(pose, offset @ pose, weight)
        q, _ = solve_arm(solver, target, commands, recorded, q, hand, frame, weight)
        out.append(q)
    return np.asarray(out)


class PalmStall:
    def __init__(self, watch_seconds, movement_m, grasp_tolerance):
        self.watch_seconds = watch_seconds
        self.movement_m = movement_m
        self.grasp_tolerance = grasp_tolerance
        self.anchor = None
        self.since = None

    def observe(self, position, commanded, now):
        if np.linalg.norm(position - commanded) <= self.grasp_tolerance:
            self.anchor = None
            self.since = None
            return False
        if self.anchor is None or np.linalg.norm(position - self.anchor) > self.movement_m:
            self.anchor = position.copy()
            self.since = now
        return now - self.since >= self.watch_seconds


def stall_lift_trajectory(solver, command, measured_palm, recorded, hand, delta_m, duration):
    start = solver.forward(command)[hand]
    goal = measured_palm.copy()
    goal[2, 3] += delta_m
    times = np.linspace(0., duration, int(np.ceil(duration * FPS)) + 1)
    targets = interpolate_pose(start, goal, smoothstep(times / duration))
    arm = ARM_INDICES[hand]
    joints = [command.copy()]
    for pose in targets[1:]:
        solved, _ = solver.solve(pose, recorded, joints[-1], hand)
        next_command = command.copy()
        next_command[arm] = solved[arm]
        joints.append(next_command)
    return np.asarray(joints), times, goal


def prediction_converged(translation_m, rotation_rad, thresholds):
    return (thresholds is not None and translation_m is not None
            and translation_m < thresholds['translation_m']
            and rotation_rad < np.deg2rad(thresholds['rotation_deg']))


def play_pick(config, solver, reference, client, phase, commands, nominal, times, stream, send, stop,
              log, rejoin_by, *, update_from):
    """Prepare the next visual update while sending the current chunk at the command rate."""
    wrist, execution = config['refinement'], config['execution']
    update_hz = wrist.get('update_hz', 5)
    frames_per_update = FPS // update_hz
    hand = SIDES.index(phase.side)
    label = f'{phase.side}_pick'
    commit = phase.commit
    planned = commands.copy()
    nominal_end = nominal[commit, hand]
    nominal_end_inverse = np.linalg.inv(nominal_end)
    goal_update_weight = wrist.get('goal_update_weight', 1.)
    grasp_tolerance = wrist.get('grasp_position_tolerance_m')
    prediction_stop = wrist.get('prediction_stop')
    use_umi = wrist.get('model_input') == 'umi'
    recovery = wrist.get('stall_recovery')
    stall = (PalmStall(recovery['watch_seconds'], recovery['movement_m'], grasp_tolerance)
             if recovery is not None else None)
    # Feedback FK and recovery IK run independently of the pending DP preparation.
    feedback_solver = TablePinocchioIK(np.eye(4), config['ik']) if grasp_tolerance is not None else None

    def recover_if_stalled(command, pending):
        nonlocal stall
        if stall is None:
            return None
        measured_palm = feedback_solver.forward(stream.feedback())[hand]
        commanded_position = feedback_solver.forward(command)[hand, :3, 3]
        if not stall.observe(measured_palm[:3, 3], commanded_position, time.monotonic()):
            return None
        stall = None
        if pending is not None:
            pending.cancel()
        recovery_label = f'{label}_stall_lift'
        chunk, lift_times, goal = while_holding(
            lambda: stall_lift_trajectory(feedback_solver, command, measured_palm, reference.joints[commit],
                                          hand, recovery['lift_m'], recovery['lift_seconds']),
            send, command, recovery_label, execution['command_hz'])
        log(dict(side=phase.side, phase='pick', status='stall_z_lift', goal=goal.tolist(),
                 observed_palm_xyz_m=measured_palm[:3, 3].tolist(), lift_m=recovery['lift_m']))
        play_segment(send, recovery_label, chunk, lift_times, execution)
        return chunk[-1]

    def next_observation_after(info):
        return (info['image_monotonic_ns'] or info['requested_after_ns']) + 1

    def prepare(begin, end, q_start, last_offset, after_ns=None, *, require_fresh_history=False):
        started = time.monotonic_ns()
        if after_ns is None:
            after_ns = started
        current = goal = None
        observed = None
        if use_umi:
            initial = begin == phase.handoff or require_fresh_history
            timeout = config['cameras']['wait_seconds'] if initial else 1. / update_hz
            from .cupmovev3_umi_contract import CAMERAS

            history, (local, response, palms) = wrist_target(
                client, phase.side, solver, after_ns, stop, timeout, config['detection_attempts'])
            sample = history[-1]
            wrist_image = sample.cameras[0 if phase.side == 'left' else 1]
            frame = dict(frame_number=wrist_image.sequence, timestamp_ns=wrist_image.timestamp_ns,
                         monotonic_ns=sample.monotonic_ns)
            received = sample.joint_monotonic_ns
            current = palms[hand]
            observed = [{name: {'sequence': capture.sequence, 'monotonic_ns': capture.monotonic_ns,
                                'timestamp_ns': capture.timestamp_ns}
                         for name, capture in zip(CAMERAS, entry.cameras, strict=True)} for entry in history]
        else:
            from .pick_place_refinement import wrist_history
            ((frame, jpeg),) = wrist_history(config['cameras'], phase.side, after_ns, stop, single=True)
            measured, received = stream.feedback_sample()
            if abs(received - frame['monotonic_ns']) > 100_000_000:
                raise ValueError('Wrist image and palm feedback are out of sync during visual correction')
            local, response = client.infer(phase.side, jpeg)
            if local is not None:
                current = solver.forward(measured)[hand]
        translation = None if local is None else float(np.linalg.norm(local[:3]))
        rotation = None if local is None else float(np.linalg.norm(local[3:]))
        converged = prediction_converged(translation, rotation, prediction_stop)
        offset = last_offset
        if local is not None:
            goal = local_goal(current, local)
        if converged:
            # Keep the exact command already sent as the starting point for the recorded grasp.
            offset = solver.forward(q_start)[hand] @ nominal_end_inverse
        elif local is not None:
            corrected = interpolate_pose(nominal_end, goal, wrist['gain'])
            if last_offset is not None and goal_update_weight < 1.:
                # Filter the grasp pose in a fixed frame as the wrist moves.
                corrected = interpolate_pose(last_offset @ nominal_end, corrected, goal_update_weight)
            offset = corrected @ nominal_end_inverse
        if converged:
            q, error = q_start[None], None
        elif begin == commit:
            # The timed approach ended. Track the updated grasp pose from the active command.
            target, error = q_start, None
            if local is not None:
                target, solved = solver.solve(offset @ nominal_end, reference.joints[commit], q_start, hand)
                error = solved['position_error_m']
            q = np.stack((q_start, target))
        else:
            q, error = approach_chunk(solver, commands, nominal, reference.joints, hand, begin, end,
                                      commit, q_start, offset)
        return q, offset, dict(side=phase.side, phase='pick', begin=begin, end=end, frame=frame.get('frame_number'),
                               tracking_grasp=begin == commit,
                               image_timestamp_ns=frame.get('timestamp_ns'),
                               image_monotonic_ns=frame.get('monotonic_ns'), feedback_monotonic_ns=received,
                               requested_after_ns=after_ns, umi_observations=observed, gain=wrist['gain'],
                               camera_cup_visibility=response.get('camera_cup_visibility'),
                               status=response['status'], local_correction=None if local is None else local.tolist(),
                               prediction_translation_m=translation, prediction_rotation_rad=rotation,
                               prediction_converged=converged,
                               observed_palm_xyz_m=None if current is None else current[:3, 3].tolist(),
                               raw_goal_xyz_m=None if goal is None else goal[:3, 3].tolist(),
                               goal=(nominal_end if offset is None else offset @ nominal_end).tolist(),
                               inference_ms=response['inference_ms'],
                               preparation_ms=(time.monotonic_ns() - started) / 1e6, max_ik_error_m=error)

    begin = phase.handoff
    end = min(commit, max(update_from, begin + frames_per_update))
    chunk, offset, info = while_holding(lambda: prepare(begin, end, planned[begin], None), send,
                                        planned[begin], f'{label}_observation', execution['command_hz'])
    info['overlapped'] = False
    with ThreadPoolExecutor(max_workers=1) as worker:
        def confirm_after_motion(result, begin, end, command, offset, motion_finished_ns):
            candidate = result[2]
            if (not candidate['prediction_converged']
                    or candidate['image_monotonic_ns'] >= motion_finished_ns):
                return result
            # A result computed while the preceding chunk was moving can describe an older pose.
            confirmed = worker.submit(prepare, begin, end, command, offset, motion_finished_ns,
                                      require_fresh_history=True)
            return while_holding(confirmed.result, send, command, f'{label}_visual_servo_wait',
                                 execution['command_hz'])

        while True:
            log(info)
            if info['prediction_converged']:
                planned[commit] = chunk[0]
                break
            future = None
            planned[begin:end + 1] = chunk
            early_approach = begin < update_from
            if end < commit:
                following = min(commit, end + frames_per_update)
                if not early_approach:
                    # Use the latest unconsumed image already in the ring when available.
                    future = worker.submit(prepare, end, following, chunk[-1], offset, next_observation_after(info))
            phase_name = f'{label}_visual_servo_dp' if offset is not None else f'{label}_replay'
            play_segment(send, phase_name, chunk, times[begin:end + 1], execution)
            motion_finished_ns = time.monotonic_ns()
            if end == commit:
                break
            lifted = recover_if_stalled(chunk[-1], future) if offset is not None else None
            if lifted is not None:
                planned[end] = lifted
                future = worker.submit(prepare, end, following, lifted, None, require_fresh_history=True)
                chunk, offset, info = while_holding(future.result, send, lifted,
                                                    f'{label}_visual_servo_wait', execution['command_hz'])
                info['overlapped'] = False
            elif early_approach:
                # Refresh at the end of the longer approach using a view at that pose.
                chunk, offset, info = while_holding(lambda: prepare(end, following, chunk[-1], offset), send,
                                                    chunk[-1], f'{label}_visual_servo_wait', execution['command_hz'])
                info['overlapped'] = False
            else:
                missed = not future.done()
                while not future.done():
                    send(chunk[-1], f'{label}_visual_servo_wait', time.monotonic() + 1. / execution['command_hz'])
                chunk, offset, info = confirm_after_motion(future.result(), end, following, chunk[-1], offset,
                                                           motion_finished_ns)
                info.update(overlapped=True, missed_chunk_deadline=missed)
            begin, end = end, following
        if not info['prediction_converged'] and (prediction_stop is not None or grasp_tolerance is not None):
            command = planned[commit]
            grasp_position = feedback_solver.forward(command)[hand, :3, 3] if prediction_stop is None else None
            period = 1. / execution['command_hz']
            tracking_times = np.array([0., 1. / update_hz])
            pending = None
            awaiting_fresh_goal = False

            def arrived():
                measured = feedback_solver.forward(stream.feedback())[hand, :3, 3]
                return np.linalg.norm(measured - grasp_position) <= grasp_tolerance

            while prediction_stop is not None or awaiting_fresh_goal or not arrived():
                lifted = recover_if_stalled(command, pending) if offset is not None else None
                if lifted is not None:
                    command = lifted
                    motion_finished_ns = time.monotonic_ns()
                    pending = worker.submit(prepare, commit, commit, command, None, motion_finished_ns,
                                            require_fresh_history=True)
                    awaiting_fresh_goal = True
                if pending is None:
                    pending = worker.submit(prepare, commit, commit, command, offset, next_observation_after(info))
                if not pending.done():
                    send(command, f'{label}_visual_servo_wait', time.monotonic() + period)
                    continue
                chunk, offset, info = confirm_after_motion(pending.result(), commit, commit, command, offset,
                                                           motion_finished_ns)
                log(info)
                command = chunk[-1]
                if info['prediction_converged']:
                    pending = None
                    break
                pending = worker.submit(prepare, commit, commit, command, offset, next_observation_after(info))
                phase_name = f'{label}_visual_servo_dp' if offset is not None else f'{label}_replay'
                play_segment(send, phase_name, chunk, tracking_times, execution)
                motion_finished_ns = time.monotonic_ns()
                if prediction_stop is None:
                    grasp_position = feedback_solver.forward(command)[hand, :3, 3]
                awaiting_fresh_goal = False
            if pending is not None and not pending.cancel():
                while not pending.done():
                    send(command, f'{label}_rejoin_plan', time.monotonic() + period)
            planned[commit] = command
    rejoin = min(rejoin_by, phase.hold_until + wrist['rejoin_frames'])
    if offset is not None and rejoin > commit + 1:
        tail = while_holding(lambda: rejoin_grasp(solver, commands, nominal, reference.joints, phase, rejoin,
                                                 offset, planned[commit]), send, planned[commit],
                             f'{label}_rejoin_plan', execution['command_hz'])
        planned[commit + 1:rejoin] = tail
        return planned, rejoin
    return planned, commit
