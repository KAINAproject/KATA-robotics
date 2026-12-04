"""Bounded one-shot native execution. Used only by explicit run and home commands."""
from pathlib import Path
import threading
import time
import numpy as np
from kata.journal import CommandJournal
from kaina_policy.integrations.zenoh import Ros2CdrZenohAdapter
from tools.pointcloud_reference_baseline import dump, read, sha
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from .pinocchio_ik import TablePinocchioIK


class CommandStream:
    def __init__(self, adapter, settings, stop=None):
        self.adapter = adapter
        self.settings = settings
        self.stop = stop if stop is not None else threading.Event()
        self.previous = None
        self.count = 0
        names = settings.get('tracking_joint_names', list(KAINA_COMMAND_NAMES))
        if (not isinstance(names, list) or not names
                or any(not isinstance(name, str) or name not in KAINA_COMMAND_NAMES for name in names)
                or len(set(names)) != len(names)):
            raise ValueError('tracking_joint_names must contain distinct known joint names')
        self.tracking_indices = [KAINA_COMMAND_NAMES.index(name) for name in names]

    def feedback(self):
        return self.feedback_sample()[0]

    def feedback_sample(self):
        if not self.adapter.transport_ready():
            raise RuntimeError('Zenoh disconnected')
        feedback = self.adapter.latest_joint_state()
        if not feedback:
            raise RuntimeError('Live joint feedback unavailable')
        timestamp = int(feedback.get('joint_state_received_monotonic_ns', 0))
        age = (time.monotonic_ns() - timestamp) / 1e9
        q = np.asarray(feedback.get('joint_positions'), float)
        if not 0 <= age <= self.settings['feedback_stale_seconds'] or q.shape != (38,) or not np.isfinite(q).all():
            raise RuntimeError('Live joint feedback stale or invalid')
        return q, timestamp

    def send(self, command, deadline, speed=None):
        if self.stop.is_set():
            raise InterruptedError('Replay stopped')
        if time.monotonic() - deadline > self.settings['max_lag_seconds']:
            raise RuntimeError('Control deadline missed; no catch-up commands sent')
        measured = self.feedback()
        q = np.asarray(command, float)
        if q.shape != (38,) or not np.isfinite(q).all() or np.max(np.abs(q)) > 3.14:
            raise RuntimeError('Command contains invalid joint angles')
        previous = measured if self.previous is None else self.previous
        tracking_error = np.abs(previous-measured)[self.tracking_indices]
        if np.max(tracking_error) > self.settings['tracking_error_rad']:
            index = self.tracking_indices[int(np.argmax(tracking_error))]
            raise RuntimeError(f'Joint tracking error exceeded: {KAINA_COMMAND_NAMES[index]} '
                               f'({tracking_error.max():.3f} rad, last command {previous[index]:.3f} rad, '
                               f'measured {measured[index]:.3f} rad)')
        speed = speed if speed is not None else self.settings['max_speed_rad_s']
        if speed is not None and np.max(np.abs(q-previous)) > speed / self.settings['command_hz'] + 1e-6:
            raise RuntimeError('Joint command speed exceeded')
        if self.stop.is_set():
            raise InterruptedError('Replay stopped')
        result = self.adapter.publish_action(q.tolist())
        if result.get('published') is not True:
            raise RuntimeError('Native command was not published')
        self.previous = q.copy()
        self.count += 1
        return measured


def home_speed(settings):
    return min((v for v in (settings['max_speed_rad_s'], settings['home_max_speed_rad_s']) if v is not None), default=None)


def move_to_start(target, settings, stop, stream, send, *, wait_for_settle=True,
                  skip_if_close=True, phase='reference_start'):
    """Move smoothly to the reference joints, optionally waiting for measured convergence."""
    end=time.monotonic()+settings['connect_timeout_seconds']
    while True:
        if stop.is_set():raise InterruptedError('Replay stopped')
        try:
            current=stream.feedback();break
        except RuntimeError:
            if time.monotonic()>end:raise RuntimeError('Timed out waiting for live robot feedback')
            stop.wait(.02)
    if stream.previous is not None:
        current = stream.previous  # Continue the active command stream smoothly from replay.
    speed = home_speed(settings)
    tolerance = settings.get('home_tolerance_rad', .05)
    period = 1. / settings['command_hz']
    remaining = float(np.max(np.abs(target - current)))
    if skip_if_close and not wait_for_settle and remaining < tolerance and (speed is None or remaining <= speed * period):
        send(target, phase, time.monotonic())
        return
    duration = settings['home_min_seconds']
    if speed is not None:
        duration = max(duration, 1.875 * remaining / speed)
    origin=time.monotonic();tick=0
    while tick*period<=duration+period:
        t=min(1.,tick*period/duration);w=t**3*(10+t*(-15+6*t))
        send(current+w*(target-current),phase,origin+tick*period);tick+=1
    if not wait_for_settle:
        return
    timeout = settings.get('home_settle_timeout_seconds', 10.)
    settle_deadline = None if timeout is None else time.monotonic() + timeout
    converged_at = None
    while True:
        if stop.is_set():
            raise InterruptedError('Replay stopped')
        error = np.abs(stream.feedback() - target)
        now = time.monotonic()
        worst = int(np.argmax(error))
        if error[worst] < tolerance:
            if converged_at is None:
                converged_at = now
            elif now - converged_at >= settings['settle_seconds']:
                return
        else:
            converged_at = None
        if settle_deadline is not None and now >= settle_deadline:
            raise RuntimeError(f'Reference start pose did not settle: {KAINA_COMMAND_NAMES[worst]} '
                               f'error {error[worst]:.3f} rad, tolerance {tolerance:.3f} rad')
        send(target, phase + '_settle', now + period)


def home(config, target, output, stop):
    """Explicit joint-only move; does not need scene calibration or replay planning."""
    target=np.asarray(target,float);settings=config['execution'];output=Path(output)
    if target.shape!=(38,) or not np.isfinite(target).all() or np.max(np.abs(target))>3.14:
        raise ValueError('Invalid reference start joints')
    if stop.is_set():raise InterruptedError('Stopped before homing')
    output.mkdir(parents=True,exist_ok=False)
    adapter=Ros2CdrZenohAdapter({**config['zenoh'],'allow_command_publish':True,'shadow_mode':False},lambda _:None)
    stream=CommandStream(adapter,settings,stop)
    wait_for_settle = settings.get('wait_for_manual_home_settle', True)
    report={'status':'homing','action':'home','command_count':0,'robot_commands_sent':False,
            'target_joints':target.tolist(), 'wait_for_settle':wait_for_settle}
    log=CommandJournal(output/'execution.jsonl')
    def send(q,phase,deadline):
        if stop.wait(max(0.,deadline-time.monotonic())):raise InterruptedError('Replay stopped')
        measured=stream.send(q,deadline,speed=home_speed(settings))
        log.record(phase, q, measured)
    try:
        adapter.start()
        move_to_start(target, settings, stop, stream, send,
                      wait_for_settle=wait_for_settle, skip_if_close=False)
        report['status']='complete'
    except BaseException as exc:
        cause = getattr(stop, 'failure', None) or exc
        report.update(status='stopped' if isinstance(cause,(InterruptedError,KeyboardInterrupt)) else 'fault',error=str(cause))
        raise
    finally:
        report.update(command_count=stream.count,robot_commands_sent=bool(stream.count),completed_at_ns=str(time.time_ns()))
        try:
            adapter.close()
        finally:
            try:
                log.close()
            finally:
                dump(output / 'execution.json', report)


def execute(config, plan_directory, stop, scene_check, replay=None, *, return_home=False, on_observation=None):
    output=Path(plan_directory);plan=read(output/'plan.json');settings=config['execution']
    if plan.get('status')!='ready' or plan['source'].get('kind')!='live':
        raise ValueError('Only a ready live-input plan can be executed')
    ee_frame = config.get('ee_frame', 'table_center_900x600_v1')
    if (plan.get('schema')!='kaina-table-reference-plan-v1' or plan.get('ee_frame') != ee_frame
            or plan.get('command_names')!=list(KAINA_COMMAND_NAMES)):
        raise ValueError('Plan EE coordinate frame or command ordering differs')
    for path,expected in [(output/'trajectory.npz',plan['trajectory_sha256']),
                          (V4_URDF,plan['urdf_sha256']),(MODEL_SOURCE,plan['joint_contract_sha256'])]:
        if sha(path)!=expected:
            raise ValueError('Execution input changed: '+str(path))
    if not 0<=(time.time_ns()-int(plan['planned_at_ns']))/1e9<=settings['max_plan_age_seconds']:
        raise ValueError('Live plan expired; create a fresh plan')
    with np.load(output/'trajectory.npz',allow_pickle=False) as arrays:
        commands=arrays['commands'];times=arrays['time_s']
    if (commands.ndim!=2 or commands.shape[1]!=38 or len(commands)<2 or not np.isfinite(commands).all()
            or np.max(np.abs(commands))>3.14 or times.shape!=(len(commands),) or not np.isfinite(times).all()
            or times[0]!=0 or np.any(np.diff(times)<=0)):
        raise ValueError('Invalid native replay trajectory')
    speed = settings['max_speed_rad_s']
    if speed is not None and np.max(np.abs(np.diff(commands,axis=0))/np.diff(times)[:,None]) > speed + 1e-8:
        raise ValueError('Saved trajectory exceeds joint speed limit')
    solver=TablePinocchioIK(plan['robot_from_table'],config['ik'])
    scene_check()
    # Only explicit home/run enable publishing; read-only commands never arm it.
    adapter=Ros2CdrZenohAdapter({**config['zenoh'],'allow_command_publish':True,'shadow_mode':False},
                               on_observation if on_observation is not None else lambda _:None)
    stream=CommandStream(adapter,settings,stop)
    report={'status':'connecting','command_count':0,'ee_frame':ee_frame,'robot_commands_sent':False}
    log=CommandJournal(output/'execution.jsonl', solver, ee_frame)

    def save_report():
        report.update(command_count=stream.count, robot_commands_sent=bool(stream.count))
        staged = output / 'execution.json.tmp'
        dump(staged, report)
        staged.replace(output / 'execution.json')

    try:
        adapter.start();report['status']='homing'
        period=1/settings['command_hz']
        def send(target,phase,deadline):
            if stop.wait(max(0.,deadline-time.monotonic())):raise InterruptedError('Replay stopped')
            speed = home_speed(settings) if phase.startswith(('reference_start', 'return_home')) else None
            measured=stream.send(target,deadline,speed=speed)
            log.record(phase, target, measured)
        move_to_start(commands[0], settings, stop, stream, send,
                      wait_for_settle=settings.get('wait_for_home_settle', True))
        # Check the scene once more after the start move; keep the command alive.
        check_errors=[]
        def verify():
            try:scene_check()
            except Exception as exc:check_errors.append(exc)
        worker=threading.Thread(target=verify,daemon=True);worker.start()
        while worker.is_alive():send(stream.previous,'scene_recheck',time.monotonic()+period)
        if check_errors:raise check_errors[0]
        report['status']='replaying'
        if replay is not None:
            replay(commands, times, stream, send)
        else:
            origin=time.monotonic();tick=0
            while tick*period<=times[-1]+settings['settle_seconds']:
                t=min(tick*period,times[-1]);index=min(np.searchsorted(times,t,side='right')-1,len(times)-2)
                weight=np.clip((t-times[index])/(times[index+1]-times[index]),0,1)
                target=commands[index]*(1-weight)+commands[index+1]*weight
                send(target,'replay',origin+tick*period);tick+=1
        if return_home:
            if stop.is_set():
                raise InterruptedError('Replay stopped')
            report.update(status='returning_home', replay_completed=True)
            save_report()
            move_to_start(commands[0], settings, stop, stream, send, phase='return_home')
        report['status']='complete'
    except BaseException as exc:
        cause = getattr(stop, 'failure', None) or exc
        report.update(status='stopped' if isinstance(cause,(InterruptedError,KeyboardInterrupt)) else 'fault',error=str(cause))
        raise
    finally:
        report['completed_at_ns'] = str(time.time_ns())
        try:
            adapter.close()
        finally:
            try:
                log.close()
            finally:
                save_report()
