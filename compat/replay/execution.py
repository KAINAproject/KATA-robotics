"""Bounded one-shot native execution. Used only by explicit run and home commands."""
from pathlib import Path
import logging
import threading
import time
import numpy as np
from kata.journal import CommandJournal
from kaina_policy.integrations.zenoh import Ros2CdrZenohAdapter
from tools.pointcloud_reference_baseline import dump, read, sha
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from .pinocchio_ik import TablePinocchioIK


from kata.commands import CommandStream, home_speed, joints_stationary


def move_to_start(target, settings, stop, stream, send, *, wait_for_settle=True,
                  skip_if_close=True, phase='reference_start'):
    """Move smoothly to the reference joints and verify a short or full quiet window."""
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
    else:
        duration = settings['home_min_seconds']
        if speed is not None:
            duration = max(duration, 1.875 * remaining / speed)
        origin=time.monotonic();tick=0
        while tick*period<=duration+period:
            t=min(1.,tick*period/duration);w=t**3*(10+t*(-15+6*t))
            send(current+w*(target-current),phase,origin+tick*period);tick+=1
    wait_stationary(target, settings, stop, stream, send, phase,
                    seconds=settings['settle_seconds'] if wait_for_settle else .3)


def wait_stationary(target, settings, stop, stream, send, phase, *, seconds):
    period = 1. / settings['command_hz']
    tolerance = settings.get('home_tolerance_rad', .05)
    timeout = settings.get('home_settle_timeout_seconds', 10.)
    settle_deadline = None if timeout is None else time.monotonic() + timeout
    samples = []
    after = time.monotonic_ns()
    while True:
        if stop.is_set():
            raise InterruptedError('Replay stopped')
        measured, stamp = stream.feedback_sample()
        now = time.monotonic()
        if stamp > after and joints_stationary(samples, stamp, measured, seconds=seconds,
                                               spread_rad=settings.get('return_stationary_spread_rad', .01),
                                               hz=settings['command_hz']):
            error = np.abs(measured - target)
            worst = int(np.argmax(error))
            if error[worst] > tolerance:
                logging.warning("%s で静止。%s の誤差 %.3f rad（目安 %.3f rad）", phase,
                                KAINA_COMMAND_NAMES[worst], error[worst], tolerance)
            return
        if settle_deadline is not None and now >= settle_deadline:
            raise RuntimeError(f"{phase} の後に関節実測の静止を確認できませんでした")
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
            while tick <= int(np.ceil(times[-1] / period)):
                t=min(tick*period,times[-1]);index=min(np.searchsorted(times,t,side='right')-1,len(times)-2)
                weight=np.clip((t-times[index])/(times[index+1]-times[index]),0,1)
                target=commands[index]*(1-weight)+commands[index+1]*weight
                send(target,'replay',origin+tick*period);tick+=1
        wait_stationary(stream.previous, settings, stop, stream, send, 'replay', seconds=settings['settle_seconds'])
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
