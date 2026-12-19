"""Validate native 38-joint commands against measured feedback at the local send deadline."""
import logging
import threading
import time

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES


class CommandStream:
    def __init__(self, adapter, settings, stop=None, *, check_tracking=True, integral=None):
        self.adapter = adapter
        self.settings = settings
        self.stop = stop if stop is not None else threading.Event()
        self.check_tracking = check_tracking
        self.tracking_warning = False
        self.previous = None
        self.nominal = None
        self.integral = integral
        self.last_check = None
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

    def send(self, command, deadline, speed=None, measured_guard=None):
        self.last_check = None
        if self.stop.is_set():
            raise InterruptedError('Replay stopped')
        if time.monotonic() - deadline > self.settings['max_lag_seconds']:
            raise RuntimeError('Control deadline missed; no catch-up commands sent')
        measured, stamp = self.feedback_sample()
        q = np.asarray(command, float)
        self.last_check = (stamp, measured, self.previous, q)
        if q.shape != (38,) or not np.isfinite(q).all() or np.max(np.abs(q)) > 3.14:
            raise RuntimeError('Command contains invalid joint angles')
        nominal = q
        if self.integral is not None:
            q = self.integral.apply(nominal, measured, stamp, self.previous)
            self.last_check = (stamp, measured, self.previous, q)
            if not np.isfinite(q).all() or np.max(np.abs(q)) > 3.14:
                raise RuntimeError("Invalid compensated joint angles")
        if measured_guard is not None:
            measured_guard(measured)
        previous = measured if self.previous is None else self.previous
        if self.check_tracking:
            tracking_error = np.abs(previous-measured)[self.tracking_indices]
            outside = np.max(tracking_error) > self.settings['tracking_error_rad']
            if outside and not self.tracking_warning:
                index = self.tracking_indices[int(np.argmax(tracking_error))]
                logging.warning("関節追従誤差 %s %.3f rad（指令 %.3f、実測 %.3f）",
                                KAINA_COMMAND_NAMES[index], tracking_error.max(), previous[index], measured[index])
            self.tracking_warning = outside
        speed = speed if speed is not None else self.settings['max_speed_rad_s']
        if speed is not None and np.max(np.abs(q-previous)) > speed / self.settings['command_hz'] + 1e-6:
            raise RuntimeError('Joint command speed exceeded')
        if self.stop.is_set():
            raise InterruptedError('Replay stopped')
        result = self.adapter.publish_action(q.tolist())
        if result.get('published') is not True:
            raise RuntimeError('Native command was not published')
        self.nominal = nominal.copy()
        self.previous = q.copy()
        self.count += 1
        return measured


def home_speed(settings):
    return min((v for v in (settings['max_speed_rad_s'], settings['home_max_speed_rad_s']) if v is not None), default=None)


def joints_stationary(samples, stamp, measured, *, seconds, spread_rad, hz):
    """Use distinct feedback timestamps and the full range of each monitored joint."""
    if not np.isfinite(measured).all() or not (seconds > 0 and spread_rad > 0 and hz > 0):
        raise ValueError("Invalid joint stillness measurement or settings")
    if samples and stamp <= samples[-1][0]:
        return False
    if samples and stamp - samples[-1][0] > 3e9 / hz:
        samples.clear()
    samples.append((stamp, np.array(measured, copy=True)))
    duration = round(seconds * 1e9)
    while len(samples) > 3 and stamp - samples[1][0] >= duration:
        samples.pop(0)
    return (len(samples) >= 3 and stamp - samples[0][0] >= duration and
            bool(np.ptp([row for _, row in samples], axis=0).max() <= spread_rad))
