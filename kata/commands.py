"""Validate native 38-joint commands against measured feedback at the local send deadline."""
import threading
import time

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES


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
