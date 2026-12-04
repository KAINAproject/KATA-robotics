"""Timed reference segments and command holding during computation."""
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np


def smoothstep(u):
    u = np.clip(np.asarray(u, np.float64), 0, 1)
    return u ** 3 * (10 + u * (-15 + 6 * u))


def play_segment(send, phase, commands, times, settings, settle=0., *, phase_windows=(), until=None):
    if hasattr(send, "segment"):
        return send.segment(phase, commands, times, settle=settle, until=until)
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
    with ThreadPoolExecutor(max_workers=1) as worker:
        result = worker.submit(work)
        while not result.done():
            send(joints, phase, time.monotonic() + 1. / command_hz)
        return result.result()
