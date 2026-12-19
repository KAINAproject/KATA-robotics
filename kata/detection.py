"""Retry only ambiguous or missing targets, using a fresh acquisition for each attempt."""

import logging
from threading import Event, Lock


class RunSignal(Event):
    """Wake the command loop immediately, preserving the cause of a worker fault."""
    def __init__(self, on_failure=None):
        super().__init__()
        self.on_failure = on_failure
        self._cause_lock = Lock()
        self.failure = None

    def fail(self, error):
        with self._cause_lock:
            if self.is_set():
                return
            self.failure = error
            self.set()
        if self.on_failure:
            self.on_failure()


class NoTarget(ValueError):
    """A valid observation did not uniquely identify the requested target."""


class TargetNotDetected(RuntimeError):
    code = "target_not_detected"

    def __init__(self, source, attempts, *, message=None):
        self.source = source
        self.attempts = attempts
        super().__init__(message or f"{source}で対象物を検出できませんでした（{attempts}回）。")


class GraspNotConverged(RuntimeError):
    code = "grasp_not_converged"


class MotionCheckFailed(RuntimeError):
    code = "motion_preflight_failed"


class ObservationUnavailable(RuntimeError):
    code = "observation_unavailable"


def find_target(source, attempts, after_ns, stop, acquire, evaluate, *, recover=None, on_miss=None, on_exhausted=None):
    """Retry fresh observations, then let recover handle the last miss before stopping the run."""
    if type(attempts) is not int or attempts < 1:
        raise ValueError("detection_attempts must be a positive integer")
    cutoff = after_ns
    for attempt in range(1, attempts + 1):
        if stop.is_set():
            raise InterruptedError("停止しました")
        timestamp, sample = acquire(cutoff)
        if timestamp <= cutoff:
            raise ObservationUnavailable(f"{source}の観測時刻が更新されませんでした")
        if stop.is_set():
            raise InterruptedError("停止しました")
        try:
            result = evaluate(sample)
        except NoTarget as exc:
            miss = exc
            if on_miss:
                on_miss(attempt, sample, exc)
            cutoff = timestamp
            continue
        if stop.is_set():
            raise InterruptedError("停止しました")
        return sample, result
    if stop.is_set():
        raise InterruptedError("停止しました")
    if recover is not None:
        attempts += 1
        try:
            recovered = recover(sample)
        except NoTarget as exc:
            miss = exc
        else:
            if stop.is_set():
                raise InterruptedError("停止しました")
            return recovered
    if stop.is_set():
        raise InterruptedError("停止しました")
    if on_exhausted is not None:
        return on_exhausted(sample, miss)
    if source.startswith("D435"):
        logging.warning("%s: %s", source, miss)
    error = TargetNotDetected(source, attempts)
    stop.fail(error)
    raise error from miss


def wrist_target(client, side, solver, after_ns, stop, timeout, attempts):
    def acquire(cutoff):
        history = client.observations.history(cutoff + 1, stop, timeout=timeout)
        if history is None:
            raise ObservationUnavailable(f"{side}手の同期画像と関節状態を取得できませんでした")
        return history[-1].monotonic_ns, history

    def evaluate(history):
        action, response, palms = client.infer_history(side, history, solver)
        if response["status"] == "target_not_visible":
            raise NoTarget(side)
        if action is None:
            raise ValueError("Wrist policy returned no action for a visible target")
        return action, response, palms

    return find_target(f"手首DP（{side}）", attempts, after_ns - 1, stop, acquire, evaluate)
