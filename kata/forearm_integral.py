"""Session-scoped arm tracking compensation and forearm feedback protection."""
import math

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES


ARM_NAMES = tuple(side + "_" + axis for side in ("right", "left")
                  for axis in ("shoulder_pitch", "shoulder_roll", "upperarm", "elbow",
                               "forearm", "wrist_pitch", "wrist_yaw"))


class ArmIntegral:
    """One accumulator per axis. Only fresh, slowly moving samples can change it."""
    def __init__(self, settings, limits):
        overrides = settings.get("joints", {})
        if set(overrides) - set(ARM_NAMES):
            raise ValueError("Unknown arm integral joint")
        self.indices = [KAINA_COMMAND_NAMES.index(name) for name in ARM_NAMES]
        rows = [dict(settings, **overrides.get(name, {})) for name in ARM_NAMES]
        self.gain, limit, rate = np.array([[row[k] for k in ("gain_per_s", "limit_deg", "rate_deg_s")]
                                          for row in rows], float).T
        params = np.array([self.gain, limit, rate])
        if not np.isfinite(params).all() or (params < 0).any() or (params > [[1], [5], [1]]).any():
            raise ValueError("Invalid arm integral gain, limit or rate")
        self.limit, self.rate = np.deg2rad([limit, rate])
        self.low, self.high = np.array([limits.get(name, (-3.14, 3.14)) for name in ARM_NAMES], float).T
        if not np.all((-3.14 <= self.low) & (self.low < self.high) & (self.high <= 3.14)):
            raise ValueError("Invalid arm joint limits")
        self.bias = np.zeros(len(ARM_NAMES))
        self.sample = None
        self.pause_until = np.zeros(len(ARM_NAMES), dtype=np.int64)

    def apply(self, nominal, measured, stamp, previous):
        goal, actual = nominal[self.indices], measured[self.indices]
        if np.any((goal < self.low) | (goal > self.high)):
            raise RuntimeError("Nominal arm command outside joint limits")
        if self.sample is None or stamp > self.sample[0]:
            if self.sample is not None:
                last, old, observed = self.sample
                dt = (stamp - last) * 1e-9
                if dt <= .1:
                    error = goal - actual
                    slow = np.maximum(abs(goal-old), abs(actual-observed)) <= math.radians(2)*dt
                    persistent = (error*(old-observed) > 0) & (abs(error) > math.radians(.5))
                    tracking = abs(previous[self.indices]-actual) <= math.radians(9)
                    delta = np.clip(self.gain*error, -self.rate, self.rate)*dt
                    # A repeat between two moving waypoints must not look like a hold.
                    self.pause_until[~slow | ~tracking] = stamp + 100_000_000
                    self.bias += np.where(persistent & (stamp >= self.pause_until), delta, 0.)
            self.sample = stamp, goal, actual
        # Discard saturated bias so it cannot reappear when leaving a joint limit.
        self.bias = np.clip(self.bias, np.maximum(-self.limit, self.low-goal),
                            np.minimum(self.limit, self.high-goal))
        sent = nominal.copy()
        sent[self.indices] = np.clip(goal+self.bias, self.low, self.high)
        return sent


# Channel names are shared with Robot I/O, including the hyphen in cup labels.
FOREARM = {"right-cup_dp3": 4, "left-cup_dp3": 23, "kettle_dp3": 23,
           "chasen_dp3": 4, "chakin_dp3": 4, "caddy_dp3": 4}


class ForearmGuard:
    """Check fresh feedback before publishing, including repeats and holds."""
    def __init__(self, stream, index=4):
        self.index = index
        self.side = "左" if index == 23 else "右"
        self.stream = stream
        self.samples = []

    def __call__(self, measured):
        stamp = self.stream.last_check[0]
        angle = measured[self.index]
        if self.samples and stamp <= self.samples[-1][0]:
            return
        # Allow encoder noise plus the commanded speed envelope. Check
        # multiple windows so a release spread over several samples trips too.
        self.samples = [(t,q) for t,q in self.samples if stamp-t <= 100_000_000]
        for t, q in self.samples:
            if abs(angle-q) > math.radians(.8) + .5*(stamp-t)*1e-9:
                raise RuntimeError(f"{self.side}前腕の実測角度が急変したため送信停止")
        self.samples.append((stamp, angle))
