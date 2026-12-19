"""Causal, offline-only terminal estimator. No dependency on episode length or finger labels."""

import numpy as np
from memory import estimate, history
from servo import features


class Terminal:
    def __init__(self, model):
        self.model = dict(np.load(model, allow_pickle=False))
        self.keys = str(self.model["keys"])
        self.kind = str(self.model["kind"])
        self.shrink = float(self.model["shrink"])
        self.rows = []

    def update(self, stamp_ns, palm, cloud, rgb, rgb_ns):
        """First call stores the unobstructed D435 frame. xyz in m; timestamps in ns."""
        m = self.model
        center, axes = m["origin"], m["axes"]
        if self.rows and stamp_ns <= self.rows[-1][0]:
            raise ValueError("stale depth")
        if (
            palm.shape != (4, 4)
            or cloud.shape != (1024, 3)
            or not np.isfinite(palm).all()
            or not np.isfinite(cloud).all()
        ):
            raise ValueError("invalid geometry")
        valid = 0 < rgb_ns <= stamp_ns and stamp_ns - rgb_ns <= 75000000
        if rgb_ns > stamp_ns:
            raise ValueError("future wrist")
        if not valid:
            rgb = np.zeros((144, 256, 3), np.uint8)
        if rgb.shape != (144, 256, 3) or rgb.dtype != np.uint8:
            raise ValueError("invalid wrist RGB")
        self.rows.append(
            (
                stamp_ns,
                (palm[:3, 3] - center) @ axes,
                axes.T @ palm[:3, :3],
                cloud,
                rgb,
                valid,
            )
        )
        if len(self.rows) == 1:
            return None
        if len(self.rows) > 8:
            self.rows.pop(1)
        t, p, r, d, w, good = map(np.stack, zip(*self.rows))
        f = features(p, r, center, d, w, t, good)
        history(f)
        xyz = estimate(f, m, self.keys, self.kind, self.shrink)[-1]
        return center + axes @ (xyz * 0.001)

    def start(self, origin, axes):
        origin, axes = np.array(origin), np.array(axes)
        if (
            origin.shape != (3,)
            or axes.shape != (3, 3)
            or not np.isfinite(origin).all()
            or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5)
            or np.linalg.det(axes) < 0.999
        ):
            raise ValueError("invalid object frame")
        self.model.update(origin=origin, axes=axes)
        self.rows = []
        return self
