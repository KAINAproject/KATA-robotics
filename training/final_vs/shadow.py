"""Read-only switch and terminal target estimator. No robot client or actuation API.

Use Shadow(run_dir, name, origin, axes) once per grasp. Feed the clear scene
first, then synchronized measurements at 10 Hz. Cloud coordinates are in
the fixed DP3 object frame. Positions and poses returned are in the v4 root.
"""

import json
import time
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, read, sha
from gate import distance
from memory import history
from servo import features, matrix, predict
from terminal import Terminal


class Shadow:
    def __init__(self, folder, name, origin, axes):
        frozen = read(folder / "frozen.json")
        self.choice = frozen["switch_model"][name]
        self.threshold = frozen["threshold_mm"]
        self.minimum = frozen["history"]
        self.needed = frozen["consecutive"]
        self.count = 0
        self.hits = 0
        self.switched = False
        base = folder / "dev"
        for filename, digest in frozen["training"][name].items():
            if sha(base / filename) != digest:
                raise ValueError("changed weights: " + filename)
        self.terminal = Terminal(base / (name + "-memory.npz")).start(origin, axes)
        self.linear = dict(np.load(base / (name + ".npz"), allow_pickle=False))
        self.gate = dict(np.load(base / (name + "-range.npz"), allow_pickle=False))

    def update(self, stamp_ns, palm, cloud, rgb, rgb_ns):
        if self.terminal.rows and not 0 < stamp_ns - self.terminal.rows[-1][0]:
            raise ValueError("non-increasing time")
        # The long interval between reference and first approach is intentional.
        if self.count > 1 and stamp_ns - self.terminal.rows[-1][0] > 250000000:
            raise ValueError("stale motion history; restart with an unobstructed frame")
        memory = self.terminal.update(stamp_ns, palm, cloud, rgb, rgb_ns)
        self.count += 1
        if memory is None:
            return None
        t, p, r, d, w, good = map(np.stack, zip(*self.terminal.rows))
        center = self.terminal.model["origin"]
        axes = self.terminal.model["axes"]
        f = features(p, r, center, d, w, t, good)
        history(f)
        remaining = distance(
            f, str(self.gate["keys"]), str(self.gate["kind"]), self.gate
        )[-1]
        self.hits = self.hits + 1 if remaining <= self.threshold else 0
        first = (
            not self.switched
            and self.count - 1 >= self.minimum
            and self.hits >= self.needed
        )
        self.switched = self.switched or first
        target = memory
        if first and self.choice == "chosen":
            x = matrix(f, str(self.linear["keys"]))[-1]
            local = predict(self.linear, x)
            if str(self.linear["mode"]) == "delta":
                local += f["p"][-1]
            target = center + axes @ (local / 1000)
        if not np.isfinite(target).all() or not np.isfinite(remaining):
            raise ValueError("invalid estimate")
        return {
            "stamp_ns": int(stamp_ns),
            "range_mm": float(remaining),
            "switch": bool(first),
            "vs": self.switched,
            "wrist_valid": bool(good[-1]),
            "xyz_m": target.tolist(),
        }


def audit(folder):
    runs = []
    latency = []
    for split in ("dev", "test"):
        for h in read(folder / "frozen.json")["training"].values():
            for filename, digest in h.items():
                assert sha(folder / split / filename) == digest
        for item in read(folder / split / "gate.json"):
            key = item["key"]
            name, ep = key.split("-")
            d = dict(np.load(ROOT / "runs" / DIRS[name] / f"dataset/{ep}.npz"))
            w = dict(np.load(folder / "wrist" / (key + ".npz")))
            a = np.load(folder / split / (key + "-all.npz"))
            policy = Shadow(folder, name, d["origin"], d["axes"])
            buf = []
            # Process the full recording without preclose, future time, or episode ID as features.
            for i, t in enumerate(d["timestamp_ns"]):
                pose = np.eye(4)
                R = d["axes"]
                y = d["action"][i].astype(float)
                pose[:3, 3] = d["origin"] + R @ y[:3]
                pose[:3, :3] = R @ np.column_stack(
                    [y[3:6], y[6:9], np.cross(y[3:6], y[6:9])]
                )
                tic = time.perf_counter()
                row = policy.update(
                    t, pose, d["point_cloud"][i], w["rgb"][i], w["stamp"][i]
                )
                latency.append((time.perf_counter() - tic) * 1000)
                buf.append(row)
            n = int(a["preclose"])
            pre = buf[1:n]
            np.testing.assert_allclose(
                [r["range_mm"] for r in pre], item["trace"][1:], atol=1e-5
            )
            hits = [i for i, r in enumerate(buf) if r and r["switch"]]
            i = hits[0] if hits else None
            expected = item["switch"].get("25", {}).get("i")
            assert (i if i is not None and i < n else None) == expected
            for j in range(1, n):
                k = policy.choice if j == expected else "memory"
                np.testing.assert_allclose(
                    buf[j]["xyz_m"], d["origin"] + R @ (a[k][j] / 1000), atol=1e-7
                )
            runs.append(
                {"key": key, "split": split, "switch": i, "preclose": n, "trace": buf}
            )
            print(key, i, n, flush=True)
    (folder / "shadow.json").write_text(
        json.dumps(
            {
                "runs": runs,
                "n": len(latency),
                "p50_ms": float(np.median(latency)),
                "p95_ms": float(np.percentile(latency, 95)),
                "max_ms": max(latency),
            }
        )
    )


if __name__ == "__main__":
    audit(Path.cwd())
