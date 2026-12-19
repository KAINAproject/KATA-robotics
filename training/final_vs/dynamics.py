"""Does a scripted plant reproduce past measured FK when driven by real commands?
Score the final 1 s of each eligible DP3 trace, no cross-episode pairing.
"""

import json
from pathlib import Path

import numpy as np
from common import ROOT, read, sha
from replay import TablePinocchioIK


def main():
    solver = TablePinocchioIK(np.eye(4))
    checks = []
    for r in read(Path("handoffs.json")):
        run_id, step = r["key"].rsplit("-step-", 1)
        root = ROOT / "runs" / run_id
        name = r["name"]
        path = root / ("step-" + step) / (name + "-dp3.json")
        trace = [x for x in read(path) if "contact_error_m" in x]
        start = trace[0]["ns"]
        end = trace[-1]["ns"]
        io = root / "robot-io.jsonl"
        assert sha(io) == r["source"]
        if end - start < 1000000000:
            continue
        data = [json.loads(s) for s in io.read_text().splitlines()]
        rows = [
            a
            for a in data
            if a.get("measured")
            and a.get("command")
            and a.get("measured_ns")
            and start - 50000000 <= int(a["monotonic_ns"]) <= end
        ]
        stamps = np.array([int(a["monotonic_ns"]) for a in rows])
        times = end - np.arange(10, -1, -1) * 100000000
        idx = [np.argmin(abs(stamps - t)) for t in times]
        if np.max(abs(stamps[idx] - times)) > 30000000:
            continue
        a = np.array([rows[i]["command"] for i in idx])
        q = np.array([rows[i]["measured"] for i in idx])
        hand = int(name == "kettle")
        xyz = lambda z, hand=hand: solver.forward(z)[hand, :3, 3]
        y = np.array([xyz(x) for x in q])
        stats = {}
        for mode in ("stationary", "command", "constant", "lag", "relax"):
            p = q[0].copy()
            bias = p - a[0]
            guesses = []
            for t, u in enumerate(a[1:]):
                gain, scale = {
                    "stationary": (0, 0),
                    "command": (1, 0),
                    "constant": (1, 1),
                    "lag": (0.35, 0.5 + 0.5 * 0.85 ** (t + 1)),
                    "relax": (0.6, 0.8 ** (t + 1)),
                }[mode]
                p = p + gain * (u + bias * scale - p)
                guesses.append(xyz(p))
            err = np.linalg.norm(np.stack(guesses) - y[1:], axis=1) * 1000
            stats[mode] = {"mm": err.tolist(), "mean": err.mean(), "end": err[-1]}
        checks.append({"key": r["key"], "name": name, "stats": stats})
    Path("dynamics.json").write_text(json.dumps(checks, indent=2))
    for name in ["all", "chasen", "kettle", "chakin", "caddy"]:
        group = [r for r in checks if name == "all" or r["name"] == name]
        if not group:
            continue
        print(name, len(group))
        for k in checks[0]["stats"]:
            err = np.array([x["stats"][k]["end"] for x in group])
            print(
                k,
                "mean / median / p95",
                np.round([err.mean(), np.median(err), np.percentile(err, 95)], 2),
            )


if __name__ == "__main__":
    main()
