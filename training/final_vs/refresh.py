"""Sequential shadow replay. Continue updating the visual goal after activation.
Uses measured history only. An acceptance is a diagnostic event, not a grasp.
"""

import json
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, read


def decide(events, stamps, measured, floor, normal, offset):
    accepted = {}
    live = []
    for i in range(1, len(events)):
        r = events[i]
        if not r["vs"]:
            continue
        x = np.asarray(r["xyz_m"])
        if floor is not None:
            x = x + max(0.0, floor + 0.002 - x @ normal - offset) * normal
        live.append((i, x))
        if len(live) < 3:
            continue
        goals = np.array([p[1] for p in live[-3:]])
        positions = measured[i - 2 : i + 1]
        fused = np.median(goals, axis=0)
        gap = np.linalg.norm(fused - positions[-1])
        drift = np.linalg.norm(goals[:, None] - goals, axis=-1).max()
        spread = np.linalg.norm(positions[:, None] - positions, axis=-1).max()
        valid = all(e["wrist_valid"] for e in events[i - 2 : i + 1])
        for mode, ok in {
            "update3": True,
            "stable": drift < 0.010 and gap <= 0.010 and spread <= 0.010 and valid,
            "tight": drift <= 0.005 and gap <= 0.005 and spread <= 0.005 and valid,
            "motion_only": spread <= 0.005,
        }.items():
            if (
                mode not in accepted
                and ok
                and (floor is None or min(positions @ normal + offset) >= floor)
            ):
                accepted[mode] = {
                    "i": i,
                    "goal": fused.tolist(),
                    "spread_mm": spread * 1000,
                    "drift_mm": drift * 1000,
                    "gap_mm": gap * 1000,
                }
    return accepted


def main():
    shadow = read(Path("shadow.json"))
    for split in ["dev", "test"]:
        out = Path(split)
        rows = []
        for row in shadow["runs"]:
            if row["split"] != split:
                continue
            key = row["key"]
            name, ep = key.split("-")
            d = np.load(ROOT / "runs" / DIRS[name] / f"dataset/{ep}.npz")
            a = np.load(out / (key + "-all.npz"))
            g = d["origin"]
            R = d["axes"]
            xyz = lambda x, g=g, R=R: g + x * 0.001 @ R.T
            gt = xyz(a["target"])
            normal = R[:, 2]
            offset = -a["floor"] * 0.001 - g @ normal
            floor = read(ROOT / "library/tasks/sadocompletev2.7.json")[
                name + "_dp3"
            ].get("min_ee_height_m")
            p = xyz(a["hold"])
            events = decide(row["trace"], a["stamp"], p, floor, normal, offset)
            for event in events.values():
                i = event["i"]
                start = row["switch"]
                event.update(
                    early=bool(i < row["preclose"]),
                    delta_ms=(a["stamp"][i] - a["stamp"][row["preclose"]]) / 1e6,
                    new_mm=1000 * np.linalg.norm(gt - event["goal"]),
                    hold_mm=1000 * np.linalg.norm(gt - p[i]),
                    old_mm=1000 * np.linalg.norm(gt - row["trace"][start]["xyz_m"]),
                    dp3_mm=1000 * np.linalg.norm(gt - xyz(a["dp3_4"][i])),
                )
            rows.append({"key": key, "events": events})
        (out / "refresh.json").write_text(json.dumps(rows, indent=2))
        for mode in ["update3", "motion_only", "stable", "tight"]:
            for name in ["all", *DIRS]:
                group = [
                    r["events"][mode]
                    for r in rows
                    if (name == "all" or r["key"].startswith(name + "-"))
                    and mode in r["events"]
                    and r["events"][mode]["early"]
                ]
                if not group:
                    continue
                print(
                    split,
                    mode,
                    name,
                    len(group),
                    *[
                        round(np.mean([r[k] for r in group]), 2)
                        for k in ("old_mm", "new_mm", "hold_mm", "dp3_mm", "delta_ms")
                    ],
                    sum(r["new_mm"] <= 10 for r in group),
                )


if __name__ == "__main__":
    main()
