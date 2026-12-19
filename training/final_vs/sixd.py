"""Bounded local 6D sensitivity test on matched poses. The driver is never imported."""

import json
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, config, read
from replay import ARM_INDICES, TablePinocchioIK
from scipy.spatial.transform import Rotation
from servo import cap


def rollout(solver, d, row, baseline, angle_enabled, brake):
    key = row["key"]
    name = key.split("-")[0]
    h = int(name == "kettle")
    arm = ARM_INDICES[h]
    ax = d["axes"]
    normal = ax[:, 2]
    center = d["origin"]
    goal = center + ax @ (np.array(row["xyz" if brake else "prior"]) / 1000)
    q = np.array(baseline["history"][0]["q"])
    u = np.array(baseline["history"][0]["u"])
    bias = q - u
    init = solver.forward(u)[h]
    measured = solver.forward(q)[h]
    rv = ax @ row["rotation"] if angle_enabled else np.zeros(3)
    rot = Rotation.from_rotvec(rv).as_matrix() @ measured[:3, :3]
    record = np.load(Path(baseline["split"]) / (key + "-all.npz"))
    target = solver.forward(d["q"][int(record["preclose"])])[h]
    floor = config[name + "_dp3"].get("min_ee_height_m")
    offset = -float(record["floor"]) / 1000 - center @ normal
    if floor is not None:
        goal += normal * max(0.0, floor + 0.002 - offset - goal @ normal)
    history = []
    status = "timeout"
    norm = np.linalg.norm
    for t in range(41):
        P = solver.forward(q)[h]
        C = solver.forward(u)[h]
        x, c = P[:3, 3], C[:3, 3]
        height = x @ normal + offset
        angle = Rotation.from_matrix(rot @ P[:3, :3].T).as_rotvec()
        history.append(
            {
                "x": x.tolist(),
                "u": u.tolist(),
                "q": q.tolist(),
                "mm": norm(x - target[:3, 3]) * 1000,
                "error_mm": norm(x - goal) * 1000,
                "height": height,
                "rot_err": np.rad2deg(norm(angle)),
                "deg": np.rad2deg(
                    Rotation.from_matrix(target[:3, :3] @ P[:3, :3].T).magnitude()
                ),
            }
        )
        if t >= 3:
            hist = history[-4:]
            recent = np.array([r["x"] for r in hist])
            if (
                max(r["error_mm"] for r in hist) <= 5
                and max(r["rot_err"] for r in hist) <= 2
                and norm(recent[:, None] - recent, axis=-1).max() <= 0.0015
                and (floor is None or min(r["height"] for r in hist) >= floor)
            ):
                status = "settled"
                break
        if t == 40:
            break
        desired = goal + cap(c - x, 0.020)
        ch = c @ normal + offset
        if floor is not None:
            desired += normal * max(0.0, floor + 0.0004 - desired @ normal - offset)
        dx = cap(0.6 * (desired - c), 0.0025)
        if floor is not None and min(ch, height) < floor:
            dx = normal * min(0.0025, floor + 0.0004 - min(ch, height))
        dr = cap(0.5 * angle, 0.030)
        J = solver.jacobian(u, h)
        candidates = []
        for w in (0.01, 0.04, 0.08):
            A = J.copy()
            A[3:] *= w
            dq = np.linalg.solve(
                A.T @ A + 0.008**2 * np.eye(7), A.T @ np.r_[dx, dr * w]
            )
            dq *= min(1.0, 0.045 / max(abs(dq).max(), 1e-10))
            for s in (1.0, 0.5, 0.25):
                trial = u.copy()
                trial[arm] += s * dq
                if abs(trial[arm]).max() > 3.14:
                    continue
                T = solver.forward(trial)[h]
                trans = T[:3, 3] - c
                da = Rotation.from_matrix(T[:3, :3] @ C[:3, :3].T).as_rotvec()
                if (
                    norm(trans) > 0.00255
                    or norm(da) > 0.035
                    or norm(T[:3, 3] - init[:3, 3]) > 0.048
                ):
                    continue
                if (
                    floor is not None
                    and T[:3, 3] @ normal + offset < min(floor, ch) - 1e-6
                ):
                    continue
                candidates.append(
                    (norm(dx - trans) ** 2 + 0.045**2 * norm(dr - da) ** 2, trial)
                )
        for _, trial in sorted(candidates, key=lambda a: a[0]):
            samples = np.array(
                [solver.forward(u + (trial - u) * k / 5)[h, :3, 3] for k in range(1, 6)]
            )
            if (
                floor is not None
                and min(samples @ normal + offset) < min(ch, floor) - 1e-6
            ):
                continue
            if np.max(norm(samples - c, axis=1)) > 0.00255:
                continue
            u = trial
            break
        else:
            status = "ik_or_height"
            break
        q += 0.35 * (u + (0.5 + 0.5 * 0.85 ** (t + 1)) * bias - q)
    return {
        "key": key,
        "brake": brake,
        "angle_enabled": angle_enabled,
        "status": status,
        "history": history,
    }


if __name__ == "__main__":
    solver = TablePinocchioIK(
        np.eye(4), read(ROOT / "library/profiles/sadocomplete.json")["ik"]
    )
    for split in ("dev", "test"):
        folder = Path(split)
        base = {
            r["key"]: r
            for r in read(folder / "joined.json")
            if r["role"] == "vs" and r["plant"] == "lag"
        }
        out = []
        for r in read(folder / "pose.json"):
            name, ep = r["key"].split("-")
            data = np.load(ROOT / "runs" / DIRS[name] / f"dataset/{ep}.npz")
            for enable, brake in [(False, False), (True, False), (True, True)]:
                out.append(
                    rollout(
                        solver,
                        data,
                        r,
                        dict(base[r["key"]], split=split),
                        enable,
                        brake,
                    )
                )
        (folder / "sixd.json").write_text(json.dumps(out))
        for enable, brake in [(False, False), (True, False), (True, True)]:
            for name in ["all", *DIRS]:
                group = [
                    r
                    for r in out
                    if (name == "all" or r["key"].startswith(name + "-"))
                    and r["angle_enabled"] == enable
                    and r["brake"] == brake
                ]
                print(
                    split,
                    enable,
                    brake,
                    name,
                    *(
                        round(np.mean([r["history"][-1][k] for r in group]), 2)
                        for k in ("mm", "deg")
                    ),
                    sum(r["status"] == "settled" for r in group),
                    sum(r["history"][-1]["mm"] <= 10 for r in group),
                )
