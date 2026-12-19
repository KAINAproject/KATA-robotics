"""Sensitivity study using Pinocchio FK and the actual recorded joint following errors.
No robot driver. Motion response is hypothetical; these are not observed new grasps.
"""

import json
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, config, read
from policies.reference_replay.pinocchio_ik import (
    ARM_INDICES,
    IKError,
    TablePinocchioIK,
)
from scipy.spatial.transform import Rotation
from servo import cap, correction
from soft import solve_step

NORM = np.linalg.norm


def track(solver, row, mode, plant):
    name = row["name"]
    h = int(name == "kettle")
    arm = ARM_INDICES[h]
    u, q = np.array(row["u"]), np.array(row["q"])
    bias = q - u
    normal = np.array(row["normal"])
    offset = row["offset"]
    goal = np.array(row["target_m"])
    floor = config[name + "_dp3"].get("min_ee_height_m")
    target = goal.copy()
    if floor is not None:
        target += normal * max(0.0, floor + 0.002 - (goal @ normal + offset))
    tolerance = 0.005
    history = []
    status = "timeout"
    init = solver.forward(u)[h]
    for tick in range(41):
        c = solver.forward(u)[h]
        p = solver.forward(q)[h]
        height = float(p[:3, 3] @ normal + offset)
        err = NORM(p[:3, 3] - target)
        history.append(
            {
                "tick": tick,
                "raw_mm": 1000 * NORM(p[:3, 3] - goal),
                "error_mm": 1000 * err,
                "height_mm": 1000 * height,
                "angle_deg": np.rad2deg(
                    Rotation.from_matrix(init[:3, :3] @ c[:3, :3].T).magnitude()
                ),
                "planar_mm": 1000
                * NORM((p[:3, 3] - goal) - normal * ((p[:3, 3] - goal) @ normal)),
                "xyz_m": p[:3, 3].tolist(),
                "command_m": c[:3, 3].tolist(),
                "q": q.tolist(),
                "u": u.tolist(),
            }
        )
        if (
            len(history) > 3
            and max(a["error_mm"] for a in history[-4:]) <= tolerance * 1000
        ):
            recent = np.array([a["xyz_m"] for a in history[-4:]])
            if (
                floor is None
                or min(a["height_mm"] for a in history[-4:]) >= 1000 * floor
            ) and NORM(recent[:, None] - recent, axis=-1).max() <= 0.0015:
                status = "settled"
                break
        if tick == 40:
            break
        if mode == "hold":
            xyz = c[:3, 3]
        elif mode == "position":
            xyz = c[:3, 3] + cap(target - c[:3, 3], 0.0025)
        else:
            xyz = correction(
                p[:3, 3],
                c[:3, 3],
                target,
                normal,
                height,
                floor,
                step=0.0025,
                budget=0.020,
            )
        if NORM(xyz - init[:3, 3]) > 0.048:
            status = "travel_limit"
            break
        if mode.startswith("soft"):
            # Project the desired command onto the safe side of the table. Correct
            # horizontal error even when a vertical bias cannot be compensated.
            if floor is not None:
                dh = c[:3, 3] @ normal + offset
                desired = target + cap(c[:3, 3] - p[:3, 3], 0.020)
                desired += normal * max(
                    0.0, floor + 0.0004 - (desired @ normal + offset)
                )
                xyz = c[:3, 3] + cap(0.65 * (desired - c[:3, 3]), 0.0025)
                if height < floor or dh < floor:
                    xyz = c[:3, 3] + normal * min(
                        0.0025, floor + 0.0004 - min(height, dh)
                    )
            if (
                tick >= 5
                and err > 0.005
                and NORM(p[:3, 3] - history[-6]["xyz_m"]) < 0.0005
            ):
                status = "stalled"
                break
            trial = solve_step(
                solver,
                u,
                h,
                xyz,
                init[:3, :3],
                np.deg2rad(float(mode[4:])),
                normal,
                floor,
                offset,
            )
            if trial is None:
                status = "ik_or_height"
                break
            u = trial
        else:
            # Preserve the initial commanded orientation. Back off step if full IK fails.
            for factor in (1.0, 0.5, 0.25):
                pose = init.copy()
                pose[:3, 3] = c[:3, 3] + factor * (xyz - c[:3, 3])
                try:
                    trial = solver.solve(pose, u, u, h, position_tolerance_m=0.00025)[0]
                except IKError:
                    continue
                step = trial - u
                trial = u + step * min(1.0, 0.045 / max(abs(step[arm]).max(), 1e-12))
                samples = np.array(
                    [
                        solver.forward(u + j * (trial - u) / 5)[h, :3, 3]
                        for j in range(1, 6)
                    ]
                )
                if (
                    floor is not None
                    and min(samples @ normal + offset)
                    < min(c[:3, 3] @ normal + offset, floor) - 1e-6
                ):
                    continue
                if np.max(NORM(samples - c[:3, 3], axis=1)) > 0.00255:
                    continue
                u = trial
                break
            else:
                status = "ik_or_height"
                break
        # Endpoint at 10 Hz after interpolation. Stress cases include decaying bias and
        # a rate-limited, partly persistent disturbance. No future measured q as input.
        alpha, scale = {
            "constant": (1.0, 1.0),
            "relax": (0.6, 0.8 ** (tick + 1)),
            "lag": (0.35, 0.5 + 0.5 * 0.85 ** (tick + 1)),
            "stuck": (0.0, 1.0),
        }[plant]
        q = q + alpha * (u + scale * bias - q)
    return {
        "name": name,
        "key": row["key"],
        "mode": mode,
        "plant": plant,
        "status": status,
        "start": history[0]["error_mm"],
        "end": history[-1]["error_mm"],
        "raw": history[-1]["raw_mm"],
        "target_shift_mm": NORM(goal - target) * 1000,
        "steps": len(history) - 1,
        "height_loss": bool(
            floor
            and min(a["height_mm"] for a in history)
            < min(floor * 1000, history[0]["height_mm"]) - 0.001
        ),
        "history": history,
    }


def main():
    records = read(Path("handoffs.json"))
    solver = TablePinocchioIK(
        np.eye(4), read(ROOT / "library/profiles/sadocomplete.json")["ik"]
    )
    runs = []
    for plant in ("constant", "lag", "relax", "stuck"):
        for mode in ("hold", "position", "feedback", "soft2", "soft5"):
            if plant == "stuck" and mode in ("hold", "position"):
                continue
            for row in records:
                if mode == "soft5" and row["name"] != "caddy":
                    continue
                runs.append(track(solver, row, mode, plant))
            for name in DIRS:
                a = [
                    r
                    for r in runs
                    if r["name"] == name and r["plant"] == plant and r["mode"] == mode
                ]
                if not a:
                    continue
                print(
                    plant,
                    mode,
                    name,
                    len(a),
                    *(
                        round(np.mean([r[k] for r in a]), 2)
                        for k in ("start", "end", "raw", "target_shift_mm")
                    ),
                    sum(r["status"] == "settled" for r in a),
                    sum(r["height_loss"] for r in a),
                    {r["status"] for r in a},
                )
    Path("replay.json").write_text(json.dumps(runs))


if __name__ == "__main__":
    main()
