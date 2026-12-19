"""Read-only audit of actual handoffs and command tracking. No hardware dependency."""

import json
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, read, sha
from policies.reference_replay.pinocchio_ik import TablePinocchioIK


def audit():
    solver = TablePinocchioIK(np.eye(4))
    rows = []
    for name in DIRS:
        hand = int(name == "kettle")
        for path in sorted((ROOT / "runs").glob("*/step-*/" + name + "-dp3.json")):
            run = path.parents[1]
            trace = read(path)
            result = path.with_name("result.json")
            if not trace or (not result.exists() and name != "caddy"):
                continue
            res = read(result) if result.exists() else {}
            records = [r for r in trace if "contact_error_m" in r]
            if not records:
                continue
            goal = res.get("grasp_check")
            if not goal:
                # At the final reference knot the guidance radius is zero. Recover the
                # root transform from the logged preview and its matching local action.
                preview = read(path.with_name("operator-prediction.json"))
                action = next(
                    a for a in records if a["ns"] == int(preview["timestamp_ns"])
                )
                world = np.array(preview["points"])
                local = np.array(action["action"])[:, :3]
                mask = np.arange(len(local)) != 3
                A, B = local[mask], world[mask]
                u, _, v = np.linalg.svd((A - A.mean(0)).T @ (B - B.mean(0)))
                axes = (u @ v).T
                center = B.mean(0) - axes @ A.mean(0)
                assert (
                    np.linalg.det(axes) > 0.999
                    and np.max(abs(A @ axes.T + center - B)) < 1e-6
                )
                final = next(a for a in reversed(records) if "guided_xyz_m" in a)
                assert (
                    final["reference_index"]
                    == len(
                        read(ROOT / "library/references" / (name + "-dp3-guide.json"))[
                            "xyz"
                        ]
                    )
                    - 1
                )
                recovered = center + axes @ final["guided_xyz_m"]
            if result.exists():
                anchor = res["outputs"]["fixed_" + name]
            else:
                anchor = read(path.with_name("request.json"))["inputs"][
                    "initial_tools"
                ][name]
            plane = anchor["quality"]["table_plane"]
            normal = np.array(plane["normal"])
            normal = normal / np.linalg.norm(normal)
            cfg = read(run / "profiles/sadocomplete.json")
            rule = cfg[name + "_dp3"]
            end = records[-1]
            stamp = int(goal["observed_ns"] if goal else end["ns"])
            io = run / "robot-io.jsonl"
            feedback = [json.loads(line) for line in io.read_text().splitlines()]
            feedback = [
                a
                for a in feedback
                if a.get("measured")
                and a.get("command")
                and a.get("measured_ns")
                and int(a["measured_ns"]) <= stamp
                and int(a["monotonic_ns"]) <= stamp
            ]
            r = max(feedback, key=lambda a: int(a["measured_ns"]))
            q = np.array(r["measured"])
            u = np.array(r["command"])
            p = solver.forward(q)[hand, :3, 3]
            c = solver.forward(u)[hand, :3, 3]
            label = np.array(goal["target_xyz_m"]) if goal else recovered
            err = np.linalg.norm(label - p)
            key = run.name + "-" + path.parent.name
            item = {
                "name": name,
                "key": key,
                "phase": r["phase"],
                "epoch": rule["epoch"],
                "reason": end.get("closure_reason", "distance"),
                "measured_mm": err * 1000,
                "command_mm": np.linalg.norm(label - c) * 1000,
                "gap_mm": np.linalg.norm(c - p) * 1000,
                "lag_mm": ((c - p) * 1000).tolist(),
                "reported_mm": 1000
                * (goal["position_error_m"] if goal else end["contact_error_m"]),
                "time_gap_ms": (stamp - int(r["measured_ns"])) / 1e6,
                "xyz_m": p.tolist(),
                "command_m": c.tolist(),
                "target_m": label.tolist(),
                "recovered": not bool(goal),
                "completed": result.exists(),
                "q": q.tolist(),
                "u": u.tolist(),
                "normal": normal.tolist(),
                "offset": plane["plane_offset"],
                "min_height": rule.get("min_ee_height_m"),
                "source": sha(io),
                "trace": sha(path),
                "result": sha(
                    result if result.exists() else path.with_name("failure.json")
                ),
                "config": sha(run / "profiles/sadocomplete.json"),
            }
            rows.append(item)
            print(
                name,
                key[:6],
                item["reason"],
                np.round(
                    [
                        item[k] or 0
                        for k in (
                            "reported_mm",
                            "measured_mm",
                            "command_mm",
                            "gap_mm",
                            "time_gap_ms",
                        )
                    ],
                    1,
                ),
                np.round(item["lag_mm"], 1),
                r["phase"],
            )
    Path("handoffs.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    audit()
