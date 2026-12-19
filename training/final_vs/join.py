"""Roll out the frozen visual estimate once, then re-measure FK locally.
The plant is a sensitivity model, not a new camera feed or a contact simulator.
"""

import json
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, read
from replay import TablePinocchioIK, track
from scipy.spatial.transform import Rotation


def main():
    policy = read(Path("frozen.json"))
    solver = TablePinocchioIK(
        np.eye(4), read(ROOT / "library/profiles/sadocomplete.json")["ik"]
    )
    handoffs = read(Path("handoffs.json"))
    for split in ["dev", "test"]:
        out = Path(split)
        gates = read(out / "gate.json")
        runs = []
        for item in gates:
            key = item["key"]
            name, ep = key.split("-")
            arm = slice(19, 26) if name == "kettle" else slice(0, 7)
            if "25" not in item["switch"]:
                continue
            i = item["switch"]["25"]["i"]
            a = dict(np.load(out / (key + "-all.npz")))
            d = dict(np.load(ROOT / "runs" / DIRS[name] / f"dataset/{ep}.npz"))
            axes = d["axes"]
            origin = d["origin"]

            def root(x, origin=origin, axes=axes):
                return origin + axes @ (x / 1000)

            normal = axes[:, 2]
            q = d["q"][i]
            assert (
                np.linalg.norm(
                    solver.forward(q)[int(name == "kettle"), :3, 3] - root(a["hold"][i])
                )
                < 1e-5
            )
            y = root(a["target"])
            samples = [
                np.array(r["u"]) - np.array(r["q"])
                for r in handoffs
                if r["name"] == name
            ]
            bias = np.zeros(38)
            bias[arm] = np.median(np.stack(samples), 0)[arm]
            for plant in ("constant", "lag"):
                u = q.copy() if plant == "constant" else q + bias
                for label in ["dp3_4", "guided4", policy["switch_model"][name]]:
                    goal = root(a[label][i])
                    row = {
                        "name": name,
                        "key": key,
                        "q": q,
                        "u": u,
                        "target_m": goal,
                        "normal": normal,
                        "offset": -a["floor"] / 1000 - origin @ normal,
                    }
                    r = track(solver, row, policy["controller"], plant)
                    last = r["history"][-1]
                    goal_rot = solver.forward(d["q"][int(a["preclose"])])[
                        int(name == "kettle"), :3, :3
                    ]
                    end_rot = solver.forward(last["q"])[int(name == "kettle"), :3, :3]
                    r.update(
                        frame=i,
                        estimator=label,
                        role="vs" if label == policy["switch_model"][name] else label,
                        original_mm=np.linalg.norm(root(a["hold"][i]) - y) * 1000,
                        estimate_mm=np.linalg.norm(goal - y) * 1000,
                        achieved_mm=np.linalg.norm(last["xyz_m"] - y) * 1000,
                        rotation_deg=np.rad2deg(
                            Rotation.from_matrix(goal_rot.T @ end_rot).magnitude()
                        ),
                        closed_mm=np.linalg.norm(last["xyz_m"] - root(a["closed"]))
                        * 1000,
                    )
                    runs.append(r)
        (out / "joined.json").write_text(json.dumps(runs))
        for plant in ["constant", "lag"]:
            for label in ["dp3_4", "guided4", "vs"]:
                for obj in ["all", *DIRS]:
                    group = [
                        r
                        for r in runs
                        if r["plant"] == plant
                        and r["role"] == label
                        and (obj == "all" or r["name"] == obj)
                    ]
                    if not group:
                        continue
                    print(
                        split,
                        plant,
                        label,
                        obj,
                        len(group),
                        *(
                            round(np.mean([r[k] for r in group]), 2)
                            for k in [
                                "original_mm",
                                "estimate_mm",
                                "achieved_mm",
                                "rotation_deg",
                                "closed_mm",
                            ]
                        ),
                        sum(r["status"] == "settled" for r in group),
                        sum(r["achieved_mm"] <= 10 for r in group),
                        sum(r["height_loss"] for r in group),
                    )


if __name__ == "__main__":
    main()
