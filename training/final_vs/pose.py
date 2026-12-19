"""Exploratory second pass. Train a 6D relative endpoint and attenuate on deceleration.
Uses the already inspected test set, so report separately from the frozen comparison.
"""

import json
from pathlib import Path

import numpy as np
from common import DIRS, read
from experiment import indices, load
from memory import history
from scipy.spatial.transform import Rotation
from servo import cap, fit, matrix, predict

FEATURES = [
    "p+r",
    "p+r+motion+angular",
    "r+angular",
    "p+r+motion+angular+rgb",
    "p+r+motion+angular+ref+cloud",
]


def add_angular(e):
    R = e["R"]
    rv = Rotation.from_matrix(R[2:] @ R[1:-1].transpose(0, 2, 1)).as_rotvec()
    vel = np.vstack([np.zeros((2, 3)), rv])
    past = np.maximum(0, np.arange(len(vel)) - 3)
    e["f"]["angular"] = np.c_[
        vel,
        vel[past],
        Rotation.from_matrix(R @ R[past.clip(min=1)].transpose(0, 2, 1)).as_rotvec(),
    ]
    e["f"]["angular"][:2] = 0
    history(e["f"])


def fit_angles(train, keys, lam):
    x = []
    y = []
    w = []
    for e in train:
        i = indices(e)
        x.append(matrix(e["f"], keys)[i])
        y.append(
            Rotation.from_matrix(
                e["R"][e["stop"]] @ e["R"][i].transpose(0, 2, 1)
            ).as_rotvec()
        )
        w.extend([1 / len(i)] * len(i))
    return fit(
        np.vstack(x),
        np.vstack(y),
        np.array(w),
        [train[0]["f"][k].shape[1] for k in keys.split("+")],
        lam,
    )


def evaluate(split):
    folder = Path(split)
    gates = {
        r["key"]: r["switch"]["25"]["i"]
        for r in read(folder / "gate.json")
        if "25" in r["switch"]
    }
    choice = read(Path("frozen.json"))["switch_model"]
    result = []
    for name in DIRS:
        data = load(name, split == "test")
        for e in data:
            add_angular(e)
        tr = [e for e in data if e["split"] == "train"]
        es = [e for e in data if e["key"] in gates]

        def angular(e, keys, m):
            i = gates[e["key"]]
            return cap(predict(m, matrix(e["f"], keys)[i]), np.deg2rad(12))

        def angle(e, delta):
            now = e["R"][gates[e["key"]]]
            return np.rad2deg(
                Rotation.from_matrix(
                    Rotation.from_rotvec(delta).as_matrix() @ now @ e["R"][e["stop"]].T
                ).magnitude()
            )

        if split == "dev":
            candidates = []
            for keys in FEATURES:
                for lam in (0.003, 0.03, 0.3):
                    m = fit_angles(tr, keys, lam)
                    err = np.mean([angle(e, angular(e, keys, m)) for e in es])
                    candidates.append((err, keys, lam))
            (folder / (name + "-angle.json")).write_text(
                json.dumps(sorted(candidates), indent=2)
            )
        _, keys, lam = read(Path("dev") / (name + "-angle.json"))[0]
        m = fit_angles(tr, keys, lam)
        np.savez(folder / (name + "-rotation.npz"), keys=keys, lam=lam, **m)
        for e in es:
            key = e["key"]
            i = gates[key]
            a = np.load(folder / (key + "-all.npz"))
            p = e["x"][i]
            v = np.linalg.norm(e["f"]["v"][i])
            speed = np.linalg.norm(e["f"]["v"][i - 3 : i], axis=1)
            # During braking, limit the new displacement in proportion to actual
            # current travel. Does not declare convergence or permit closure.
            before = a[choice[name]][i]
            delta = before - p
            braking = v < 0.65 * np.median(speed)
            conservative = p + cap(delta, 3 * v) if braking else before
            rotation = angular(e, keys, m)
            pos = lambda x, e=e: np.linalg.norm(e["gt"] - x)
            result.append(
                {
                    "key": key,
                    "i": i,
                    "braking": bool(braking),
                    "rotation": rotation.tolist(),
                    "prior": before.tolist(),
                    "xyz": conservative.tolist(),
                    "degree": angle(e, rotation),
                    "initial_degree": angle(e, np.zeros(3)),
                    "start": pos(p),
                    "pred": pos(before),
                    "revised": pos(conservative),
                }
            )
    for n in ["all", *DIRS]:
        g = [r for r in result if n == "all" or r["key"].startswith(n + "-")]
        print(
            split,
            n,
            len(g),
            sum(r["braking"] for r in g),
            *[
                round(np.mean([r[k] for r in g]), 2)
                for k in ("start", "pred", "revised", "initial_degree", "degree")
            ],
        )
    (folder / "pose.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    for split in ("dev", "test"):
        evaluate(split)
