"""Learn remaining distance from open-hand data. A trigger switches estimators, never closes fingers."""

import json
import sys
from pathlib import Path

import numpy as np
from common import DIRS, read
from experiment import load
from memory import history, kernel
from servo import fit, matrix, predict

GROUPS = [
    "p+r",
    "p+r+motion",
    "cloud+ref+rgb",
    "p+r+cloud+ref+rgb",
    "p+r+motion+cloud+ref+rgb",
    "p+r+motion+rgb",
]


def train_gate(tr, keys, kind):
    X, Y, W = [], [], []
    for e in tr:
        i = np.arange(1, e["stop"])
        X.append(matrix(e["f"], keys)[i])
        Y.extend(np.linalg.norm(e["x"][i] - e["gt"], axis=1))
        W.extend([1.0 / len(i)] * len(i))
    x = np.vstack(X)
    y = np.array(Y)[:, None]
    w = np.array(W)
    m = fit(x, y, w, [tr[0]["f"][k].shape[1] for k in keys.split("+")], 0.01)
    if kind == "rbf":
        z = (x - m["mean"]) / m["scale"]
        m["z"] = z
        m["coef"] = np.linalg.solve(
            kernel(z, z) + np.diag(0.001 * w.sum() / w), y - m["bias"]
        )
    return m


def distance(f, keys, kind, m):
    x = matrix(f, keys)
    if kind == "ridge":
        return predict(m, x).ravel()
    return (
        kernel((x - m["mean"]) / m["scale"], m["z"]) @ m["coef"] + m["bias"]
    ).ravel()


def trigger(pred, threshold=25.0):
    # Two consecutive observations once a six-frame causal motion history is available.
    hits = np.flatnonzero(
        (pred[1:] <= threshold)
        & (pred[:-1] <= threshold)
        & (np.arange(1, len(pred)) >= 7)
    )
    return int(hits[0] + 1) if len(hits) else None


def main(test):
    dest = Path("test" if test else "dev")
    results = []
    for name in DIRS:
        data = load(name, test)
        for e in data:
            history(e["f"])
        tr = [e for e in data if e["split"] == "train"]
        es = [e for e in data if e["split"] == ("test" if test else "validation")]
        path = Path("dev") / (name + "-gate.json")
        if not test:
            scores = []
            for keys in GROUPS:
                for kind in ("ridge", "rbf"):
                    m = train_gate(tr, keys, kind)
                    errors = []
                    for e in es:
                        x = distance(e["f"], keys, kind, m)[1 : e["stop"]]
                        y = np.linalg.norm(e["x"][1 : e["stop"]] - e["gt"], axis=1)
                        errors.append(
                            np.mean(abs(np.minimum(60, x) - np.minimum(60, y)))
                        )
                    scores.append({"input": keys, "kind": kind, "mae": np.mean(errors)})
            path.write_text(
                json.dumps(sorted(scores, key=lambda s: s["mae"]), indent=2)
            )
        best = read(path)[0]
        keys, kind = best["input"], best["kind"]
        m = train_gate(tr, keys, kind)
        np.savez(dest / (name + "-range.npz"), **m, keys=keys, kind=kind)
        for e in es:
            pred = distance(e["f"], keys, kind, m)[: e["stop"]]
            a = dict(np.load(dest / (e["key"] + "-all.npz")))
            estimates = {}
            for threshold in (20, 25, 30):
                i = trigger(pred, threshold)
                if i is None:
                    continue
                err = {
                    k: float(np.linalg.norm(a[k][i] - e["gt"]))
                    for k in (
                        "hold",
                        "guided4",
                        "dp3_4",
                        "chosen",
                        "memory",
                        "median",
                        "ceremony",
                    )
                }
                estimates[threshold] = {"i": i, "distance": pred[i], "errors": err}
            results.append(
                {
                    "key": e["key"],
                    "gate": best,
                    "trace": pred.tolist(),
                    "switch": estimates,
                }
            )
        print(name, keys, kind)
        for th in (20, 25, 30):
            rows = [
                r["switch"][th]
                for r in results
                if r["key"].startswith(name + "-") and th in r["switch"]
            ]
            print(
                th,
                len(rows),
                {
                    k: round(np.mean([r["errors"][k] for r in rows]), 2)
                    for k in rows[0]["errors"]
                }
                if rows
                else "-",
            )
    (dest / "gate.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main("--test" in sys.argv)
