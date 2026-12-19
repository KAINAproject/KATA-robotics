"""Additional experiments with causal trailing motion, endpoint regression and shrinkage."""

import argparse
import json
from pathlib import Path

import numpy as np
from common import DIRS, read
from experiment import indices, load, metrics, score, train
from servo import matrix, predict

GROUPS = [
    "p+v+motion",
    "p+r+v+motion",
    "p+r+v+motion+cloud+ref",
    "p+r+v+motion+rgb",
    "p+r+v+motion+cloud+ref+rgb",
    "motion+v",
    "v+motion+rgb",
    "p+r+v+motion+base",
]


def history(f):
    v = f["v"]
    i = np.arange(len(v))
    v3 = (v + v[np.maximum(0, i - 1)] + v[np.maximum(0, i - 2)]) / 3
    v6 = (v3 + v3[np.maximum(0, i - 3)]) / 2
    f["motion"] = np.c_[v3, v6, np.linalg.norm(v3, axis=1), np.linalg.norm(v6, axis=1)]
    return np.linalg.norm(v3, axis=1)


def regressor(tr, keys, lam, kind):
    model = train(tr, keys, lam, "delta")
    if kind == "ridge":
        return model
    x = np.vstack([matrix(e["f"], keys)[indices(e)] for e in tr])
    y = np.vstack([e["gt"] - e["x"][indices(e)] for e in tr])
    z = (x - model["mean"]) / model["scale"]
    k = kernel(z, z)
    weight = np.concatenate(
        [np.full(len(indices(e)), len(indices(e)) * len(tr)) for e in tr]
    )
    coef = np.linalg.solve(k + np.diag(weight * lam), y)
    return {"mean": model["mean"], "scale": model["scale"], "z": z, "coef": coef}


def kernel(a, b):
    d2 = np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * a @ b.T, 0)
    return np.exp(-d2 / 6)


def estimate(f, model, keys, kind, shrink):
    x = matrix(f, keys)
    if kind == "ridge":
        delta = predict(model, x)
    else:
        delta = kernel((x - model["mean"]) / model["scale"], model["z"]) @ model["coef"]
    if shrink:
        # Suppress small residuals. Low motion alone is never a grasp signal.
        size = np.linalg.norm(delta, axis=1)
        delta *= (size**2 / (size**2 + shrink**2))[:, None]
    return f["p"] + delta


def main(test):
    out = Path("test" if test else "dev")
    for name in DIRS:
        data = load(name, test)
        for e in data:
            history(e["f"])
        tr = [e for e in data if e["split"] == "train"]
        es = [e for e in data if e["split"] == ("test" if test else "validation")]
        path = Path("dev") / (name + "-memory.json")
        if not test:
            results = []
            for keys in GROUPS:
                for kind in ("ridge", "rbf"):
                    for lam in (0.001, 0.01, 0.1):
                        model = regressor(tr, keys, lam, kind)
                        for shrink in (0, 6, 12):
                            p = [
                                estimate(e["f"], model, keys, kind, shrink) for e in es
                            ]
                            m = metrics(es, p)
                            results.append(
                                {
                                    "params": [keys, lam, kind, shrink],
                                    "score": score(m),
                                    "metrics": m,
                                }
                            )
            results.sort(key=lambda a: a["score"])
            path.write_text(json.dumps(results, indent=2))
        records = read(path)
        params = records[0]["params"]
        print(name, params)
        for group in ["chosen"] + GROUPS:
            selected = (
                params
                if group == "chosen"
                else next(r["params"] for r in records if r["params"][0] == group)
            )
            keys, lam, kind, shrink = selected
            model = regressor(tr, keys, lam, kind)
            p = [estimate(e["f"], model, keys, kind, shrink) for e in es]
            if group == "chosen":
                np.savez(
                    out / (name + "-memory.npz"),
                    **model,
                    keys=keys,
                    kind=kind,
                    lam=lam,
                    shrink=shrink,
                )
                for e, a in zip(es, p):
                    np.savez(out / (e["key"] + "-memory.npz"), goal=a)
            m = metrics(es, p)
            print(
                group,
                *(
                    round(m.get(k, -1), 2)
                    for k in ("band", "half", "before", "near", "last10")
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    main(parser.parse_args().test)
