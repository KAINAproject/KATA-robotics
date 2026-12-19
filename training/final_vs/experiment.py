"""Compare causal terminal estimates on pinned per-tool splits. No robot interfaces."""

import argparse
import json
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, config, read, sha
from servo import features, fit, local_rotation, matrix, preclose, predict

REF = ["chasenCatchReal-33", "yakanCatchReal-0", "chakin-dp3-guide", "caddy-dp3-guide"]
KEYS = [
    "base",
    "r",
    "p",
    "p+r",
    "p+r+v",
    "p+r+base",
    "ref+cloud",
    "rgb",
    "rgb+flow",
    "p+r+v+ref+cloud",
    "p+r+v+rgb",
    "p+r+v+rgb+flow+ref+cloud",
    "p+r+v+base",
    "p+r+v+base+ref+cloud+rgb",
]
LAM = [0.003, 0.03, 0.3]


def episode(name, row, meta, guide):
    ep = row["episode"]
    key = f"{name}-{ep}"
    run = ROOT / "runs" / DIRS[name]
    path = run / f"dataset/{ep}.npz"
    wrist = Path("wrist") / (key + ".npz")
    assert sha(path) == meta["dataset"] and sha(wrist) == meta["wrist"]
    d = dict(np.load(path))
    w = dict(np.load(wrist))
    t = d["timestamp_ns"]
    assert (
        (t == w["depth"]).all()
        and len(t) == row["samples"] + 2
        and (np.diff(t) > 0).all()
    )
    assert np.all(w["stamp"] <= t)
    y = d["action"].astype(float)
    stop = preclose(name, y)
    x = y[:, :3] * 1000
    R = local_rotation(y)
    f = features(
        y[:, :3], R, d["origin"], d["point_cloud"], w["rgb"], t, w["stamp"] > 0
    )
    anchor = guide[-1] * 1000
    normal = d["axes"][:, 2]
    floor = (
        -float(d["origin"] @ normal + np.load(run / f"cache/{ep}.npz")["offset"]) * 1000
    )
    e = {
        "key": key,
        "ep": ep,
        "split": row["split"],
        "stop": stop,
        "t": t,
        "x": x,
        "R": R,
        "f": f,
        "floor": floor,
        "good": w["stamp"] > 0,
        "ref": anchor,
        "gt": x[stop],
        "closed": x[-1],
    }
    if row["split"] != "train":
        path = run / "open_loop" / f"{config[name + '_dp3']['epoch']}-{ep}.npz"
        z = dict(np.load(path))
        np.testing.assert_allclose(z["gt"][:, 0], y[2:], atol=1e-6)
        e["pred"] = z["pred"][:, :, :3].astype(float) * 1000
        e["baseline_sha"] = sha(path)
    return e


def load(name, use_test):
    manifest = ROOT / "runs" / DIRS[name] / "dataset/manifest.json"
    index = read(Path("input.json"))
    meta = index["runs"][name]
    assert sha(manifest) == meta["manifest"]
    rows = read(manifest)["episodes"]
    source = ROOT / "library/references" / (REF[list(DIRS).index(name)] + ".json")
    assert sha(source) == config[name + "_dp3"]["guidance_sha256"]
    guide = np.array(read(source)["xyz"])
    entries = {r["key"]: r for r in index["entries"]}
    data = []
    for r in rows:
        if r["split"] == "test" and not use_test:
            continue
        item = entries[f"{name}-{r['episode']}"]
        assert item["split"] == r["split"] and item["source"] == r["sha256"]
        data.append(episode(name, r, item, guide))
    return data


def indices(e):
    # Distance to the fixed training reference and time history only (causal).
    n = e["stop"]
    return np.arange(max(1, n - 19), n)


def windows(e):
    n = e["stop"]
    obs = np.arange(1, n)
    dist = np.linalg.norm(e["x"][obs] - e["gt"], axis=1)
    return {
        "before": obs[-1:],
        "half": obs[[np.argmin(abs(e["t"][obs] - e["t"][n] + 500000000))]],
        "band": obs[(dist >= 15) & (dist < 40)],
        "near": obs[dist < 10],
        "last10": obs[-10:],
        "entry": obs[:1],
    }


def train(trainset, keys, lam, mode):
    mats, targets, weights = [], [], []
    for e in trainset:
        idx = indices(e)
        mats.append(matrix(e["f"], keys)[idx])
        targets.append(
            np.broadcast_to(e["gt"], (len(idx), 3))
            - (e["x"][idx] if mode == "delta" else 0)
        )
        weights.extend([1.0 / len(idx)] * len(idx))
    blocks = [trainset[0]["f"][k].shape[1] for k in keys.split("+")]
    return fit(np.vstack(mats), np.vstack(targets), np.array(weights), blocks, lam)


def model_output(e, model, keys, mode):
    return predict(model, matrix(e["f"], keys)) + (e["x"] if mode == "delta" else 0.0)


def baselines(e, trainset):
    p = e["x"]
    med = np.median([a["gt"] for a in trainset], axis=0)
    lever = np.median([a["R"][a["stop"]].T @ a["gt"] for a in trainset], axis=0)
    out = {
        "hold": p,
        "guide": np.broadcast_to(e["ref"], p.shape),
        "median": np.broadcast_to(med, p.shape),
        "lever": e["R"] @ lever,
    }
    for h in (1, 4, 16):
        out["dp3_" + str(h)] = np.vstack([p[0], e["pred"][:, h - 1], p[-1]])
    return out


def errors(e, p):
    return {
        k: np.linalg.norm(p[idx] - e["gt"], axis=1).mean()
        for k, idx in windows(e).items()
        if len(idx)
    }


def metrics(es, preds):
    m = [errors(e, p) for e, p in zip(es, preds)]
    return {
        k: float(np.mean([r[k] for r in m if k in r]))
        for k in m[0].keys() | {"band", "near"}
        if any(k in r for r in m)
    }


def score(m):
    return np.mean([m[k] for k in ("half", "band", "near") if k in m])


def main(test):
    dest = Path("test" if test else "dev")
    dest.mkdir(exist_ok=True)
    for name in DIRS:
        data = load(name, test)
        trainset = [e for e in data if e["split"] == "train"]
        es = [e for e in data if e["split"] == ("test" if test else "validation")]
        print(name, "open frames", [e["stop"] for e in es])
        base = [baselines(e, trainset) for e in es]
        report = {k: metrics(es, [p[k] for p in base]) for k in base[0]}
        configs = {}
        if not test:
            for keys in KEYS:
                for mode in ["goal", "delta"] if "p" in keys.split("+") else ["goal"]:
                    for lam in LAM:
                        model = train(trainset, keys, lam, mode)
                        preds = [model_output(e, model, keys, mode) for e in es]
                        tag = f"{keys}_{mode}_{lam}"
                        report[tag] = metrics(es, preds)
                        configs[tag] = (keys, lam, mode)
            choices = {
                k: min(
                    (tag for tag, cfg in configs.items() if cfg[0] == k),
                    key=lambda t: score(report[t]),
                )
                for k in KEYS
            }
            choices["chosen"] = min(choices.values(), key=lambda t: score(report[t]))
            params = {k: configs[tag] for k, tag in choices.items()}
            (dest / (name + "-selection.json")).write_text(json.dumps(params, indent=2))
        else:
            params = read(Path("dev") / (name + "-selection.json"))
        for label, (keys, lam, mode) in params.items():
            model = train(trainset, keys, lam, mode)
            if label == "chosen":
                np.savez(dest / (name + ".npz"), **model, keys=keys, mode=mode, lam=lam)
            for e, p in zip(es, base):
                p[label] = model_output(e, model, keys, mode)
            report[label] = metrics(es, [p[label] for p in base])
        for k in list(base[0]):
            print(
                k,
                *(
                    round(report[k].get(j, -1), 2)
                    for j in ("entry", "band", "half", "before", "near", "last10")
                ),
            )
        print("selected", params["chosen"])
        for e, p in zip(es, base):
            np.savez(
                dest / (e["key"] + ".npz"),
                **p,
                gt=e["gt"],
                stop=e["stop"],
                closed=e["closed"],
                stamp=e["t"],
                baseline_sha=e["baseline_sha"],
                floor=e["floor"],
            )
        (dest / (name + ".json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    main(parser.parse_args().test)
