"""Freeze primary choices on validation, then evaluate the original held-out episodes."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, config, read
from experiment import REF, load, windows
from memory import estimate, history, regressor
from terminal import Terminal

sys.path.insert(0, str(ROOT))
from kata.trajectory.chasen_live import guided_action


def anchors(name, d):
    guide = np.array(
        read(ROOT / "library/references" / (REF[list(DIRS).index(name)] + ".json"))[
            "xyz"
        ]
    )
    if name in ("chakin", "caddy"):
        # Same recorded Z as the live procedure. Nominal translation; no per-episode IK retargeting error.
        b = read(Path("references.json"))[name]
        target = d["axes"].T @ (
            np.r_[d["origin"][:2], b["anchor"][2]] + b["offset"] - d["origin"]
        )
        phase = np.linspace(0, 1, len(guide))
        guide += (phase**2 * (3 - 2 * phase))[:, None] * (target - guide[-1])
    return guide


def handoff(d, guide, name, raw):
    path = np.tile(np.eye(4), (len(guide), 1, 1))
    path[:, :3, 3] = guide
    result = []
    for p, pred in zip(d["action"][:, :3], raw):
        current = np.eye(4)
        current[:3, 3] = p
        a = np.zeros((16, 21))
        a[3, :3] = pred * 0.001
        proposal, _ = guided_action(
            a, config[name + "_dp3"], current, path, np.zeros(3), np.eye(3)
        )
        result.append(proposal[3, :3] * 1000)
    return np.array(result)


def summarize(values):
    v = np.array(values)
    return {
        "n": len(v),
        "mean": v.mean(),
        "p50": np.median(v),
        "p95": np.percentile(v, 95),
        "max": v.max(),
        "rms": np.sqrt(np.mean(v**2)),
        "over10": int(sum(v > 10)),
    }


def metrics(name, trial, episodes):
    fields = [
        "band",
        "near",
        "half",
        "before",
        "last10",
        "switch",
        "closed_half",
        "closed_before",
    ]
    lines = []
    for phase in fields:
        for model in trial:
            errors = []
            for e, ps in episodes:
                idx = e["win"][phase]
                if len(idx) == 0:
                    continue
                goal = e["closed"] if phase.startswith("closed_") else e["gt"]
                err = np.linalg.norm(ps[model][idx] - goal, axis=1)
                errors.append(err.mean())
            if not errors:
                continue
            lines.append(dict(tool=name, phase=phase, model=model, **summarize(errors)))
    return lines


def evaluate(test):
    dest = Path("test" if test else "dev")
    summaries = []
    framefile = (dest / "position_predictions.csv").open("w")
    log = csv.writer(framefile)
    log.writerow(
        [
            "tool",
            "ep",
            "split",
            "is_left",
            "frame",
            "stamp_ns",
            "preclose_ns",
            "closed_ns",
            "wrist_age_ms",
            "phase",
            "model",
            "ee_x",
            "ee_y",
            "ee_z",
            "gt_x",
            "gt_y",
            "gt_z",
            "pred_x",
            "pred_y",
            "pred_z",
            "err_mm",
            "closed_err_mm",
        ]
    )
    models = [
        "hold",
        "guide",
        "ceremony",
        "guided4",
        "median",
        "lever",
        "dp3_1",
        "dp3_4",
        "dp3_16",
        "rgb",
        "ref+cloud",
        "p",
        "p+r",
        "p+r+v",
        "p+r+v+rgb",
        "p+r+v+ref+cloud",
        "p+r+v+rgb+flow+ref+cloud",
        "chosen",
        "memory",
        "closed_head",
    ]
    latency = []
    audit = []
    for name in DIRS:
        data = load(name, test)
        for e in data:
            history(e["f"])
        tr = [e for e in data if e["split"] == "train"]
        es = [e for e in data if e["split"] == ("test" if test else "validation")]
        keys, lam, kind, shrink = read(Path("dev") / (name + "-memory.json"))[0][
            "params"
        ]
        # Auxiliary: predict the actual DP3 dataset's closed-finger endpoint using open-hand input only.
        closed_model = regressor([dict(e, gt=e["closed"]) for e in tr], keys, lam, kind)
        np.savez(
            dest / (name + "-closed.npz"),
            **closed_model,
            keys=keys,
            kind=kind,
            lam=lam,
            shrink=shrink,
        )
        train_anchor = np.median([e["gt"] for e in tr], 0)
        examples = []
        for e in es:
            path = dest / (e["key"] + ".npz")
            ps = dict(np.load(path))
            d = dict(np.load(ROOT / "runs" / DIRS[name] / "dataset" / f"{e['ep']}.npz"))
            w = dict(np.load(Path("wrist") / (e["key"] + ".npz")))
            G = anchors(name, d)
            ps["ceremony"] = np.broadcast_to(G[-1] * 1000, e["x"].shape)
            ps["guided4"] = handoff(d, G, name, ps["dp3_4"])
            ps["memory"] = np.load(dest / (e["key"] + "-memory.npz"))["goal"]
            ps["closed_head"] = estimate(e["f"], closed_model, keys, kind, shrink)
            a = Terminal(dest / (name + "-memory.npz")).start(d["origin"], d["axes"])
            n = e["stop"]
            active = np.arange(1, n)
            slots = active[
                np.linalg.norm(e["x"][active] - train_anchor, axis=1) <= 40.0
            ]
            win = windows(e)
            win["switch"] = slots[:1]
            win["closed_half"] = win["half"]
            win["closed_before"] = win["before"]
            e["win"] = win
            examples.append((e, ps))
            rot = d["axes"]

            def root(x, rot=rot, d=d):
                return x * 0.001 @ rot.T + d["origin"]

            err = []
            for i in range(n):
                pose = np.eye(4)
                pose[:3, :3] = rot @ e["R"][i]
                pose[:3, 3] = root(e["x"][i])
                tic = time.perf_counter()
                output = a.update(
                    e["t"][i], pose, d["point_cloud"][i], w["rgb"][i], w["stamp"][i]
                )
                if not i:
                    continue
                latency.append((time.perf_counter() - tic) * 1000)
                err.append(np.linalg.norm(output - root(ps["memory"][i])) * 1000)
                phase = "|".join(k for k, idx in win.items() if i in idx)
                age = (e["t"][i] - w["stamp"][i]) / 1e6 if w["stamp"][i] else ""
                for k in models:
                    pt = ps[k][i]
                    log.writerow(
                        [
                            name,
                            e["ep"],
                            e["split"],
                            int(name == "kettle"),
                            i,
                            e["t"][i],
                            e["t"][n],
                            e["t"][-1],
                            age,
                            phase,
                            k,
                            *pose[:3, 3],
                            *root(e["gt"]),
                            *root(pt),
                            np.linalg.norm(pt - e["gt"]),
                            np.linalg.norm(pt - e["closed"]),
                        ]
                    )
            assert max(err) < 0.001, (e["key"], max(err))
            audit.append(
                {
                    "key": e["key"],
                    "preclose": int(n),
                    "frames": int(n - 1),
                    "switch": int(slots[0]) if len(slots) else None,
                    "wrist_missing": int((~e["good"][1:n]).sum()),
                    "max_stream_diff_mm": max(err),
                    "closed_motion_mm": np.linalg.norm(e["closed"] - e["gt"]),
                    "raw_prediction_sha": e["baseline_sha"],
                    "guide_delta_mm": (e["gt"] - G[-1] * 1000).tolist(),
                }
            )
            np.savez(
                dest / (e["key"] + "-all.npz"),
                **{k: ps[k] for k in models},
                **{"win_" + k: v for k, v in win.items()},
                preclose=n,
                target=e["gt"],
                closed=e["closed"],
                stamp=e["t"],
                floor=e["floor"],
            )
        rows = metrics(name, models, examples)
        summaries += rows
        print(name)
        for phase in ["band", "half", "before", "near", "switch", "closed_before"]:
            print(
                phase,
                [
                    (r["model"], round(r["mean"], 2), r["n"])
                    for r in rows
                    if r["phase"] == phase
                    and r["model"]
                    in [
                        "hold",
                        "ceremony",
                        "guided4",
                        "dp3_4",
                        "chosen",
                        "memory",
                        "closed_head",
                    ]
                ],
            )
    framefile.close()
    (dest / "summary.json").write_text(
        json.dumps(
            {"episodes": audit, "metrics": summaries, "stream_ms": summarize(latency)},
            indent=2,
        )
    )


if __name__ == "__main__":
    evaluate("--test" in sys.argv)
