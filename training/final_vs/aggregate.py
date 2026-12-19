"""Paired statistics. Episodes are the unit of comparison, stratified by tool."""

import json
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, read, sha


def stats(x):
    x = np.array(x)
    return {
        "n": len(x),
        "mean": x.mean(),
        "p50": np.median(x),
        "p95": np.percentile(x, 95),
        "max": x.max(),
        "rmse": np.sqrt(np.mean(x * x)),
        "le10": int(sum(x <= 10)),
    }


def paired(rows):
    ref = np.array([a["original_mm"] for a in rows])
    final = np.array([a["achieved_mm"] for a in rows])
    result = {
        k: stats([a[k] for a in rows])
        for k in (
            "original_mm",
            "estimate_mm",
            "achieved_mm",
            "end",
            "closed_mm",
            "rotation_deg",
        )
    }
    rng = np.random.default_rng(156)
    boot = np.stack(
        [
            rng.choice(
                (ref - final)[[r["name"] == name for r in rows]], (10000, 5)
            ).mean(1)
            for name in sorted({r["name"] for r in rows})
        ]
    )
    result.update(
        improved=int(sum(ref > final)),
        improvement_mm=float((ref - final).mean()),
        boot95_mm=np.percentile(boot.mean(0), [2.5, 97.5]).tolist(),
        settled=sum(a["status"] == "settled" for a in rows),
        height_loss=sum(a["height_loss"] for a in rows),
    )
    return result


def main():
    results = {}
    for split in ("dev", "test"):
        dest = Path(split)
        rows = read(dest / "joined.json")
        phases = {}
        for name in ["all", *DIRS]:
            g = [
                r
                for r in rows
                if r["plant"] == "lag"
                and r["role"] == "vs"
                and (name == "all" or r["name"] == name)
            ]
            phases[name] = paired(g)
        results[split] = phases
        frame = {}
        for h in (1, 4, 16):
            errors = []
            for path in sorted(dest.glob("*-all.npz")):
                z = np.load(path)
                i = int(z["preclose"]) - h
                if i < 1:
                    continue
                errors.append(
                    {
                        k: np.linalg.norm(z[k][i] - z["target"])
                        for k in ["hold", f"dp3_{h}", "memory", "chosen"]
                    }
                )
            frame[str(h)] = {key: stats([e[key] for e in errors]) for key in errors[0]}
        results[split]["matched_horizon"] = frame
    results["episodes"] = read(Path("input.json"))["runs"]
    results["code"] = {
        p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*")) if p.is_file()
    }
    results["config"] = sha(ROOT / "library/tasks/sadocompletev2.7.json")
    results["datasets"] = sha(Path("input.json"))
    results["freeze"] = sha(Path("frozen.json"))
    results["robot_commands_sent"] = 0
    results["release_gate"] = "not_assessed"
    Path("summary.json").write_text(json.dumps(results, indent=2))
    print(results["test"]["all"])
    print(results["test"]["matched_horizon"]["4"])


if __name__ == "__main__":
    main()
