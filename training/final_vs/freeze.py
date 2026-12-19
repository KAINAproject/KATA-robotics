"""Select one endpoint at the causal 25 mm switch without using test data."""

import json
from pathlib import Path

import numpy as np
from common import DIRS, read, sha

out = Path("dev")
a = read(out / "gate.json")
freeze = {
    "threshold_mm": 25,
    "consecutive": 2,
    "history": 7,
    "step_mm": 2.5,
    "controller": "soft2",
    "minimum_margin_mm": 2,
    "settle_mm": 5,
    "dwell_s": 0.3,
    "spread_mm": 1.5,
    "final_model": "memory",
    "switch_model": {},
    "source": sha(Path("input.json")),
    "training": {},
}
for name in DIRS:
    rows = [
        r["switch"]["25"]["errors"]
        for r in a
        if r["key"].startswith(name + "-") and "25" in r["switch"]
    ]
    freeze["switch_model"][name] = min(
        ["memory", "chosen"], key=lambda k: np.mean([r[k] for r in rows])
    )
    freeze["training"][name] = {
        p.name: sha(p)
        for p in out.glob(name + "*.npz")
        if not any(t.isdigit() for t in p.stem.split("-"))
    }
freeze["code"] = {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}
Path("frozen.json").write_text(json.dumps(freeze, indent=2))
print(freeze["switch_model"])
