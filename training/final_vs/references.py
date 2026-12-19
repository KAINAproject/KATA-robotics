"""Probe the ceremony targets at nominal object positions, without a motion driver."""

import json
import sys
from pathlib import Path

import numpy as np
from common import ROOT

from kata import taught
from kata.grasp_geometry import grasp_window
from kata.tasks import TaskCatalog

sys.path.insert(0, str(ROOT / "tests"))
from test_utensil_dp3 import RightReachTest

cfg = TaskCatalog(ROOT / "library").profile_config("sadocompletev2.7", "sadocomplete")
out = {}
for name, method in [("chakin", "test_cloth"), ("caddy", "test_lid")]:
    case = RightReachTest(method)
    getattr(case, method)()
    ref = np.array(
        taught.caddy_reference(cfg)["lid_xyz_m"]
        if name == "caddy"
        else grasp_window(taught.grasp_profile(cfg, "live"), name)[
            "reference_object_xyz_m"
        ]
    )
    out[name] = {
        "nominal_ee": case.goal.tolist(),
        "anchor": ref.tolist(),
        "offset": (case.goal - ref).tolist(),
    }
print(out)
Path("references.json").write_text(json.dumps(out, indent=2))
