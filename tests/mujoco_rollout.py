"""Re-run saved MuJoCo observations through the deployed grasp inference API."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import numpy as np

from kata.trajectory.grasp_path import GraspPolicies, root_path
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from training.wrist_dp.cache_cupmovev3_umi_servo import ENCODER


def verify(run, config, policies):
    summary = json.loads((run / "summary.json").read_text())
    target = summary["target"]
    spec = config["grasps"][target]
    assert summary["model_sha256"] == spec["checkpoint_sha256"]
    assert summary["encoder_sha256"] == config["encoder_sha256"]
    rows = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
    decisions = [r for r in rows if "prediction_local" in r]
    assert len(decisions) == summary["predictions"]
    if not decisions and summary["status"] == "stopped":
        assert rows[-1]["phase"] == "STOP: OPERATOR"
        return
    if not decisions:
        assert summary["status"] == "target_not_detected"
        assert sum(r["phase"] == "TARGET NOT DETECTED" for r in rows) == config["detection_attempts"]
        print(run.name, "verified the three missed observations")
        return
    with np.load(run / "predictions.npz", allow_pickle=False) as saved:
        assert saved["predicted_local"].shape == (len(decisions), 10, 6)
        for i in sorted({0, len(decisions)//2, len(decisions)-1}):
            masks, palms = saved["masks"][i], saved["palms"][i]
            if summary["mask_source"] == "rgb":
                observed = dict(target=target, side=spec["side"], stamps=saved["stamps"][i].tolist(),
                                mask_sha256=summary["mask_sha256"],
                                masks=[base64.b64encode(zlib.compress(m.tobytes())).decode() for m in masks])
                output = policies.predict(config, target, observed, palms)
            else:
                output = policies.predict_masks(config, target, list(np.unpackbits(masks,axis=-1)), palms)
            np.testing.assert_allclose(output, saved["predicted_local"][i], atol=2e-6, rtol=1e-4)
            np.testing.assert_allclose(root_path(palms[-1], output)[:,:3,3], decisions[i]["prediction_xyz_m"],
                                       atol=2e-6)
    print(run.name, "verified the saved palm-local and robot-frame predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_text())
    visual, encoder_config = load_umi_encoder(ENCODER,"cuda")
    policies = GraspPolicies(visual, encoder_config, config["encoder_sha256"])
    for run in args.runs:
        verify(run, config, policies)
