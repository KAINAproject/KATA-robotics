"""Retrain all four deployed KATA grasp paths on their original episode splits."""
import json
from pathlib import Path

import torch
from policies.common.training_contract import sha256
from policies.wrist_dp.anchor_grasp_io import RELATIVE_PALM
from train_cup_path import train


MODELS = {
    "right-cup": ("right", "/prior-cups/right/dataset", "/source/training/cup_path.py"),
    "left-cup": ("left", "/prior-cups/left/dataset", "/source/training/cup_path.py"),
    "kettle": ("left", "/wrist-data/yakancatch_left_path_1000ms_v1",
               "/platform-training/prepare_yakancatch_left_path.py"),
    "chakin": ("right", "/wrist-data/chakincatch_path_1000ms_v1",
               "/platform-training/prepare_chakincatch_path.py"),
}


def main():
    torch.set_num_threads(2)
    profile = json.loads(Path("/source/library/profiles/sadocomplete.json").read_text())
    for name, (side, dataset, preparer) in MODELS.items():
        baseline = Path("/sadocomplete") / f"{name}-path.pt"
        digest = sha256(baseline)
        if digest != profile["grasps"][name]["checkpoint_sha256"]:
            raise ValueError(f"Baseline checksum differs for {name}")
        saved = torch.load(baseline, map_location="cpu", weights_only=True)
        root = Path("/work") / name
        root.mkdir(exist_ok=True)
        config = dict(saved["config"], grasp_side=side, observation_pose=RELATIVE_PALM,
                      dataset=dataset, run=str(root / "training"), preparer=preparer,
                      baseline_checkpoint_sha256=digest, baseline_epoch=saved["epoch"])
        path = root / "config.json"
        if path.exists():
            if json.loads(path.read_text()) != config:
                raise ValueError(f"Training configuration changed for {name}")
        else:
            path.write_text(json.dumps(config, indent=2) + "\n")
        print(f"Training {name} with latest-palm-relative observations", flush=True)
        train(path)


if __name__ == "__main__":
    main()
