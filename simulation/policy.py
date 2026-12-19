"""The same grasp DP, encoder and RGB segmentation weights used on the robot."""

import cv2
import numpy as np
import torch

from kata import taught
from kata.cup_grasp_mask import rectified_cup_masks
from kata.trajectory.grasp_path import GraspPolicies
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from training.wrist_dp.cache_cupmovev3_umi_servo import ENCODER
from training.wrist_dp.grasp_mask import KettleMask


class InvalidPrediction(ValueError):
    """Stop the rollout when the model output violates its waypoint contract."""


class WristMasks:
    """The deployed RGB recognizer, also used for measuring candidate views."""
    def __init__(self, config, target):
        spec = config["grasps"][target]
        self.cup = spec["policy"] == "cup_path"
        if self.cup:
            from geometry import ROOT
            from ultralytics import YOLO

            path = taught.checked(ROOT / "cup_hand/weights/best.pt", spec["mask_sha256"])
            self.segmenter = YOLO(str(path))
        else:
            path = taught.checked(taught.ROOT / (target + "-mask.pt"), spec["mask_sha256"])
            self.segmenter = KettleMask().cuda().eval()
            self.segmenter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])

    @torch.inference_mode()
    def __call__(self, rgb):
        if self.cup:
            return rectified_cup_masks(self.segmenter, [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)])[0]
        image = torch.from_numpy(np.ascontiguousarray(rgb)).cuda().permute(2, 0, 1)[None]
        with torch.autocast("cuda", dtype=torch.float16):
            return (self.segmenter(image) > 0).cpu().numpy().reshape(224, 392)

class Policy:
    def __init__(self, config, target, mask_source):
        self.target = target
        self.config = config
        taught.checked(ENCODER / "policy.pt", config["encoder_sha256"])
        visual, encoder_config = load_umi_encoder(ENCODER, "cuda")
        # CUDA graph replay references the encoder parameters owned by GraspPolicies.
        self.policies = GraspPolicies(visual, encoder_config, config["encoder_sha256"])
        self.policies.prepare(config, target)
        self.mask = WristMasks(config, target) if mask_source == "rgb" else None

    @torch.inference_mode()
    def predict(self, pair):
        assert len(pair) == 2 and 75_000_000 <= pair[1][0] - pair[0][0] <= 125_000_000
        masks = [row[1].astype(np.uint8) for row in pair]
        assert masks[-1].any()
        try:
            return self.policies.predict_masks(
                self.config, self.target, masks, np.stack([r[2] for r in pair])
            )
        except ValueError as exc:
            raise InvalidPrediction(str(exc)) from exc
