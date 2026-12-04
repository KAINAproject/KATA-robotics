from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from kaina_policy.integrations.wrist_cameras import DEFAULT_SERIALS
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES


POLICY_NAME = "wrist_dp"
VIEWS = ("wrist_left", "wrist_right")
IMAGE_KEYS = tuple(f"observation.images.{view}" for view in VIEWS)
STATE_KEY = "observation.state"
ACTION_KEY = "action"
SOURCE_HW = (720, 1280)
RECTIFIED_HW = (360, 640)
POLICY_HW = (90, 160)
ROTATION_DEGREES = 180
FPS = 10
OBS_STEPS = 2
HORIZON = 16
ACTION_STEPS = 8
ACTION_PERIOD_NS = 1_000_000_000 // FPS
DA3_MODEL_ID = "depth-anything/DA3METRIC-LARGE"
DA3_REVISION = "4010e39f3634a45bc60553321fb49fb760bd594e"
DA3_SHA256 = "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776"
DEFAULT_DA3_WEIGHTS = "/models/wrist_dp/da3/model.safetensors"
RELATIVE_DA3_MODEL_ID = "depth-anything/DA3-LARGE-1.1"
RELATIVE_DA3_REVISION = "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c"
RELATIVE_DA3_SHA256 = "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64"
NESTED_DA3_MODEL_ID = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"
NESTED_DA3_REVISION = "b2359bdf726fb44ef62acca04d629dcf158053e7"
NESTED_DA3_SHA256 = "8ebe871a022ed58d2fc8fdfb2ebdb31d57b60fe39611c849095851a7b7c6020c"
DA3_STREAMING_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
SAM2_MODEL_ID = "facebook/sam2.1-hiera-tiny"
SAM2_SOURCE_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM2_WEIGHTS_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
SAM3_MODEL_ID = "facebook/sam3"
SAM3_SOURCE_COMMIT = "31cb7e624e4fe95301b1be1d4e809111593d2e45"
SAM3_WEIGHTS_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_preprocessing(config):
    relative = config.get("schema_version") == 2 and config.get("depth_backend") == "da3_streaming_relative_handref"
    metric_streaming = config.get("schema_version") == 3 and config.get("depth_backend") == "da3_streaming_metric"
    sam2_segmentation = config.get("schema_version") == 4 and config.get("mask_backend") == "sam2_video_prompted"
    sam3_segmentation = config.get("schema_version") == 5 and config.get("mask_backend") == "sam3_video_prompted"
    fixed_roi = config.get("schema_version") == 6 and config.get("mask_backend") == "sam3_cup_fixed_hand_roi"
    full_rgb = config.get("schema_version") == 7 and config.get("mask_backend") == "none"
    segmentation = sam2_segmentation or sam3_segmentation or fixed_roi
    if config.get("schema_version") != 1 and not relative and not metric_streaming and not segmentation and not full_rgb:
        raise ValueError("Unsupported wrist DP preprocessing schema")
    fov = config["rectified_horizontal_fov_degrees"]
    resolution = config["rgb_long_edge"] if (segmentation or full_rgb) else config["da3_long_edge"]
    if full_rgb:
        if any(k in config for k in ("segmentation", "hand_roi", "depth_backend", "max_depth_m", "hand_reference", "streaming")):
            raise ValueError("Unmasked RGB cannot carry segmentation, ROI or depth processing")
    elif segmentation:
        if any(key in config for key in ("depth_backend", "max_depth_m", "hand_reference")):
            raise ValueError("Segmentation masks cannot carry a depth cutoff or hand-depth scale")
        sam = config["segmentation"]
        expected = (SAM3_MODEL_ID, SAM3_SOURCE_COMMIT, SAM3_WEIGHTS_SHA256) if (sam3_segmentation or fixed_roi) else (SAM2_MODEL_ID, SAM2_SOURCE_COMMIT, SAM2_WEIGHTS_SHA256)
        if tuple(sam.get(key) for key in ("model_id", "source_commit", "weights_sha256")) != expected:
            raise ValueError("Unsupported segmentation model identity")
        if sam.get("objects") != ["cup", "robot_hand"] or type(sam.get("margin_pixels")) is not int or sam["margin_pixels"] < 0:
            raise ValueError("Segmentation input needs cup and robot-hand masks with a nonnegative integer margin")
        if sam.get("postprocess") is not None:
            if not (sam3_segmentation or fixed_roi):
                raise ValueError("Per-object cleanup requires the SAM3 preprocessing schema")
            from .segmentation_postprocess import validate_postprocess
            validate_postprocess(sam["postprocess"])
        if sam.get("temporal_processing") != "offline_prompted_video_tracking":
            raise ValueError("Segmentation annotation context must be explicit")
        if fixed_roi:
            from .fixed_hand_roi import validate_roi_spec
            validate_roi_spec(config["hand_roi"])
            if sam.get("hand_backend") != "fixed_user_roi" or sam.get("margin_applies_to") != "cup_only":
                raise ValueError("Fixed hand ROI must bypass hand inference and cup-only morphology/margin")
    elif relative:
        from .relative_depth import validate_relative_mask
        validate_relative_mask(config)
        chunk, overlap = config["streaming"]["chunk_size"], config["streaming"]["overlap"]
        if type(chunk) is not int or type(overlap) is not int or not 1 <= overlap < chunk:
            raise ValueError("Streaming requires integer chunk_size > overlap >= 1")
        if config["streaming"].get("loop_enable") is not False:
            raise ValueError("Wrist depth preparation requires independent episodes with loop closure disabled")
    else:
        distance = config["max_depth_m"]
        if not math.isfinite(distance) or distance <= 0:
            raise ValueError("max_depth_m must be finite and positive")
    if metric_streaming:
        chunk,overlap=config["streaming"]["chunk_size"],config["streaming"]["overlap"]
        if type(chunk) is not int or type(overlap) is not int or not 1 <= overlap < chunk:
            raise ValueError("Metric Streaming requires integer chunk_size > overlap >= 1")
        if config["streaming"].get("loop_enable") is not False or config["streaming"].get("align_method") != "se3":
            raise ValueError("Metric Streaming uses independent rigid chunks without rescaling or loops")
        if type(config["min_component_pixels"]) is not int or config["min_component_pixels"]<1:
            raise ValueError("Minimum component area must be positive")
    if not 0 < fov < 180:
        raise ValueError("rectified_horizontal_fov_degrees must be between 0 and 180")
    if type(resolution) is not int or not 224 <= resolution <= 504 or resolution % 14:
        raise ValueError("RGB processing long edge must be a multiple of 14 between 224 and 504")
    if set(config["cameras"]) != set(VIEWS):
        raise ValueError("Wrist DP requires left and right camera calibrations")
    for view in VIEWS:
        camera = config["cameras"][view]
        if camera["serial"] != DEFAULT_SERIALS[view.removeprefix("wrist_")]:
            raise ValueError(f"{view} serial differs from the CupMovev3 camera")
        matrix = np.asarray(camera["camera_matrix"], dtype=np.float64)
        distortion = np.asarray(camera["distortion"], dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or (
            matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.allclose(matrix[2], [0, 0, 1])
        ):
            raise ValueError(f"{view} needs a 1280x720 fisheye calibration matrix; use the calibrate command")
        if distortion.shape != (4,) or not np.isfinite(distortion).all():
            raise ValueError(f"{view} needs four finite OpenCV fisheye distortion coefficients")
        if not math.isfinite(camera["depth_scale"]) or camera["depth_scale"] <= 0:
            raise ValueError(f"{view} depth_scale must be finite and positive")
    return config


def input_contract(preprocessing=None):
    result = {
        "da3_model": DA3_MODEL_ID,
        "da3_revision": DA3_REVISION,
        "source_size_hw": list(SOURCE_HW),
        "rotation_degrees": ROTATION_DEGREES,
        "image_size_hw": list(POLICY_HW),
        "image_keys": list(IMAGE_KEYS),
        "fps": FPS,
        "n_obs_steps": OBS_STEPS,
        "horizon": HORIZON,
        "n_action_steps": ACTION_STEPS,
        "state_names": list(KAINA_POLICY_JOINT_NAMES),
        "action_names": list(KAINA_COMMAND_NAMES),
        "action_representation": "absolute_radians",
    }
    if preprocessing and preprocessing.get("depth_backend") == "da3_streaming_relative_handref":
        result.update(da3_model=RELATIVE_DA3_MODEL_ID, da3_revision=RELATIVE_DA3_REVISION,
                      depth_backend="da3_streaming_relative_handref", streaming_commit=DA3_STREAMING_COMMIT,
                      temporal_processing="offline overlapping multi-frame chunks; future frames inside each chunk",
                      depth_units="ratio_to_visible_hand_reference")
    if preprocessing and preprocessing.get("depth_backend")=="da3_streaming_metric":
        result.update(da3_model=NESTED_DA3_MODEL_ID,da3_revision=NESTED_DA3_REVISION,
            depth_backend="da3_streaming_metric",depth_units="meters_optical_axis",
            streaming_commit=DA3_STREAMING_COMMIT,streaming=preprocessing["streaming"],
            context_note="Offline buffered Streaming chunks use future images within the same run. Nested metric depth is preserved; overlap alignment is rigid SE(3). Not a causal runtime input.")
    if preprocessing and preprocessing.get("mask_backend") in ("sam2_video_prompted", "sam3_video_prompted", "sam3_cup_fixed_hand_roi"):
        result.pop("da3_model")
        result.pop("da3_revision")
        result.update(mask_backend=preprocessing["mask_backend"], segmentation=preprocessing["segmentation"],
                      mask_definition="union(cup, robot_hand), elliptical dilation, black background before area resize, nearest mask after resize",
                      context_note="Offline prompted video tracking with manually selected point/box seeds, including later frames. Live mask generation is not implemented by this checkpoint.")
    if preprocessing and preprocessing.get("mask_backend") == "sam2_video_prompted":
        result["context_note"] = "Offline SAM2 tracking with manually selected point/box seeds, including later frames. Live mask generation is not implemented by this checkpoint."
    if preprocessing and preprocessing.get("segmentation", {}).get("postprocess") is not None:
        result["mask_definition"] = "per-object close3 ellipse, primary cup/hand component per view; retain hand fragments >=64px, <=25% primary area and <=56px from primary; fill enclosed holes <=64px; union, elliptical margin, black before area resize, nearest mask after resize"
    if preprocessing and preprocessing.get("mask_backend") == "sam3_cup_fixed_hand_roi":
        result.update(hand_roi=preprocessing["hand_roi"],
            mask_definition="exact user fixed hand ROI union dilate(clean SAM3 cup,5px); no hand morphology or margin; black then area resize and nearest-exact keep mask",
            context_note="Hand ROI is fixed for every frame. Offline cup tracking uses per-run prompts and future images; live cup tracking is causal from a fixed train reference.")
    if preprocessing and preprocessing.get("mask_backend") == "none":
        result.pop("da3_model")
        result.pop("da3_revision")
        result.update(mask_backend="none", rgb_long_edge=preprocessing["rgb_long_edge"],
            image_processing="full calibrated RGB, historical byte LUT, area resize to 160x90; no pixel selection",
            context_note="Each image is processed independently; no segmentation, ROI or depth model.")
    return result
