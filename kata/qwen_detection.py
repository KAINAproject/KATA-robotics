"""Use local Qwen to narrow a failed D435 search to a measured tabletop region."""
import base64
from contextlib import contextmanager, nullcontext
import json
import logging
from math import ceil, floor
import os
from time import monotonic_ns

import numpy as np
from policies.reference_replay.pick_place_vision import SAMPLE_STRIDE, depth_height_image

from .detection import NoTarget, ObservationUnavailable
from .http_client import request_json
from .skill_trace import QwenTrace


MODEL = os.environ.get("KATA_QWEN_MODEL", "qwen4:35b-a3b-q4_K_M")
TARGETS = {
    "caddy": "the small dark lacquer tea caddy (natsume) with a decorated round lid. Enclose its lid. Exclude both open bowls and the kettle.",
    "chakin": "the small folded tea cloth on the work surface. Ignore the large transparent table sheet and the robot hands.",
    "chasen": "the bamboo matcha whisk with fine tan bristles. Enclose the whisk and exclude any separate holder.",
    "kettle": "the rounded body of the tea kettle on the work surface. Exclude the handle, spout and stand.",
    "right-cup": "the open tea bowl for whisking matcha near the robot's right side. Exclude the separate waste-water bowl.",
    "left-cup": "the open tea bowl for whisking matcha between the robot's hands. Exclude the separate waste-water bowl.",
    "kensui": "the stationary black waste-water bowl (kensui) on the left of the tea table. "
              "It has a thick round rim and dark recessed interior. It may be partly hidden by the left gripper. "
              "Exclude the lighter tea bowl held by the gripper, the shiny metal kettle and its flat black mat.",
}
BOX_SCHEMA = {
    "type": "object",
    "properties": {"bbox_2d": {"anyOf": [
        {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000},
         "minItems": 4, "maxItems": 4},
        {"type": "null"},
    ]}},
    "required": ["bbox_2d"],
    "additionalProperties": False,
}


def search_image(frame):
    width, height = frame["width"], frame["height"]
    if max(width, height) <= 768:
        return frame["color"]
    import cv2
    image = cv2.imdecode(np.frombuffer(frame["color"], np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (height, width):
        raise NoTarget("D435のカラー画像を確認できません")
    scale = 768 / max(width, height)
    size = (round(width * scale), round(height * scale))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise NoTarget("D435の画像を縮小できません")
    return jpg.tobytes()


def search_box(frame, target, stop, previous=None):
    prompt = (
        f"Find this exact physical object in the camera image: {TARGETS[target]} "
        "If clearly visible, give one tight bounding box [x_min,y_min,x_max,y_max]. "
        "Express each coordinate as an integer from 0 to 1000 relative to the full image width and height. "
        "The origin is the top-left. Use null if absent or uncertain. Return only JSON."
    )
    if previous is not None:
        prior = [round(n * 1000 / dim) for n, dim in zip(previous, [frame["width"], frame["height"]] * 2)]
        prompt += (f" At the start of this run its box in the same 0-1000 coordinates was {prior}. "
                   "Check the entire current image and report its current box.")
    message = dict(role="user", content=prompt, images=[base64.b64encode(search_image(frame)).decode("ascii")])
    try:
        reply = request_json("POST", "http://qwen-model:11434/api/chat", dict(
            model=MODEL, messages=[message], format=BOX_SCHEMA, think=False, stream=False, keep_alive=-1,
            options=dict(temperature=0, seed=42, num_ctx=16384, num_predict=192),
        ), timeout=60, stop=stop)
        if reply.get("model") != MODEL or reply.get("done_reason") != "stop":
            raise ValueError("応答が完了しませんでした")
        box = json.loads(reply["message"]["content"])["bbox_2d"]
    except (RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise NoTarget(f"Qwenの再探索に失敗しました（{exc}）") from exc
    if box is None:
        raise NoTarget(f"Qwenで対象を見つけられませんでした（{target}）")
    if not (isinstance(box, list) and len(box) == 4 and all(type(n) is int and 0 <= n <= 1000 for n in box)
            and box[0] < box[2] and box[1] < box[3]):
        raise NoTarget(f"Qwenが返した探索範囲が無効です（{target}）")
    width, height = frame["width"], frame["height"]
    return [floor(box[0] * width / 1000), floor(box[1] * height / 1000),
            ceil(box[2] * width / 1000), ceil(box[3] * height / 1000)]


def depth_images_in_box(frame, mount, settings, box):
    # Keep the tabletop fit global. Apply the image region only to object candidates.
    return restrict_depth_images(depth_height_image(frame, mount, settings), box)


def restrict_depth_images(images, box):
    x, y, z, depth, workspace, above, plane = images
    u0, v0, u1, v1 = box
    cross_pad = max(4, round(.12 * (u1 - u0)))
    down_pad = max(4, round(.12 * (v1 - v0)))
    roi = np.s_[max(0, v0 - down_pad) // SAMPLE_STRIDE:ceil((v1 + down_pad) / SAMPLE_STRIDE),
                max(0, u0 - cross_pad) // SAMPLE_STRIDE:ceil((u1 + cross_pad) / SAMPLE_STRIDE)]
    restricted = np.zeros_like(workspace)
    restricted[roi] = workspace[roi]
    if not restricted.any():
        raise NoTarget("Qwenが示した範囲に作業域内の深度がありません")
    return x, y, z, depth, restricted, above, plane


@contextmanager
def region_trace(job, subject):
    with QwenTrace.for_job(job).call(f"D435画像で{subject}の位置を探す"):
        yield


def recover_d435(acquire, failed, target, localize, stop, *, anchor=None, depth_only=True, progress=None,
                 initial_region=None, trace=None):
    """Return the usual detector result on fresh depth after Qwen has identified the region."""
    session = failed["session_id"]
    frame = acquire(failed["monotonic_ns"], depth_only=False, session=session)
    if stop.is_set():
        raise InterruptedError("停止しました")
    previous = None
    if (initial_region and initial_region.get("session_id") == session
            and initial_region.get("image_size_px") == [frame["width"], frame["height"]]
            and 0 < initial_region.get("monotonic_ns", 0) < frame["monotonic_ns"]):
        previous = initial_region["box_px"]
    message = "【VLM呼び出し中】画像の再認識結果を待っています"
    if progress:
        progress("qwen_started", message, sequence=frame["sequence"], model=MODEL, startup_box_px=previous)
    else:
        logging.warning("D435 %s　%s", target, message)
    try:
        with trace if trace is not None else nullcontext():
            box = search_box(frame, target, stop, previous) if previous else search_box(frame, target, stop)
            if stop.is_set():
                raise InterruptedError("停止しました")
    except NoTarget as exc:
        if progress and not stop.is_set():
            progress("qwen_no_region", str(exc))
        raise
    if progress:
        progress("qwen_region", "VLMから応答が届きました。候補領域をD435の深度で確認しています", box_px=box,
                 image_size_px=[frame["width"], frame["height"]], **{k:frame[k] for k in
                 ("sequence", "session_id", "monotonic_ns", "timestamp_ns") if k in frame})

    # Inference can outlive the usable camera frame. Verify the same landmark
    # in the prompt image and again with depth captured after inference.
    reference, _ = localize(frame, box)
    fresh = acquire(monotonic_ns(), depth_only=depth_only, session=session)
    value, quality = localize(fresh, box)
    before = reference if anchor is None else reference[anchor][:3, 3]
    after = value if anchor is None else value[anchor][:3, 3]
    shift = float(np.linalg.norm(after - before))
    if not np.isfinite(shift) or shift > .015:
        raise NoTarget(f"Qwenの再探索中にD435の対象位置が変わりました（{target}）")
    if stop.is_set():
        raise InterruptedError("停止しました")
    quality["qwen_recovery"] = dict(model=MODEL, box_px=box, color_sequence=frame["sequence"],
                                    depth_sequence=fresh["sequence"], center_shift_m=shift)
    logging.info("D435 %s: Qwenの候補を新しい深度で確認しました", target)
    return fresh, (value, quality)
