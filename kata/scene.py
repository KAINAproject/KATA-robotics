from functools import partial

import cv2
import numpy as np

from policies.reference_replay.pick_place_vision import localize_cup, localize_depth_cup
from .detection import NoTarget, ObservationUnavailable, find_target
from .qwen_detection import depth_images_in_box, recover_d435
from .utensil_depth import whisk_bowl_rim


class D435SessionChanged(ValueError):
    """An anchor and its new depth frame belong to different sessions."""


def capture_d435_frame(camera, stop, cutoff, *, depth_only, session=None):
    try:
        frame = camera.d435_scene(after_ns=cutoff, stop=stop, depth_only=depth_only)
    except ValueError as exc:
        raise ObservationUnavailable(str(exc)) from exc
    if session is not None and frame["session_id"] != session:
        raise D435SessionChanged("計画後にD435が再起動しました")
    if frame["monotonic_ns"] <= cutoff:
        raise ObservationUnavailable("D435の観測時刻が更新されませんでした")
    return frame


def capture_cup(config, camera, mount, stop, after_ns, *, handover=False, session=None,
                on_observation=None, segment_cup=None, on_mask=None, depth_only=False, on_surface=None, qwen=False,
                allow_contents=False, measure_rim=False, search=None, progress=None, trace=None, placement=None):
    if depth_only and segment_cup is not None:
        raise ValueError("Depth-only cup detection cannot use a color mask")
    capture = partial(capture_d435_frame, camera, stop)
    reference = (placement or {}).get("reference_bowl_center")
    recheck = None

    def acquire(cutoff):
        frame = capture(cutoff, depth_only=depth_only or recheck is not None,
                        session=session if recheck is None else recheck["session_id"])
        return frame["monotonic_ns"], frame

    def opening(frame, result):
        if recheck is not None:
            result[1]["bowl_recheck"] = recheck
        if measure_rim:
            quality = result[1]
            quality["opening"] = whisk_bowl_rim(frame, mount, config["planning"], quality["handover_cup"])
        return result

    def detect(frame):
        nonlocal recheck
        on_selection = (lambda pixels: on_mask(frame, pixels)) if on_mask else None
        display = {"on_surface": on_surface} if on_surface else {}
        try:
            if depth_only or recheck is not None:
                result = localize_depth_cup(frame, mount, config["planning"], handover=handover, on_selection=on_selection, **display)
            else:
                mask, detection = segment_cup(frame) if segment_cup is not None else (None, None)
                result = localize_cup(frame, mount, config["planning"], handover=handover, cup_mask=mask,
                                      on_selection=on_selection, **display)
                if detection is not None:
                    result[1]["cup_detection"] = detection
                # With cloth in the bowl, the color/shape fit can select another
                # utensil. Verify a distant candidate on fresh depth, then use the
                # existing RGB-D region search if the recess is occluded.
                if handover and allow_contents and reference is not None:
                    center = result[0]["handover_cup"][:3, 3]
                    distance = float(np.linalg.norm(center - reference["xyz_m"]))
                    if distance > placement["max_shift_m"]:
                        recheck = dict(session_id=frame["session_id"], sequence=frame["sequence"],
                                       xyz_m=center.tolist(), distance_m=distance)
                        raise NoTarget(f"茶碗の候補が教示から{distance*1000:.1f} mm離れています。新しい深度で再確認します")
            result = opening(frame, result)
        except NoTarget:
            if on_mask:
                on_mask(frame, None)
            if on_observation:
                on_observation(frame, None)
            raise
        if on_observation:
            on_observation(frame, result)
        return result

    def recover(failed):
        target = "left-cup" if handover else "right-cup"
        anchor = "handover_cup" if handover else "right_cup"
        selection = []
        startup = search is not None and search.phase == "start"

        def locate(frame, box, side=handover, *, occupied=allow_contents):
            planning = config["planning"]
            if occupied:
                # A cloth can hide the recess without hiding the rim.
                rgb = cv2.imdecode(np.frombuffer(frame["color"], dtype=np.uint8), cv2.IMREAD_COLOR)
                if rgb is None or rgb.shape[:2] != (frame["height"], frame["width"]):
                    raise ObservationUnavailable("茶碗のカラー画像と深度が対応していません")
                u0, v0, u1, v1 = box
                area = np.s_[v0:v1, u0:u1]
                mask = np.zeros(rgb.shape[:2], dtype=bool)
                mask[area] = rgb[area].max(axis=2) < planning.get("cup_value_max", 110)
                result = localize_cup(frame, mount, planning, handover=side, cup_mask=mask,
                                      on_surface=on_surface, on_selection=selection.append if on_mask else None)
                return opening(frame, result) if side else result
            return localize_depth_cup(frame, mount, planning, handover=side, on_surface=on_surface,
                                      on_selection=selection.append if on_mask else None,
                                      images=depth_images_in_box(frame, mount, planning, box))

        def locate_start(frame, box):
            # The same physical bowl can already be at handover or contain utensils when a subset starts.
            for side in (handover, not handover):
                key = "handover_cup" if side else "right_cup"
                for occupied in ((True,) if allow_contents else (False, True)):
                    try:
                        poses, quality = locate(frame, box, side, occupied=occupied)
                    except NoTarget:
                        continue
                    return dict(poses, **{anchor:poses[key]}), dict(quality, observed_side="left" if side else "right")
            raise NoTarget("D435で茶碗の位置を深度で確認できません")

        frame, result = recover_d435(capture, failed, target, locate_start if startup else locate, stop, anchor=anchor,
                                     depth_only=not (allow_contents or startup), progress=search.log if search else progress,
                                     initial_region=search.initial_region if search else None, trace=trace)
        if on_mask:
            on_mask(frame, selection[-1])
        if on_observation:
            on_observation(frame, result)
        return frame, result

    return find_target("D435", config["detection_attempts"], after_ns, stop, acquire, detect,
                       recover=recover if qwen else None, on_miss=search.miss if search else None,
                       on_exhausted=search.exhausted if search else None)
