"""Measure the stationary waste bowl before motion and select its anchor before the pour."""
from contextlib import closing
from functools import partial
from pathlib import Path
import time

import cv2
from policies.reference_replay.live import LiveCameras

from . import taught
from .detection import NoTarget, ObservationUnavailable, TargetNotDetected, find_target
from .grasp_geometry import DEPTH_LANDMARKS
from .modules import log_kensui, profile_path, read, recognition_position
from .operator_observation import publish_grasp
from .qwen_detection import recover_d435, region_trace
from .scene import capture_d435_frame
from .utensil_depth import kensui_on_rim_plane, kensui_pour_rim, localize_kensui


def kensui_detector(config, mount, planning, *, rim):
    rules = config["kensui_grasp"]["d435"]
    if rim:
        return partial(kensui_pour_rim, mount=mount, planning=planning, rules=rules)
    filename = rules["reference_file"]
    if Path(filename).name != filename:
        raise ValueError("Invalid Kensui reference image filename")
    path = taught.checked(Path("/kata/library/operator-tools") / filename, rules["reference_sha256"])
    template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise ValueError("Invalid Kensui reference image")
    return partial(localize_kensui, mount=mount, planning=planning, rules=rules, template=template)


def measure(job, config, stop, detector, phase, saved, report):
    def locate(frame, box=None):
        return detector(frame, box=box)

    attempts = config["detection_attempts"]

    def miss(attempt, frame, exc):
        report("miss", f"D435の通常検出 {attempt}/{attempts} 回目で見つかりませんでした。{exc}",
               attempt=attempt, sequence=frame["sequence"], reason=str(exc))

    settings = {k:config["cameras"][k] for k in ("d435", "max_age_ms", "wait_seconds")}
    with closing(LiveCameras(settings)) as camera:
        session_id = None

        def capture(cutoff, *, depth_only, session=None):
            nonlocal session_id
            frame = capture_d435_frame(camera, stop, cutoff, depth_only=depth_only, session=session or session_id)
            if frame["calibration"].get("kata_replay"):
                raise ObservationUnavailable("建水の検出にはD435のライブ画像が必要です")
            session_id = frame["session_id"]
            return frame

        def acquire(cutoff):
            frame = capture(cutoff, depth_only=False)
            return frame["monotonic_ns"], frame

        def recover(failed):
            prompt = None

            def locate_region(frame, box):
                nonlocal prompt
                if prompt is None:
                    prompt = frame
                return locate(frame, box)

            try:
                return recover_d435(capture, failed, "kensui", locate_region, stop, depth_only=False, progress=report,
                                    initial_region=job["args"].get("initial_region"),
                                    trace=region_trace(job, "開始時の建水" if phase == "start" else "把持前の建水"))
            except NoTarget as exc:
                if stop.is_set():
                    raise InterruptedError("停止しました") from exc
                report("qwen_miss", f"Qwenによる再探索で建水の深度位置を確定できませんでした。{exc}", reason=str(exc))
                if phase == "start":
                    return (prompt if prompt is not None else failed), (None, {"reason": str(exc)})
                raise

        def use_initial(frame, miss):
            region = job["args"].get("initial_region")
            if saved is None and not (region and "kensui" in config.get("recorded_height_targets", ())):
                count, survey = (attempts, "湯捨て直前のD435") if phase == "pour" else (attempts+1, "把持直前のD435・Qwen")
                message = f"開始時の建水の位置がなく、{survey}でも特定できませんでした（{count}回）。"
                report("unavailable", message)
                error = TargetNotDetected("D435・建水", count, message=message)
                stop.fail(error)
                raise error from miss
            if phase == "grasp":
                # Refresh the camera receipt after Qwen. At pour time the final D435 frame is already current.
                frame = capture(time.monotonic_ns(), depth_only=True, session=frame["session_id"])
                if stop.is_set():
                    raise InterruptedError("停止しました")
            return frame, (None, {})

        cutoff = max(job["args"].get("after_ns", 0), time.monotonic_ns())
        return find_target("D435・建水", attempts, cutoff, stop, acquire, locate,
                           recover=None if phase == "pour" else recover, on_miss=miss, on_exhausted=use_initial)


def observe_kensui(job, stop, mount, geometry, *, initial=False, observations=None):
    config = read(profile_path(job))
    args = job["args"]
    purpose = args.get("purpose", "pour" if initial else "grasp")
    phase = "start" if initial else purpose
    label = {"start": "開始時", "pour": "湯捨て直前", "grasp": "把持前"}[phase]
    region = None

    def report(event, message, **details):
        nonlocal region
        if event == "qwen_region":
            region = dict(run_id=job["run_id"], target="kensui", **details)
        log_kensui(job, phase, event, message, subject=f"{label}の建水", **details)

    reference = None
    if (initial and job["mode"] == "recorded") or "kensui" in config.get("recorded_height_targets", ()):
        pickup = purpose == "grasp"
        key = "kensui_pick" if pickup else "kensui_pour"
        section = next(s for s in config["recorded_sections"] if key in s)
        reference = taught.kensui_pour_reference(config, section, pickup=pickup)
    if initial and job["mode"] == "recorded":
        rim = reference.tolist()
        shot = dict(target="kensui", side="left", landmark=DEPTH_LANDMARKS["kensui"],
                    source="teaching", selection="recorded_initial", frame=config["ee_frame"],
                    run_id=job["run_id"], xyz_m=rim)
        report("teaching", "録画で測った建水の位置を読み込みました", xyz_m=rim)
        return dict(outputs=dict(initial_kensui=shot))
    if job["mode"] != "live" or config["ee_frame"] != geometry["ee_frame"]:
        raise ValueError("Kensui localization requires live D435 in the teaching frame")
    saved = args.get("initial_kensui") if phase == "pour" else args.get("initial_tool")
    use_rim = phase in {"start", "pour"} or args.get("scene_recheck")
    report("started", "D435で縁の位置を測っています" if phase != "grasp" else "D435で把持位置を測っています")
    try:
        result = observations.measurement("kensui", config, args.get("after_ns", 0), stop) if observations and use_rim else None
        if result is None:
            detector = kensui_detector(config, mount, geometry["planning"], rim=use_rim)
            result = measure(job, config, stop, detector, phase, saved, report)
        frame, (rim, quality) = result
        startup_region = region if initial else args.get("initial_region")
        if rim is None and saved is None and reference is not None and startup_region:
            if startup_region.get("target") != "kensui" or startup_region.get("run_id") != job["run_id"]:
                raise ObservationUnavailable("開始時の建水の画像が今回の実行と一致しません")
            try:
                xyz, quality = kensui_on_rim_plane(frame, startup_region, mount, geometry["planning"],
                                                    config["kensui_grasp"]["d435"], reference[2])
            except NoTarget as exc:
                quality["reason"] = str(exc)
                report("projection_miss", f"開始画像から建水の位置を復元できませんでした。{exc}")
                if not initial:
                    raise ObservationUnavailable(str(exc)) from exc
            else:
                saved = dict(target="kensui", landmark=DEPTH_LANDMARKS["kensui"], camera="d435", side="left",
                             source="fixed_rgb_plane", selection="initial", run_id=job["run_id"], frame=config["ee_frame"],
                             xyz_m=xyz.tolist(), height_source="teaching", quality=quality,
                             **{k:startup_region[k] for k in ("monotonic_ns", "timestamp_ns", "sequence", "session_id")})
                if initial:
                    report("initial", "開始画像の建水を録画の縁の高さに投影し、湯捨て・把持に使う位置を保存しました",
                           sequence=saved["sequence"], observation_ns=saved["monotonic_ns"], session_id=saved["session_id"],
                           quality=quality, **recognition_position(saved))
                    publish_grasp(job, "kensui", saved)
                    return dict(outputs=dict(initial_kensui=saved), region=region)
        if rim is None and not initial:
            recheck = {k:frame[k] for k in ("session_id", "sequence", "monotonic_ns")}
            taught.validate_initial_kensui(config, job["run_id"], saved, args["after_ns"], recheck)
    except (ObservationUnavailable, ValueError) as exc:
        report("observation_error", f"D435の観測を使用できません。{exc}")
        raise
    if rim is None:
        if initial:
            if region:
                report("visible_only", "画像上の領域を保存しました。建水の位置は未確定です")
            else:
                report("initial_miss", "開始時の建水の位置を確定できませんでした")
            return dict(outputs={}, region=region, reason=quality.get("reason"))
        chosen = taught.with_recorded_height(config, "kensui", saved, reference)
        origin = "開始画像と録画の縁の高さから求めた位置" if saved["source"] == "fixed_rgb_plane" else "開始時に深度で測った位置"
        report("initial_fallback", f"再検出できなかったため、この実行の{origin}を採用しました",
               sequence=saved["sequence"], observation_ns=saved["monotonic_ns"], recheck=recheck, **recognition_position(chosen))
        return dict(saved, selection="initial_fallback", recheck=recheck)

    selection = {"start": "initial", "pour": "redetected", "grasp": "redetected" if args.get("scene_recheck") else "grasp"}[phase]
    shot = dict(target="kensui", landmark=DEPTH_LANDMARKS["kensui"], source="fixed_depth", camera="d435",
                selection=selection, frame=config["ee_frame"], side="left", run_id=job["run_id"],
                xyz_m=rim.tolist(), quality=quality,
                **{k: frame[k] for k in ("monotonic_ns", "timestamp_ns", "sequence", "session_id")})
    shot = taught.with_recorded_height(config, "kensui", shot, reference)
    method = "QwenとD435深度" if "qwen_recovery" in quality else "D435深度"
    if quality.get("continuous_depth"):
        method = "D435の常時認識"
    position = "XYと録画の高さ" if shot.get("height_source") == "teaching" else "位置"
    action = {"start": f"測った{position}を保存しました", "pour": f"再検出した{position}を採用しました",
              "grasp": f"{position}を確認しました"}[phase]
    report(selection, f"{method}で{action}", sequence=shot["sequence"], observation_ns=shot["monotonic_ns"],
           session_id=shot["session_id"], quality=quality, **recognition_position(shot))
    publish_grasp(job, "kensui", shot)
    return dict(outputs=dict(initial_kensui=shot), region=region) if initial else shot
