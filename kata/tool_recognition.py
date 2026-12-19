"""Measure the implements for the selected ceremony and retain run-scoped startup observations."""
from contextlib import closing
from time import monotonic_ns

from policies.reference_replay.live import LiveCameras

from . import taught
from .detection import MotionCheckFailed, NoTarget, ObservationUnavailable, TargetNotDetected
from .grasp_geometry import GRASP_NAMES, STARTUP_SEARCH_OFFSETS_M, grasp_window
from .kensui_observation import observe_kensui
from .modules import log_recognition, profile_path, read, recognition_position, run_dir, step_dir, write
from .motion_report import include_search_views
from .scene import capture_d435_frame


class ToolMiss(NoTarget):
    def __init__(self, frame, reason):
        super().__init__(str(reason))
        self.session_id = frame["session_id"]


class ToolSearch:
    def __init__(self, job, name, initial, attempts):
        self.job = job
        self.target = taught.tool_identity(name)[0]
        self.label = GRASP_NAMES.get(self.target, "茶碗")
        self.phase = "start" if initial else "recheck"
        self.subject = ("開始時の" if initial else "所作直前の") + self.label
        self.attempts = attempts
        self.region = None
        self.initial_region = job["args"].get("initial_region")

    def log(self, event, message, **details):
        if event == "qwen_region":
            self.region = dict(run_id=self.job["run_id"], target=self.target, **details)
        log_recognition(self.job, self.target, self.phase, event, message, subject=self.subject, **details)

    def miss(self, attempt, frame, reason):
        self.log("miss", f"D435の通常検出 {attempt}/{self.attempts} 回目で見つかりませんでした。{reason}",
                 attempt=attempt, sequence=frame["sequence"])

    def exhausted(self, frame, reason):
        self.log("qwen_miss", f"QwenとD435深度で位置を確定できませんでした。{reason}")
        raise ToolMiss(frame, reason)


def recorded_anchor(config, job, name):
    target, side, landmark = taught.tool_identity(name)
    if name == "caddy":
        xyz = taught.caddy_reference(config)["lid_xyz_m"]
    else:
        spec = grasp_window(taught.grasp_profile(config, "live"), name, taught.ROOT)
        xyz = spec["reference_bowl_xyz_m" if target == "bowl" else "reference_object_xyz_m"]
    return dict(source="teaching", selection="recorded_initial", frame=config["ee_frame"], run_id=job["run_id"],
                target=target, side=side, landmark=landmark, xyz_m=list(xyz))


def observe_one(service, job, stop, name, *, initial=False, regions=None, reasons=None):
    """Prefer a current depth fit. Only a missed fit, with a working camera, can use a startup anchor."""
    config = read(profile_path(job))
    search = ToolSearch(job, name, initial, config["detection_attempts"])
    if initial and job["mode"] == "recorded":
        shot = recorded_anchor(config, job, name)
        search.log("teaching", "録画の道具位置を読み込みました", xyz_m=shot["xyz_m"])
        return shot
    search.log("started", "D435で位置を測っています")
    try:
        if search.target == "bowl":
            shot = service.grasp_bowl(job, stop, search=search)
        elif name == "caddy":
            shot = service.grasp_caddy(job, stop, search=search)
        else:
            shot = service.grasp_object_depth(job, stop, search=search)
    except ToolMiss as missed:
        if stop.is_set():
            raise InterruptedError("停止しました") from missed
        if initial:
            if reasons is not None:
                reasons[search.target] = str(missed)
            if search.region:
                if regions is not None:
                    regions[search.target] = search.region
                search.log("visible_only", "画像上の領域を保存しました。道具の位置は未確定です")
            else:
                search.log("initial_miss", "位置を確定できませんでした")
            return None
        saved = job["args"].get("initial_tool")
        if saved is None:
            search.log("unavailable", "使用できる位置がありません")
            error = TargetNotDetected("D435・" + search.label, search.attempts + 1)
            stop.fail(error)
            raise error from missed
        settings = {k:config["cameras"][k] for k in ("d435", "max_age_ms", "wait_seconds")}
        try:
            with closing(LiveCameras(settings)) as camera:
                frame = capture_d435_frame(camera, stop, monotonic_ns(), depth_only=True, session=missed.session_id)
            if stop.is_set():
                raise InterruptedError("停止しました")
            recheck = {k:frame[k] for k in ("session_id", "sequence", "monotonic_ns")}
            taught.validate_initial_tool(config, name, job["run_id"], saved, job["args"]["after_ns"], recheck)
        except (ValueError, ObservationUnavailable) as exc:
            search.log("observation_error", f"開始時の位置を使用できません。{exc}")
            raise
        search.log("initial_fallback", "この実行の開始時に測った位置を採用しました",
                   observation_ns=saved["monotonic_ns"], recheck=recheck, **recognition_position(saved))
        return dict(saved, selection="initial_fallback", recheck=recheck)
    except (ObservationUnavailable, ValueError) as exc:
        search.log("observation_error", f"D435の観測を使用できません。{exc}")
        raise
    selection = "initial" if initial else "redetected"
    method = "QwenとD435深度" if "qwen_recovery" in shot["quality"] else "D435深度"
    if shot["quality"].get("continuous_depth"):
        method = "D435の常時認識"
    position = "XYと録画の高さ" if shot.get("height_source") == "teaching" else "位置"
    action = f"で測った{position}を保存しました" if initial else f"で再検出した{position}を採用しました"
    search.log(selection, method + action, observation_ns=shot["monotonic_ns"], sequence=shot["sequence"],
               session_id=shot["session_id"], **recognition_position(shot))
    if initial and search.region and regions is not None:
        regions[search.target] = search.region
    return dict(shot, selection=selection)


def observe_startup_target(service, job, stop, name, key, after_ns, regions, reasons=None):
    args = dict(target=name, after_ns=after_ns)
    if key in regions:
        args["initial_region"] = regions[key]
    if name == "kensui":
        args["purpose"] = job["args"].get("kensui_purpose", "pour")
        result = observe_kensui(dict(job, args=args), stop, service.bowl_mount, service.bowl_geometry, initial=True,
                                observations=service.tool_observations)
        if result.get("region"):
            regions[key] = result["region"]
        if reasons is not None and result.get("reason"):
            reasons[key] = result["reason"]
        return result["outputs"].get("initial_kensui")
    if key == "bowl" and job["args"].get("allow_bowl_contents"):
        args["allow_contents"] = True
    return observe_one(service, dict(job, args=args), stop, name, initial=True, regions=regions, reasons=reasons)


def observe_initial_tools(service, job, stop):
    names = job["args"]["targets"]
    targets = {taught.tool_identity(name)[0]: name for name in names}
    if not targets or len(targets) != len(names):
        raise ValueError("開始時に認識する道具の一覧が無効です")
    anchors, regions, views = {}, {}, []
    scanned = set()
    after_ns, session = 0, None
    live = job["mode"] == "live"
    view_count = len(STARTUP_SEARCH_OFFSETS_M) if live else 0
    reasons = {}
    observation_errors = set()
    report = dict(requested=list(targets), observations=anchors, regions=regions, search_views=views,
                  reasons=reasons, visible_only=[], missing=[])
    write(step_dir(job) / "initial-tools.json", report)
    for view in range(view_count + 1):
        if stop.is_set():
            raise InterruptedError("停止しました")
        pending = [key for key in targets if key not in anchors]
        if view:
            if steps := job["args"].get("preflight_steps"):
                # The optional camera-clearing maneuver is the first possible motion.
                check = job.ask("check-motion-plan", steps=steps, observations=dict(initial_tools=anchors),
                                search_view=view)
                path = run_dir(job) / "motion-preflight.json"
                if path.is_file():
                    check = include_search_views(read(path), check)
                write(path, check)
                if check["state"] == "failed":
                    raise MotionCheckFailed("道具の再探索で手先を退避する前の到達範囲チェックで停止しました。\n" + check["message"])
            for key in pending:
                log_recognition(job, key, "start", "ee_search", f"開始時の{GRASP_NAMES.get(key, '茶碗')}："
                                f"手先を退避してD435で再探索します（{view}/{view_count}）", view=view)
            move = job.ask("clear-startup-view", view=view)
            after_ns = move["observed_ns"]
            views.append(dict(view=view, targets=pending, observed_ns=after_ns, palm_xyz_m=move["palm_xyz_m"]))
            write(step_dir(job) / "initial-tools.json", report)
            for key in pending:
                log_recognition(job, key, "start", "ee_search_ready", f"開始時の{GRASP_NAMES.get(key, '茶碗')}："
                                "手先の退避を実測で確認し、新しいD435画像で再検出しています",
                                view=view, observed_ns=after_ns)
        for key in pending:
            if stop.is_set():
                raise InterruptedError("停止しました")
            try:
                shot = observe_startup_target(service, job, stop, targets[key], key, after_ns, regions, reasons)
                if shot is not None and live and (shot["monotonic_ns"] <= after_ns or
                        session is not None and shot["session_id"] != session):
                    raise ObservationUnavailable("D435の撮影時刻またはセッションが一致しません")
            except InterruptedError:
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                reasons[key] = str(exc)
                observation_errors.add(key)
                shot = None
            scanned.add(key)
            if shot is not None:
                if live:
                    session = shot["session_id"]
                anchors[key] = shot
                reasons.pop(key, None)
            report["visible_only"] = [k for k in targets if k not in anchors and k in regions]
            report["missing"] = [k for k in targets if k in scanned and k not in anchors and k not in regions]
            write(step_dir(job) / "initial-tools.json", report)
        if len(anchors) == len(targets):
            return dict(outputs=dict(initial_tools=anchors, initial_tool_regions=regions),
                        requested=list(targets), visible_only=[], missing=[], search_views=views)
        if observation_errors:
            break  # Report all reads from this view before attempting a camera-clearing movement.
    missing = [key for key in targets if key not in anchors]
    labels = "・".join(GRASP_NAMES.get(key, "茶碗") for key in missing)
    message = f"開始時の道具探索で{labels}の位置を確定できませんでした（手先の退避{len(views)}回）。"
    for key in missing:
        status = "画像内に候補はありますが、位置を確定できません。" if key in regions else "画像内で位置を特定できません。"
        if key in observation_errors:
            status = "D435の観測を使用できません。"
        detail = f"{GRASP_NAMES.get(key, '茶碗')}　{status}" + reasons.get(key, "")
        log_recognition(job, key, "start", "unavailable", detail)
        message += "\n" + detail
    if observation_errors:
        raise ObservationUnavailable(message)
    attempts = (read(profile_path(job))["detection_attempts"] + 1) * (view_count + 1)
    raise TargetNotDetected("D435・" + labels, attempts, message=message)
