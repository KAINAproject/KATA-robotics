"""Rehearse the selected motion skills against the startup scene, without a motion session."""
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.reference_replay.pick_place_hybrid import load_reference, plan, timing
from policies.reference_replay.pinocchio_ik import IKError, IKPathError, TablePinocchioIK
from policies.reference_replay.planner import load_config

from kata import taught
from kata.commands import home_speed
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import FIXED_BOWL_SOURCES, GRASP_NAMES, grasp_window, recorded_section
from kata.modules import profile_path, read, step_dir
from kata.motion_report import report_for
from . import reference_ik, taught_replay


class AtRuntime(Exception):
    """The next target depends on an observation made after a physical movement."""


def pending(row, message):
    if message not in row["pending"]:
        row["pending"].append(message)


def add_problem(row, text, **details):
    issue = dict(text=text, **details)
    if issue not in row["issues"]:
        row["issues"].append(issue)


def intervals(frames):
    for _, group in groupby(enumerate(frames), key=lambda pair: int(pair[1]) - pair[0]):
        values = [int(frame) for _, frame in group]
        yield values[0], values[-1]


def frame_label(first, last):
    return f"フレーム{first}" if first == last else f"フレーム{first}〜{last}"


def ik_problems(row, failures):
    for side in ("right", "left", None):
        items = {}
        for frame, error in failures:
            if error.side == side:
                items.setdefault(int(frame), error)
        for first, last in intervals(sorted(items)):
            label = frame_label(first, last)
            error = items[first]
            if error.tolerances is None:
                add_problem(row, f"{label}　{error}", first_frame=first, last_frame=last)
                continue
            pos, rot = error.tolerances
            hand = "右手" if side == "right" else "左手"
            add_problem(row, f"{label}　{hand}のIKが収束しません。先頭の位置誤差 {error.position_m*1000:.3f} mm"
                        f"（許容 {pos*1000:g} mm）、姿勢誤差 {error.rotation_rad:.4f} rad（許容 {rot:g} rad）",
                        first_frame=first, last_frame=last, side=side, position_mm=error.position_m*1000,
                        rotation_rad=error.rotation_rad, position_limit_mm=pos*1000, rotation_limit_rad=rot)


def check_commands(row, commands, times, frames, config, *, speed=None):
    q, times = np.asarray(commands), np.asarray(times)
    if q.shape != (len(times), 38) or not len(q) or times.ndim != 1:
        raise ValueError("38関節の指令と時刻の件数が一致しません")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("軌道時刻が不正です")
    limits = config["ik"].get("command_joint_limits_rad", {})
    bounds = np.array([limits.get(name, (-3.14, 3.14)) for name in KAINA_COMMAND_NAMES])
    invalid = ~np.isfinite(q) | (q < bounds[:, 0]) | (q > bounds[:, 1])
    def record(mask, reason):
        for joint in np.flatnonzero(mask.any(axis=0)):
            for first, last in intervals(np.unique(frames[mask[:, joint]])):
                name = KAINA_COMMAND_NAMES[joint]
                add_problem(row, f"{frame_label(first, last)}　{name} {reason}",
                            first_frame=first, last_frame=last, joint=name)
    record(invalid, "の関節指令が可動範囲外または非有限です")
    if speed is not None:
        fast = np.abs(np.diff(q, axis=0)) > np.diff(times)[:, None] * speed + 1e-6
        record(np.vstack([np.zeros((1, 38), dtype=bool), fast]), "が設定された指令速度を超えます")


class ModelMotion:
    """Keep model endpoints in memory, including transitions and 50 Hz recorded playback."""
    def __init__(self, config, stop, start):
        self.config, self.stop = config, stop
        self.last_command = start
        self.last_receipt = None
        self._stamp = 0

    def now_ns(self):
        self._stamp = max(self._stamp + 1, time.monotonic_ns())
        return self._stamp

    def check(self):
        if self.stop.is_set():
            raise InterruptedError("停止しました")

    def feedback_sample(self, *, stamp=None):
        self.check()
        pending(self.row, "実行時の関節実測で静止を確認し、指令とのずれは警告")
        if stamp is not None:
            self._stamp = stamp
            return self.last_command.copy(), stamp
        return self.last_command.copy(), self.now_ns()

    def model_feedback(self, settings, after):
        """Advance the stationary model at command rate without sleeping."""
        period_ns = max(1, round(1e9 / settings["command_hz"]))
        stamp = max(self.now_ns(), after + 1)
        deadline = stamp + round(settings["settle_seconds"] * 1e9)
        while stamp < deadline:
            yield self.feedback_sample(stamp=stamp)
            stamp += period_ns

    def feedback(self):
        return self.feedback_sample()[0]

    def segment(self, label, commands, times, *, first_frame=None, preview_indices=None, settle=0., caddy_guard=None):
        self.check()
        if caddy_guard is not None:
            pending(self.row, "棗の握り込み中は送信ごとに実測位置を照合し、ずれは警告")
        begin = self.row.get("first_frame", 0) if first_frame is None or first_frame < 0 else first_frame
        if preview_indices is None:
            frames = np.arange(len(commands)) + begin if first_frame is not None else np.full(len(commands), begin)
        else:
            frames = begin + np.interp(times, np.asarray(times)[preview_indices], np.arange(len(preview_indices))).round().astype(int)
        execution = self.config["execution"]
        speed = home_speed(execution) if label.startswith("home") else execution["max_speed_rad_s"]
        if speed is not None and self.last_command is not None:
            check_commands(self.row, [self.last_command, commands[0]], [0., 1./execution["command_hz"]],
                           np.array([frames[0], frames[0]]), self.config, speed=speed)
        check_commands(self.row, commands, times, frames, self.config, speed=speed)
        if first_frame is not None and first_frame >= 0:
            self.boundary_frame = int(frames[-1])
        self.last_command = np.asarray(commands[-1]).copy()
        self.last_receipt = dict(command=self.last_command.tolist(), sent_ns=self.now_ns())


class RehearsalJob(dict):
    """Only scene reads are supported. All skill artifacts go to a temporary directory."""
    uses_startup_scene = True

    def startup_anchor(self, name, options):
        target, side, _ = taught.tool_identity(name)
        if self.selected_tools is not None and target not in self.selected_tools:
            raise AtRuntime("選択した道具の観測からこの補正位置は確定できません")
        shot = self.anchors.get(target)
        if shot and shot.get("side") == side:
            return shot
        if self.observe is None or target in self.moved:
            return None
        key = name, options.get("allow_contents", False), options.get("purpose")
        if key not in self.observed:
            try:
                result = self.observe("inspect-motion-tools", target=name, allow_bowl_contents=key[1],
                                      kensui_purpose=key[2] or "pour")
                self.observed[key] = result["observation"] or result.get("reason")
            except InterruptedError:
                raise
            except (ValueError, RuntimeError, OSError) as exc:
                self.observed[key] = str(exc)
        shot = self.observed[key]
        if (name == "left-cup" and isinstance(shot, dict) and shot.get("target") == "bowl"
                and shot.get("side") == "right"):
            raise ObservationUnavailable(
                "茶碗は右側で検出されました。両手の間にある黒い盆の手前中央に茶碗を置いて、再実行してください。")
        if not isinstance(shot, dict):
            label = GRASP_NAMES.get(target, "茶碗")
            raise ObservationUnavailable(f"開始時に{label}の位置を確認できませんでした。" + (shot or ""))
        return shot

    def ask(self, skill, **args):
        if not skill.startswith("observe-grasp-"):
            raise ValueError(f"事前検査に未登録の呼び出し {skill}")
        name = args.get("target") or skill.removeprefix("observe-grasp-")
        target, _, _ = taught.tool_identity(name)
        label = GRASP_NAMES.get(target, "茶碗")
        if "held_near_xyz_m" in args:
            raise AtRuntime(f"把持後の{label}の位置と向きを実行時に観測")
        shot = self.startup_anchor(name, args)
        if not shot:
            raise AtRuntime(f"{label}の所作直前の位置で補正軌道を再計算")
        if args.get("allow_contents") and self.needs_opening and "opening" not in shot.get("quality", {}):
            raise AtRuntime("茶巾の入った茶碗の開口を所作直前に観測")
        pending(self.row, f"{label}は開始時の位置で計算、所作直前に再観測")
        return dict(shot)


def taught_step(job, step, config, prepared, motion):
    row = job.row
    _, commands, times, palms = prepared
    args, op = step["args"], step["operation"]
    if op == "replay-taught":
        first, last = taught_replay.section_bounds(args, config, len(times))
    elif step["window"]:
        spec = grasp_window(taught.grasp_profile(config, job["mode"]), step["window"], taught.ROOT)
        first, last = spec["start_frame"], spec["end_frame"]
    else:
        raise ValueError(f"事前検査に未登録の軌道 {step['skill']}")
    row.update(first_frame=first, last_frame=last)
    section = commands[first:last+1]
    source = recorded_section(config, first, last)
    if source:
        dense, clock, knots = taught.recorded_playback(source, commands, first, last)
        frames = first + np.interp(clock, clock[knots], np.arange(len(knots))).round().astype(int)
        check_commands(row, dense, clock, frames, config, speed=config["execution"]["max_speed_rad_s"])
    else:
        check_commands(row, section, times[first:last+1], np.arange(first, last+1), config,
                       speed=config["execution"]["max_speed_rad_s"])
    if motion.last_command is None:
        motion.last_command = commands[first].copy()
    if not job["inputs"].get("last_motion_receipt") or job["inputs"]["last_motion_receipt"]["frame"] != first:
        job["inputs"]["last_motion_receipt"] = dict(frame=first, command=motion.last_command.tolist(),
                                                   sent_ns=motion.now_ns())
    if op == "replay-taught":
        from . import vs12
        for name, action in vs12.TOOLS.items():
            if vs12.enabled(job, config, name) and action in step.get("action_ids", ()):
                vs12.load_model(name, config[name + "_vs12"])
                pending(row, "12次元VSの最終位置と指閉じ条件は所作直前のD435と掌の実測で再確認")
        if args.get("ik_grasp") in ("right-cup", "left-cup") and config.get(args["ik_grasp"].replace("-", "_") + "_dp3"):
            pending(row, "茶碗への接近中に対象の手の点群を検出し、左右別のDP3とIKを検査")
        if config.get("kettle_dp3") and args.get("measured_grasp") == "kettle":
            pending(row, "取っ手から10 cm以内の左手を検出後、実行時にやかんDP3とIKを検査")
        if config.get("chasen_dp3") and args.get("measured_grasp") == "chasen":
            pending(row, "茶筅から10 cm以内の手の点群を検出後、実行時にDP3とIKを検査")
        if config.get("chakin_dp3") and args.get("ik_grasp") == "chakin":
            pending(row, "茶巾から10 cm以内の右手を検出後、実行時にDP3とIKを検査")
        if config.get("caddy_dp3") and (first, last) == (2120, 2281):
            pending(row, "棗から10 cm以内の右手を検出後、実行時にDP3とIKを検査")
        name = args.get("measured_grasp")
        if name in ("chasen", "kettle"):
            rule = config.get(name+"_dp3", {})
            if "training_reference_sha256" in rule:
                from .chasen_live import training_path
                spec = grasp_window(taught.grasp_profile(config, "live"), name, taught.ROOT)
                frame = (np.asarray(spec["reference_object_xyz_m"]), np.eye(3))
                path, clock, _ = training_path(rule, frame,
                                              TablePinocchioIK(np.eye(4), config["ik"]), motion.last_command, hand=int(name == "kettle"))
                check_commands(row, path, clock, first + np.arange(len(path)), config,
                               speed=config["execution"]["max_speed_rad_s"])
        if args.get("ik_grasp") in config.get("utensil_feedback", {}).get("targets", ()):
            pending(row, "接近中と指閉じ直前のD435再観測・掌の実測による補正は実行時に検査")
        placements = [rule for key in ("chakin_placement", "chasen_placement") if (rule := config.get(key))
                      and (key == "chakin_placement" or rule.get("reference"))]
        use_taught_bowl = "bowl" in job.moved and any(
            (first, last) == (rule["first_frame"], rule["last_frame"]) for rule in placements)
        if use_taught_bowl:
            pending(row, "茶碗を移動した後の区間。教示の茶碗位置で検査し、実行時の位置で再計算")
            job.estimated_bowl = True
        try:
            result = taught_replay.replay(job, config, motion.stop, motion=motion, prepared=prepared,
                                          use_taught_bowl=use_taught_bowl)
        except (IKError, GraspNotConverged) as exc:
            if not use_taught_bowl:
                raise
            raise AtRuntime(f"教示の茶碗位置を仮定した場合の問題　{exc}") from exc
        job["inputs"].update(result["outputs"])
        return
    # The policy will predict new targets from future wrist images. Check the
    # object-relative taught grip when it is available, and preserve the modeled handoff.
    name = step["window"]
    pending(row, "手首画像からのDP予測点は実行時に各指令の送信前にIKを確認")
    hand = ("right", "left").index(spec["side"])
    target = palms[last, hand].copy()
    target[:3, 3] = spec["grasp_xyz_m"]
    key = taught.tool_identity(name)[0]
    needs_depth = spec.get("bowl_position_source") in FIXED_BOWL_SOURCES or spec.get("object_position_source") == "fixed_depth"
    shot = job.startup_anchor(name, {}) if job["mode"] == "live" and needs_depth else None
    if shot:
        delta = (np.subtract(shot["xyz_m"], spec["reference_bowl_xyz_m"]) if key == "bowl"
                 else taught.object_offset(config, name, spec, shot, job["run_id"]))
        target[:3, 3] += delta
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    try:
        endpoint, _ = solver.solve(target, commands[last], motion.last_command, hand)
    except IKError as exc:
        # This is an estimated DP endpoint. A live prediction can choose another point.
        pending(row, f"{frame_label(last, last)}　教示から推定した把持点のIKは未収束（{exc}）")
        endpoint = commands[last]
    motion.last_command = np.array(endpoint)
    job["inputs"]["last_motion_receipt"] = dict(frame=last, command=motion.last_command.tolist(), sent_ns=motion.now_ns())


def anchor_plan(job, config, directory, issues):
    reference = load_reference(config)
    initial = job["inputs"].get("initial")
    if not initial:
        return reference, None, reference.joints, None
    _, anchors = reference_ik.scene(job, "initial", config["ee_frame"])
    report = plan(config, reference, initial["frame"], directory/"anchor-plan",
                  {"kind": "live" if job["mode"] == "live" else "bundled_smoke"},
                  detection=(anchors, initial["quality"]), on_ik_failure=lambda f, s, e: issues.append((f, s, e)))
    with np.load(directory/"anchor-plan/trajectory.npz") as arrays:
        return reference, report, arrays["commands"], arrays["time_s"]


def anchor_step(step, row, config, data, issues, mode):
    reference, report, commands, times = data
    if not report:
        raise AtRuntime("開始時のアンカー位置が必要です")
    side = step["args"].get("side", "right")
    hand = ("right", "left").index(side)
    pick, place = reference.phases[2*hand:2*hand+2]
    refresh = report["cup_handover_refresh_frame"]
    right_end = report["kettle_reference_frames"][0]-1
    op = step["operation"]
    ik_only = bool(step["args"].get("ik_only"))
    handoff = pick.commit if ik_only else pick.handoff
    begin, end = (refresh, len(commands)-1) if hand else (0, right_end)
    if mode == "live" and op == "approach":
        angle = step["args"].get("live_thumb_mpa_rad")
        if angle is None and not ik_only:
            angle = config.get("cup_pick", {}).get("thumb_open_mpa_rad", {}).get(side)
        if angle is not None:
            commands = reference_ik.open_thumb_for_grasp(commands, side, pick, place, angle, begin, end,
                          config["cup_pick"]["entry_blend_frames"], ik_only=ik_only)
            times = timing(config, commands)
    if op == "approach":
        first, last = begin, (pick.commit-1 if mode == "live" and not ik_only else handoff)
        if mode == "live" and not ik_only:
            pending(row, "接近から手首補正に切り替える位置は手先の実測で確認")
    elif op == "carry":
        first, last = pick.commit, (len(commands)-1 if hand else right_end)
    elif op == "correct-grasp":
        first, last = handoff, pick.commit
        pending(row, "手首画像からの補正点は実行時に確認")
    elif op == "reference":
        first, last = right_end, refresh
    else:
        raise ValueError(f"事前検査に未登録の軌道 {step['skill']}")
    if hand:
        pending(row, "受け渡し後のカップ位置で軌道を再計算")
    row.update(first_frame=first, last_frame=last)
    check_commands(row, commands[first:last+1], times[first:last+1], np.arange(first, last+1), config,
                   speed=config["execution"]["max_speed_rad_s"])
    for arm in range(2):
        ik_problems(row, [(f,e) for f,s,e in issues if s == arm and first <= f <= last])


def check(job, config, stop):
    args = job["args"]
    inputs = args.get("observations", {})
    steps = args["steps"]
    rows = []
    taught_profile = config.get("schema") == taught.SCHEMA
    if taught_profile:
        config = taught_replay.ik_for_phase(config, preflight=True)
    start = None
    initial_error = None
    if job["mode"] == "live":
        try:
            start = np.array(job.ask("inspect-start-joints")["joints"], dtype=float)
            if start.shape != (38,) or not np.isfinite(start).all():
                raise ValueError("開始時の関節実測が不正です")
        except InterruptedError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            start = None
            initial_error = str(exc)
    path_failures = []
    config = dict(config, ik=dict(config["ik"], report_ik_failures=path_failures.extend, check_cancelled=stop.is_set))
    if view := args.get("search_view"):
        from .startup_search import search_path
        row = dict(step=job["step"], label=f"開始時の道具探索・手先退避{view}", search_view=view,
                   action_ids=[], issues=[], pending=[])
        rows.append(row)
        try:
            if start is None:
                raise ValueError(initial_error or "退避元の関節位置を取得できません")
            source = start if view == 1 else np.asarray(read(step_dir(job)/f"startup-view-{view-1}.json")["command"])
            _, search, clock = search_path(config, source, view)
            check_commands(row, search, clock, np.arange(len(search)), config, speed=home_speed(config["execution"]))
            start = search[-1]
        except InterruptedError:
            raise
        except Exception as exc:
            add_problem(row, str(exc))
    with TemporaryDirectory(prefix="kata-motion-check-") as temp:
        directory = Path(temp)
        model = RehearsalJob(job, inputs=dict(inputs, io={"ready": True}), step=1)
        model.artifact_directory = directory
        targets = next((s["args"]["targets"] for s in steps if s["skill"] == "observe-initial-tools"),
                       inputs.get("selected_tool_targets"))
        model.selected_tools = None if targets is None else {taught.tool_identity(name)[0] for name in targets}
        model.anchors = dict(inputs.get("initial_tools", {}))
        model.observe = (job.ask if job["mode"] == "live" and not args.get("search_view")
                         and not inputs.get("initial_observation_failed") else None)
        model.observed = {}
        model.moved = set()
        if inputs.get("initial_kensui"):
            model.anchors.setdefault("kensui", inputs["initial_kensui"])
        model.needs_opening = taught.needs_bowl_rim(config)
        (directory/"step-1").mkdir()
        anchor_errors = []
        prepared = data = None
        preparation_error = None
        try:
            if taught_profile and any(s["operation"] in ("prepare-taught","replay-taught") or s["window"] for s in steps):
                if "plan" in inputs:
                    prepared = taught_replay.load(dict(job, inputs=inputs), config)
                else:
                    taught_replay.prepare(model, config)
                    model["inputs"]["plan"] = 1
                    prepared = taught_replay.load(model, config)
            elif not taught_profile:
                config = load_config(profile_path(job))
                config["ik"] = dict(config["ik"], check_cancelled=stop.is_set)
                data = anchor_plan(model, config, directory, anchor_errors)
        except InterruptedError:
            raise
        except Exception as exc:
            preparation_error = str(exc)
        motion = ModelMotion(config, stop, start)
        estimated_boundary = False
        for i, step in enumerate(steps):
            motion.check()
            op = step["operation"]
            if op in {"initial-tools", "initial-kensui", "observe", "verify", "prepare-taught", "plan"}:
                continue
            row = dict(step=step["step"], label=step["label"], skill=step["skill"], action_ids=step["action_ids"],
                       issues=[], pending=[])
            rows.append(row)
            motion.row = model.row = row
            motion.boundary_frame = None
            path_failures.clear()
            model.estimated_bowl = False
            if estimated_boundary:
                pending(row, "前区間の終点が未確定のため、教示の境界姿勢から検査")
                estimated_boundary = False
            model["args"] = step["args"]
            model["step"] = step["step"]
            (directory/f"step-{step['step']}").mkdir(exist_ok=True)
            if len(rows) == 1 and initial_error:
                add_problem(row, initial_error)
            try:
                if preparation_error:
                    raise ValueError(preparation_error)
                if op == "home":
                    phase = step["args"].get("phase", "manual")
                    frame = step["args"].get("first_frame", 0)
                    q = (prepared[1] if prepared else taught.base_trajectory(config)["commands"]) if taught_profile else data[2]
                    target = reference_ik.home_target(model, config, q, phase, frame)
                    row.update(first_frame=frame, last_frame=frame)
                    current = target if motion.last_command is None else motion.last_command
                    path, clock, settle = reference_ik.home_path(config["execution"], phase, current, target)
                    motion.segment("home-" + phase, path, clock)
                    if settle or model["mode"] == "live":
                        pending(row, "初期姿勢への移動後に関節実測の静止を確認")
                    model["inputs"]["last_motion_receipt"] = dict(motion.last_receipt, frame=frame)
                elif op == "correct-motion":
                    current = motion.last_command
                    if current is None:
                        current = np.asarray(reference_ik.correction_seed(dict(job, args=step["args"])))
                    target, duration, _, _ = reference_ik.correction_goal(step["args"], config, current)
                    motion.segment("motion_correction", np.array([current, target]), [0., duration])
                elif op.startswith("approach-") and step["skill"].endswith("-dp"):
                    from kata.pickup import pickup_model
                    _, model_spec = pickup_model(config, op.removeprefix("approach-"), mode=job["mode"])
                    fixture = model_spec["replay"]
                    q = taught.arrays(fixture["file"], fixture["sha256"])["joints"][:, -1]
                    check_commands(row, q, np.arange(len(q)), np.arange(len(q)), config)
                    endpoint = job.ask("check-pickup-target", pickup=op.removeprefix("approach-"))
                    check_commands(row, [endpoint["start"], endpoint["command"]], [0., endpoint["duration"]],
                                   np.array([0, 1]), config, speed=config["execution"]["max_speed_rad_s"])
                    row["initial_goal_xyz_m"] = endpoint["goal_xyz_m"]
                    pending(row, "最初の予測点のIKを確認。接近中の新しい手首予測点は送信前に確認")
                elif taught_profile:
                    taught_step(model, step, config, prepared, motion)
                else:
                    anchor_step(step, row, config, data, anchor_errors, job["mode"])
            except InterruptedError:
                raise
            except AtRuntime as exc:
                pending(row, str(exc))
            except IKPathError as exc:
                ik_problems(row, exc.failures)
            except IKError as exc:
                target_row = dict(issues=[]) if path_failures else row
                if motion.boundary_frame is None:
                    add_problem(target_row, str(exc), side=exc.side)
                else:
                    ik_problems(target_row, [(motion.boundary_frame, exc)])
                if path_failures:
                    for issue in target_row["issues"]:
                        pending(row, "未収束点の後の姿勢を仮定した補正　" + issue["text"])
            except (ObservationUnavailable, GraspNotConverged) as exc:
                if path_failures:
                    pending(row, f"未収束点の後の姿勢を仮定した確認　{exc}")
                else:
                    add_problem(row, str(exc))
            except Exception as exc:
                add_problem(row, f"動作を検査できませんでした。{exc}")
            if path_failures:
                failures = dict(issues=[])
                ik_problems(failures, path_failures)
                if model.estimated_bowl:
                    for issue in failures["issues"]:
                        pending(row, "教示の茶碗位置を仮定した場合　" + issue["text"])
                else:
                    row["issues"] = failures["issues"] + row["issues"]
                    pending(row, "未収束点の先は教示姿勢から検査を継続")
            if op == "replay-taught" and prepared and "last_frame" in row:
                last = row["last_frame"]
                receipt = model["inputs"].get("last_motion_receipt", {})
                if receipt.get("frame") != last or row["issues"]:
                    # Continue checking independent later motions from their reference boundary.
                    motion.last_command = prepared[1][last].copy()
                    estimated_boundary = True
                    model["inputs"]["last_motion_receipt"] = dict(frame=last, command=motion.last_command.tolist(),
                                                                sent_ns=motion.now_ns())
            next_ids = steps[i+1]["action_ids"] if i+1 < len(steps) else []
            if set(step["action_ids"]) - set(next_ids):
                for obj in step["moves"]:
                    key = {"cloth":"chakin", "whisk":"chasen", "waste_bowl":"kensui"}.get(obj, obj)
                    model.anchors.pop(key, None)
                    model.moved.add(key)
    return report_for(rows)
