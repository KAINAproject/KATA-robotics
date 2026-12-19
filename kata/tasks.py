import copy
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from threading import RLock, Thread
import time
from uuid import UUID

from .detection import MotionCheckFailed, RunSignal, TargetNotDetected
from .grasp_geometry import recorded_section
from .modules import SKILL_SERVICES, recognition_history
from .motion_report import include_search_views, motion_steps, report_for
from .task_plan import selectable_approaches, selectable_dp3, TOOL_TARGETS, initial_tool_args, teaching_name


class Conflict(Exception):
    pass


class TaskUnderstandingError(RuntimeError):
    code = "task_understanding_failed"


def read(path):
    return json.loads(path.read_text())


def active_qwen_recognition(run, events):
    if run["state"] != "running":
        return None
    step = run.get("step")
    check = run.get("preflight", {})
    if check.get("state") == "checking":
        step = check.get("step", step)
    latest = {(row.get("target", "kensui"), row["phase"]): row for row in events
              if row["run_id"] == run["run_id"] and row["step"] == step}
    pending = (row for row in latest.values() if row["event"] == "qwen_started")
    return max(pending, key=lambda row: row["time_ns"], default=None)


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def select_teaching_steps(plan, options, selected, *, return_home=False):
    """Keep the compiled skills for checked actions, with a start pose for each continuous block."""
    spans = {a["id"]: a["reference"] for a in options}
    if [{k:a[k] for k in ("id", "name", "reference")} for a in plan["actions"]] != options:
        raise ValueError("計画の所作と選択画面の教示区間が一致しません")
    compiled = plan["steps"]
    initial = [s for s in compiled if s["skill"] in {"observe-initial-kensui", "observe-initial-tools"}]
    selected_actions = [a for a in plan["actions"] if a["id"] in selected]
    steps = []
    for startup in initial:
        if startup["skill"] == "observe-initial-tools":
            args = initial_tool_args(selected_actions)
            if args["targets"]:
                steps.append(dict(startup, args=args))
        elif startup["args"]["for_action"] in selected:
            steps.append(startup)
    if selected == list(spans):
        return dict(plan, steps=steps + compiled[len(initial):])
    prepare, home, *motion, finish = compiled[len(initial):]
    if (prepare["skill"] != "plan-taught-reference" or home["skill"] != "reference-home-v1"
            or home["args"].get("phase") != "start" or finish["args"].get("phase") != "return"):
        raise ValueError("教示計画の開始・終了姿勢を確認できません")
    steps.append(prepare)
    included = set()
    needs_home = True
    for step in motion:
        owners = set(step["action_ids"])
        if owners.isdisjoint(selected):
            needs_home = True
            continue
        if not owners.issubset(selected):
            raise ValueError("同時に行う所作は一緒に選んでください")
        if needs_home:
            frame = min(spans[i]["start_frame"] for i in owners)
            steps.append(dict(home, args=dict(phase="section" if included else "start", first_frame=frame)))
            needs_home = False
        steps.append(step)
        included.update(owners)
    if included != set(selected):
        raise ValueError("選択した所作に実行区間がありません")
    if return_home:
        steps.append(finish)
    return dict(plan, actions=[a for a in plan["actions"] if a["id"] in included], steps=steps)


def join_right_cup_transfer(plan):
    """Join only adjacent, selected cup actions with no intervening observation."""
    steps = plan["steps"]
    for i, (pick, place) in enumerate(zip(steps, steps[1:])):
        if (pick["skill"] == place["skill"] == "replay-taught-section"
                and pick["profile"] == place["profile"]
                and pick["action_ids"] == [1] and place["action_ids"] == [2]
                and pick["args"] == dict(first_frame=0,last_frame=150,measured_grasp="right-cup",ik_grasp="right-cup")
                and place["args"] == dict(first_frame=150,last_frame=330)):
            joined = dict(pick, args=dict(pick["args"],last_frame=330),action_ids=[1,2])
            return dict(plan,steps=steps[:i]+[joined]+steps[i+2:])
    return plan


def apply_approach_modes(config, task):
    # Both modes use the taught IK section. Only AI snapshots include the policy.
    for action_id, key in selectable_approaches(task).items():
        mode = task["action_refinement_modes"].get(str(action_id), task["refinement_mode"])
        if mode != "ai":
            config.pop(key, None)
            if key == "chasen_dp3":
                feedback = config["utensil_feedback"]
                feedback["targets"] = [t for t in feedback["targets"] if t != "chasen"]


class TaskCatalog:
    def __init__(self, library):
        self.library = library
        self.skills = read(library / "skills.json")
        self.profiles = {p.stem: p for p in (library / "profiles").glob("*.json")}
        self.tasks = {}
        self.action_options = {}
        self.refinement_modes = {}
        self.refinement_actions = {}
        for path in sorted((library / "tasks").glob("*.json"), key=lambda p: p.stem):
            task = read(path)
            kinds = ("steps", "teaching_events", "grasp_excerpt")
            if task["id"] != path.stem or sum(bool(task.get(k)) for k in kinds) != 1:
                raise ValueError(f"Invalid task: {path.name}")
            self.tasks[task["id"]] = task
        for task in self.tasks.values():
            if "teaching_events" in task:
                if task.get("profile") not in self.profiles:
                    raise ValueError("Unknown teaching profile")
                if task["teaching_events"].get("verified"):
                    events = self.verified_annotation(task)["actions"]
                    self.action_options[task["id"]] = [
                        dict(id=e["id"], name=teaching_name(e, f"所作 {e['id']}"), reference=e["reference"])
                        for e in events]
                    profile = self.profile_config(task["id"], task["profile"])
                    grasps = profile.get("grasps", {})
                    bindings = {(b["hand"], b["object"]): name for name, skill in self.skills.items()
                                if (b := skill.get("teaching_refinement")) and b["grasp_window"] in grasps}
                    self.refinement_actions[task["id"]] = {
                        e["id"]: bindings[e["hand"], e["object"]] for e in events
                        if e["action"] == "grasp" and e["confidence"] != "low" and (e["hand"], e["object"]) in bindings
                        and (profile.get("measured_grasps_sha256")
                             or not recorded_section(profile, e["reference"]["start_frame"], e["reference"]["stop_frame"]))}
                    if self.refinement_actions[task["id"]]:
                        available = ("replay", "ai", "ik") if profile.get("measured_grasps_sha256") else ("ai", "ik")
                        modes = tuple(task.get("refinement_modes", available))
                        if not modes or any(mode not in available for mode in modes):
                            raise ValueError(f"Invalid grasp modes for {task['id']}")
                        self.refinement_modes[task["id"]] = modes
            elif "grasp_excerpt" in task:
                self.refinement_modes[task["id"]] = ("ai", "ik")
            elif "steps" in task:
                steps = self.expand(task["steps"], (task["id"],))
                if any(s["skill"] == "correct-cup-wrist-dp" for s in steps):
                    self.refinement_modes[task["id"]] = ("ai", "ik")
                elif any(s.get("args", {}).get("ik_only") for s in steps):
                    self.refinement_modes[task["id"]] = ("ik",)

    def verified_annotation(self, source):
        pin = source["teaching_events"]["verified"]
        if Path(pin["file"]).name != pin["file"]:
            raise ValueError("Invalid verified annotation filename")
        data = (self.library / "annotations" / pin["file"]).read_bytes()
        if sha256(data).hexdigest() != pin["sha256"]:
            raise ValueError("Teaching annotation differs from the source task")
        return json.loads(data)

    def grasp_steps(self, excerpt, action, refinement_mode):
        source = self.tasks[excerpt["task"]]
        annotation = self.verified_annotation(source)
        skill = excerpt["skill"]
        binding = self.skills[skill]["teaching_refinement"]
        events = [e for e in annotation["actions"] if e["action"] == "grasp"
                  and (e["hand"], e["object"]) == (binding["hand"], binding["object"])
                  and (e.get("terminal_refinement") or {}).get("skill") == skill]
        if len(events) != 1:
            raise ValueError("Grasp excerpt needs one matching grasp in the source teaching")
        event = events[0]
        first = event["reference"]["start_frame"]
        # As in the full plan, consecutive motions share the sample at the action change.
        last = min(event["reference"]["stop_frame"], annotation["reference"]["frames"] - 1)
        if not 0 <= first < event["event_frame"] < last:
            raise ValueError("Grasp excerpt must include approach and finger closure")
        window = binding["grasp_window"]
        profile = source["profile"]
        home = dict(skill="reference-home-v1", profile=profile, args=dict(first_frame=first))
        if action == "home":
            return [home]
        steps = [
            dict(skill="plan-taught-reference", profile=profile),
            dict(home, args=dict(phase="start", first_frame=first)),
        ]
        if refinement_mode == "ik":
            return steps + [dict(skill="replay-taught-section", profile=profile,
                                 args=dict(first_frame=first, last_frame=last, ik_grasp=window))]
        return steps + [
            dict(skill="replay-taught-section", profile=profile, args=dict(first_frame=first, until=window)),
            dict(skill=skill, profile=profile),
            dict(skill="replay-taught-section", profile=profile, args=dict(after=window, last_frame=last)),
        ]

    def expand(self, steps, stack=()):
        result = []
        for step in steps:
            skill = self.skills[step["skill"]]
            if step["profile"] not in self.profiles:
                raise ValueError("Unknown skill profile")
            if "steps" in skill:
                group = step["skill"]
                if group in stack:
                    raise ValueError("Recursive skill group")
                nested = [dict(step, skill=name) for name in skill["steps"]]
                result.extend(self.expand(nested, (*stack, group)))
            elif "recipe" in skill:
                recipe = skill["recipe"]
                if recipe in stack:
                    raise ValueError("Recursive skill recipe")
                nested = [dict(item, profile=step["profile"]) for item in self.tasks[recipe]["steps"]]
                result.extend(self.expand(nested, (*stack, recipe)))
            else:
                if skill["service"] not in SKILL_SERVICES:
                    raise ValueError("Unknown skill service")
                result.append(step)
        return result

    def steps(self, task_id, action, refinement_mode=None):
        if task_id not in self.tasks or action not in {"start", "home"}:
            raise ValueError("タスクまたは操作が見つかりません")
        task = self.tasks[task_id]
        if "grasp_excerpt" in task:
            return self.expand(self.grasp_steps(task["grasp_excerpt"], action, refinement_mode))
        if action == "home":
            profile = task["profile"] if "teaching_events" in task else task["steps"][0]["profile"]
            return [{"skill": "reference-home-v1", "profile": profile}]
        if "teaching_events" in task:
            raise ValueError("通し教示のスキル列はQwenのタスク計画から取得します")
        steps = self.expand(task["steps"])
        if refinement_mode == "ik":
            steps = [s for s in steps if s["skill"] != "correct-cup-wrist-dp"]
            steps = [dict(s, args=dict(s["args"], ik_only=True))
                     if s["skill"] in {"approach-cup-ik", "carry-cup-ik"} else s for s in steps]
        return steps

    def planning_inputs(self, task_id, refinement_mode=None):
        task = self.tasks[task_id]
        if "teaching_events" in task:
            return [], {task["profile"]}
        steps = self.steps(task_id, "start", refinement_mode)
        return steps, {step["profile"] for step in steps}

    def profile_config(self, task_id, name):
        config = read(self.profiles[name])
        task = self.tasks[task_id]
        if name != task.get("profile"):
            return config
        for key in ("right_cup_dp3", "kettle_dp3", "left_cup_dp3", "chakin_dp3", "chasen_dp3", "caddy_dp3"):
            if key in task:
                config[key] = task[key]
        for key in selectable_approaches(task).values():
            if key.endswith("_vs12"):
                config[key] = task[key]
        if "live_kettle_checkpoint" in task:
            config["grasps"]["kettle"]["live_checkpoint"].update(task["live_kettle_checkpoint"])
        if "reference_travel_pacing" in task:
            config["reference_travel_pacing"] = task["reference_travel_pacing"]
        if "trajectory_prefix" in task:
            config["trajectory_prefix"] = task["trajectory_prefix"]
        if "chasen_put" in task:
            config["chasen_placement"].update(task["chasen_put"])
        if "chasen_motion_edit" in task:
            config["chasen_placement"]["motion_edit"] = task["chasen_motion_edit"]
        if task.get("chasen_release_pose_only"):
            config["chasen_placement"]["release_pose_only"] = True
            config["chasen_placement"].update(task.get("chasen_release_tolerance", {}))
        if "held_whisk_source" in task:
            config["chasen_placement"]["held_whisk_source"] = task["held_whisk_source"]
        if "chasen_placement_bowl_center" in task:
            config["chasen_placement"]["reference_bowl_center"] = task["chasen_placement_bowl_center"]
        if "recorded_height_targets" in task:
            config["recorded_height_targets"] = task["recorded_height_targets"]
        if "measured_grasps_sha256" in task:
            config["measured_grasps_sha256"] = task["measured_grasps_sha256"]
        if "caddy_reference_sha256" in task:
            config["caddy_reference_sha256"] = task["caddy_reference_sha256"]
        if "caddy_arm_reference" in task:
            config["caddy_arm_reference"] = task["caddy_arm_reference"]
        if "grasp_predictions_sha256" in task:
            config["grasp_predictions_sha256"] = task["grasp_predictions_sha256"]
        if source := task.get("recorded_grasp"):
            original = config["grasps"][source["target"]]
            if "measured_grasps_sha256" not in task:
                del config["grasps"][source["target"]]
            config["recorded_grasp"] = dict(source, side=original["side"])
        if "recorded_sections" in task:
            config["recorded_sections"] = task["recorded_sections"]
        if "idle_fingers" in task:
            config["idle_fingers"] = task["idle_fingers"]
            config["recorded_sections"] = copy.deepcopy(config["recorded_sections"])
            for source in config["recorded_sections"]:
                if source["side"] == "both":
                    first, last = source["frame_pairs"][0][0], source["frame_pairs"][-1][0]
                    source["idle_fingers"] = [r for r in config["idle_fingers"]
                                              if r["first"] < last and first < r["last"]]
        if "utensil_feedback" in task:
            config["utensil_feedback"] = copy.deepcopy(task["utensil_feedback"])
        if "chakin_reference_tolerance_m" in task:
            config["grasps"]["chakin"]["live_checkpoint"]["anchor_tolerance_m"] = task["chakin_reference_tolerance_m"]
        if "chakin_release" in task:
            config["chakin_placement"].update(task["chakin_release"])
        if "right_cup_prediction_stability" in task:
            config["grasps"]["right-cup"]["live_checkpoint"]["prediction_stability"] = task["right_cup_prediction_stability"]
        if "chasen_grasp_tolerance_m" in task:
            tolerance = task["chasen_grasp_tolerance_m"]
            whisk = config["grasps"]["chasen"]
            whisk.update(closure_position_tolerance_m=tolerance, reference_grasp_tolerance_m=tolerance)
            whisk["live_checkpoint"]["tracking_tolerance_m"] = tolerance
        return config


class TaskRunner:
    def __init__(self, library, runs, mode, run_step, planner=None, diagnoser=None, preflight=None):
        if mode not in {"recorded", "live"}:
            raise ValueError("KATA_MODE must be recorded or live")
        self.catalog = TaskCatalog(library)
        self.runs, self.mode, self.run_step = runs, mode, run_step
        self.planner = planner
        self.diagnoser = diagnoser
        self.preflight = preflight
        self.auto_recovery = mode == "live"
        self.analyzing = set()
        runs.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.worker = None
        self.closed = False
        self.stop = RunSignal()
        self.current = {"state": "idle"}
        index = runs / "latest.json"
        try:
            self.current = read(runs / str(UUID(read(index)["run_id"])) / "state.json")
        except FileNotFoundError:
            pass  # The operator may have archived the latest run.
        if "selected_tool_targets" not in self.current:
            for result in self.current.get("results", []):
                if "initial_tools" in result.get("outputs", {}) and "requested" in result:
                    self.current["selected_tool_targets"] = result["requested"]
                    break
        if self.current["state"] in {"running", "stopping"}:
            (runs / self.current["run_id"] / "cancelled").touch()
            self.current.update(state="interrupted", message="実行器が再起動しました")
            if self.current.get("understanding", {}).get("state") == "planning":
                self.current["understanding"]["state"] = "interrupted"
            self._save()

    def _save(self):
        write(self.runs / self.current["run_id"] / "state.json", self.current)

    def set_auto_recovery(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("自動復旧の設定には真偽値が必要です")
        with self.lock:
            if self.current.get("state") == "running":
                write(self.runs / self.current["run_id"] / "auto-recovery.json", enabled)
            self.auto_recovery = enabled
            return dict(state="on" if enabled else "off", run_id=self.current.get("run_id", ""))

    def status(self):
        with self.lock:
            tasks = [{"id": t["id"], "name": t["name"]} for t in self.catalog.tasks.values()]
            for task in tasks:
                if task["id"] in self.catalog.action_options:
                    task["actions"] = self.catalog.action_options[task["id"]]
                if task["id"] in self.catalog.refinement_modes:
                    if self.mode == "live":
                        task["selectable_dp3"] = bool(selectable_dp3(self.catalog.tasks[task["id"]]))
                        task["vs12_actions"] = sorted(i for i, key in selectable_approaches(self.catalog.tasks[task["id"]]).items()
                                                      if key.endswith("_vs12"))
                        task["dp3_actions"] = [rule["action_id"] for key in ("right_cup_dp3", "kettle_dp3", "left_cup_dp3", "chakin_dp3", "chasen_dp3", "caddy_dp3")
                                               if (rule := self.catalog.tasks[task["id"]].get(key))]
                    task["refinement_modes"] = self.catalog.refinement_modes[task["id"]]
                    task["default_action_modes"] = self.catalog.tasks[task["id"]].get("action_refinement_modes", {})
                    ids = set(self.catalog.refinement_actions.get(task["id"], {}))
                    if self.mode == "live":
                        ids.update(selectable_approaches(self.catalog.tasks[task["id"]]))
                    task["refinement_action_ids"] = sorted(ids)
            status = dict(auto_recovery=self.auto_recovery, mode=self.mode, tasks=tasks, run=copy.deepcopy(self.current))
            if "run_id" in self.current:
                notices = self.runs / self.current["run_id"] / "recovery-notices.json"
                if notices.is_file():
                    status["run"]["recovery_notices"] = read(notices)
                events = recognition_history(self.runs / self.current["run_id"])
                if events:
                    status["recognition_log"] = events
                    waiting = active_qwen_recognition(self.current, events)
                    if waiting is not None:
                        status["qwen_recognition"] = waiting
            return status

    def diagnose(self, run_id):
        with self.lock:
            if (not self.diagnoser or run_id != self.current.get("run_id") or self.current.get("state") != "error"
                    or self.current.get("mode") != self.mode):
                raise ValueError("現在のモードでエラーになった試行を選んでください")
            if run_id not in self.analyzing and self.current.get("diagnosis",{}).get("state") != "ready":
                self.analyzing.add(run_id)
                self.current["diagnosis"] = {"state":"analyzing"}
                self._save()
                Thread(target=self._diagnose, args=(copy.deepcopy(self.current),), daemon=True,
                       name="motion-diagnosis").start()
            return copy.deepcopy(self.current)

    def _diagnose(self, state):
        run_id = state["run_id"]
        try:
            result = self.diagnoser(self.runs/run_id, state)
            brief = {k:result[k] for k in ("state","cause","uncertainty","options","side","model")}
            facts = result.get("evidence",{})
            windows = facts.get("joint_windows",[])
            detail = f"停止前の画像 {len(facts.get('images',[]))} 枚"
            if windows:
                tail = windows[-1]
                detail += (f" ／ 腕の最大変化　指令 {max(tail['command_span_deg']):g}°"
                           f"・実測 {max(tail['measured_span_deg']):g}°")
            brief["observations"] = detail
        except Exception as exc:
            brief = dict(state="failed", cause=f"動作診断を完了できませんでした。{exc}")
        with self.lock:
            self.analyzing.discard(run_id)
            if self.current.get("run_id") == run_id:
                self.current["diagnosis"] = brief
                self._save()

    def recover(self, source_id, choice, request_id):
        from .motion_diagnosis import MOVES, VERSION
        with self.lock:
            previous = self.runs / str(UUID(request_id)) / "state.json"
            if previous.is_file():
                saved = read(previous)
                if (saved["mode"] == self.mode and saved.get("recovery",{}).get("source_run") == source_id
                        and saved.get("recovery",{}).get("move") == choice):
                    return saved
                raise Conflict("操作IDが他の試行に使用されています")
            if (self.current.get("run_id") != source_id or self.current["state"] != "error"
                    or self.current["mode"] != self.mode):
                raise Conflict("選択した失敗試行と現在の状態が一致しません")
            directory = self.runs / str(UUID(source_id))
            path = directory/"motion-diagnosis.json"
            result = read(path) if path.is_file() else {}
            ids = [o["id"] for o in result.get("options", [])]
            if (result.get("version") != VERSION or result.get("run_id") != source_id or result.get("state") != "ready"
                    or choice not in MOVES or choice not in ids or result.get("side") not in ("right","left")):
                raise ValueError("保存された診断から動作を選んでください")
            step = directory/f"step-{self.current['step']}"/"request.json"
            profile = read(step)["profile"] if step.is_file() else self.catalog.steps(self.current["task"],"home")[0]["profile"]
            recovery = dict(source_run=source_id, move=choice, side=result["side"], profile=profile)
            return self.start(self.current["task"], "recover", request_id, recovery=recovery)

    def start(self, task_id, action, request_id, *, recovery=None, action_ids=None,
              refinement_mode=None, action_refinement_modes=None):
        if task_id not in self.catalog.tasks or (action not in {"start","home","check"} and not (action=="recover" and recovery)):
            raise ValueError("タスクまたは操作が見つかりません")
        if action == "check" and (not self.preflight or not self.planner or not action_ids):
            raise ValueError("到達チェックには所作の選択と事前チェック機能が必要です")
        uses_plan = action in {"start", "check"}
        task = self.catalog.tasks[task_id]
        options = self.catalog.action_options.get(task_id, []) if not recovery else []
        all_ids = [a["id"] for a in options]
        selected = all_ids
        if action_ids is not None:
            if (not isinstance(action_ids, list) or not action_ids
                    or any(type(i) is not int or i not in all_ids for i in action_ids)
                    or len(set(action_ids)) != len(action_ids)):
                raise ValueError("教示にある所作を1つ以上、重複せずに選んでください")
            selected = [i for i in all_ids if i in action_ids]
        modes = self.catalog.refinement_modes.get(task_id, ()) if uses_plan else ()
        if refinement_mode is not None and refinement_mode not in modes:
            raise ValueError("このタスクでは指定された把持方式を選べません")
        overrides = {} if action_refinement_modes is None else action_refinement_modes
        eligible = set(self.catalog.refinement_actions.get(task_id, {}))
        if self.mode == "live":
            eligible.update(selectable_approaches(task))
        selected_grasps = {str(i) for i in selected if i in eligible}
        if (not isinstance(overrides, dict) or (overrides and (not uses_plan or refinement_mode is None))
                or any(key not in selected_grasps or mode not in modes
                       for key, mode in overrides.items())):
            raise ValueError("把持方式は実行する把持所作にだけ指定できます")
        effective_mode = refinement_mode if refinement_mode is not None else next(iter(modes), None)
        if effective_mode and "teaching_events" in task:
            defaults = {key: mode for key, mode in task.get("action_refinement_modes", {}).items()
                        if key in selected_grasps}
            overrides = {**defaults, **overrides}
            # DP3 interrupts the measured approach inside the IK section, not the old wrist policy.
            for key in ("right_cup_dp3", "kettle_dp3", "left_cup_dp3", "chakin_dp3", "chasen_dp3", "caddy_dp3"):
                if self.mode == "live" and not task.get("selectable_dp3") and (rule := task.get(key)) and str(rule["action_id"]) in selected_grasps:
                    overrides[str(rule["action_id"])] = "ik"
        if "teaching_events" in task and (refinement_mode is not None or "refinement_mode" in task):
            task = dict(task, refinement_mode=effective_mode, action_refinement_modes=overrides)
        planned = uses_plan and self.planner is not None
        if recovery:
            profiles = {recovery["profile"]}
            steps = [dict(skill="correct-robot-motion", profile=recovery["profile"], args=recovery)]
        elif planned:
            steps, profiles = self.catalog.planning_inputs(task_id, refinement_mode)
        else:
            steps = self.catalog.steps(task_id, action, refinement_mode)
            profiles = {step["profile"] for step in steps}
        recording = {"recording_task": task["recording_task"]} if "recording_task" in task else {}
        if selected:
            first = next(a["reference"]["start_frame"] for a in options if a["id"] == selected[0])
            recording.update(selected_action_ids=selected, reference_start_frame=first)
            if action == "home":
                steps[0]["args"] = {"first_frame": first}
        if "grasp_excerpt" in task:
            source_steps = self.catalog.steps(task_id, "home") if recovery else steps
            home = next(step for step in source_steps if step["skill"] == "reference-home-v1")
            recording = dict(recording_task=task["grasp_excerpt"]["task"], reference_start_frame=home["args"]["first_frame"])
        run_id = str(UUID(request_id))
        with self.lock:
            dest = self.runs / run_id
            if (dest / "state.json").is_file():
                previous = read(dest / "state.json")
                if ((previous["task"], previous["action"], previous["mode"]) != (task_id, action, self.mode)
                        or previous.get("selected_action_ids", all_ids) != selected
                        or previous.get("refinement_mode", next(iter(modes), None)) != effective_mode
                        or previous.get("action_refinement_modes", {}) != overrides
                        or previous.get("refinement_mode_explicit", False) != ("refinement_mode" in task)):
                    raise Conflict("同じ操作IDが別の実行に使用されています")
                return previous
            if (dest / "teaching.json").exists():
                raise Conflict("このIDは録画で使用されています")
            if self.worker is not None or self.closed:
                raise Conflict("実行中の操作があります")
            snapshots = {}
            for name in profiles:
                config = (read(self.runs/recovery["source_run"]/"profiles"/(name+".json")) if recovery
                          else self.catalog.profile_config(task_id, name))
                if recovery and name == "sadocomplete" and task.get("chasen_release_pose_only"):
                    config["chasen_placement"]["release_pose_only"] = True
                    config["chasen_placement"].update(task.get("chasen_release_tolerance", {}))
                if self.mode == "live" and name == "sadocomplete" and not recovery:
                    from .kettle_edit import with_saved_edit
                    config = with_saved_edit(config, self.runs)
                    apply_approach_modes(config, task)
                snapshots[name] = config
            try:
                dest.mkdir()
            except FileExistsError:
                raise Conflict("この実行IDは使用済みです") from None
            (dest / "profiles").mkdir()
            for name, config in snapshots.items():
                write(dest / "profiles" / (name + ".json"), config)
            write(dest / "auto-recovery.json", self.auto_recovery)
            self.stop = RunSignal()
            self.current = dict(run_id=run_id, task=task_id, action=action, mode=self.mode,
                                state="running", message="準備中", results=[], started_ns=time.time_ns(), **recording)
            if effective_mode:
                self.current.update(refinement_mode=effective_mode, action_refinement_modes=overrides)
            if "refinement_mode" in task:
                self.current["refinement_mode_explicit"] = True
            if recovery:
                self.current["recovery"] = recovery
            if planned:
                self.current.update(understanding={"state":"planning"}, message="実行計画を準備中")
            self._save()
            write(self.runs / "latest.json", {"run_id": run_id})
            self.worker = Thread(target=self._run, args=(task, steps, planned, dest), name="kata-task")
            self.worker.start()
            return copy.deepcopy(self.current)

    def _progress(self, message):
        with self.lock:
            if not self.stop.is_set():
                names = [a["name"] for a in self.current.get("current_actions", [])]
                self.current["message"] = " · ".join([*names, message])
                self._save()

    def _accept_plan(self, task, recipe, dest):
        try:
            plan = self.planner(task, recipe, dest, self.mode, self.stop)
            if self.stop.is_set():
                raise InterruptedError()
            if (plan["schema"] != "kata-task-plan-v1" or plan["task"] != task["id"] or not plan["steps"]
                    or any(not (dest/"profiles"/(s["profile"]+".json")).is_file() for s in plan["steps"])):
                raise ValueError("Task plan and run profiles differ")
            selected = self.current.get("selected_action_ids")
            if selected:
                plan = select_teaching_steps(plan, self.catalog.action_options[task["id"]], selected,
                                             return_home=task.get("return_home_after_selection", False))
            if (self.mode == "live" and task["id"] == "sadocompletev3.1"
                    and task.get("action_refinement_modes",{}).get("1",task.get("refinement_mode")) == "ai"):
                plan = join_right_cup_transfer(plan)
            steps = self.catalog.expand(plan["steps"])
            actions = {a["id"]:a for a in plan["actions"]}
            if any(i not in actions for step in steps for i in step["action_ids"]):
                raise ValueError("Unknown action in task plan")
            if "refinement_mode" in task:
                overrides = task["action_refinement_modes"]
                for action_id, policy in self.catalog.refinement_actions[task["id"]].items():
                    if action_id not in actions:
                        continue
                    mode = overrides.get(str(action_id), task["refinement_mode"])
                    if action_id in selectable_approaches(task):
                        mode = "ik"
                    window = self.catalog.skills[policy]["teaching_refinement"]["grasp_window"]
                    own = [s for s in steps if action_id in s["action_ids"]]
                    ai = any(s["skill"] == policy for s in own)
                    ik = any(s["skill"] == "replay-taught-section" and s["args"].get("ik_grasp") == window for s in own)
                    if (ai, ik) != (mode == "ai", mode == "ik"):
                        raise ValueError(f"所作 {action_id} の計画が指定された把持方式と一致しません")
            write(dest/"task-plan.json",plan)
            with self.lock:
                self.current["understanding"] = dict(state="ready", model=plan["model"],
                    input_sha256=plan["input_sha256"], action_count=len(actions), steps=len(steps))
                if "plan_result" in plan:
                    self.current["understanding"]["plan_result"] = plan["plan_result"]
                self._save()
            return steps, actions
        except InterruptedError:
            raise
        except Exception as exc:
            raise TaskUnderstandingError(f"Qwenのタスク理解に失敗しました。{exc}") from exc

    def _check_motion(self, dest, number, checks, inputs, initial_failure=None):
        with self.lock:
            if initial_failure is None:
                self.current.update(step=number, skill="check-motion-plan", current_actions=[])
            message = "全動作を事前チェック中"
            if initial_failure:
                message = f"{initial_failure['label']}で停止しました。\n{initial_failure['issues'][0]['text']}\n選択した所作の到達範囲を確認中です。"
            self.current.update(message=message, preflight={"state": "checking", "step": number})
            self._save()
        try:
            report = self.preflight(dest, self.mode, number, checks, inputs)
        except InterruptedError:
            raise
        except Exception as exc:
            report = report_for([dict(step=number, label="事前チェック", issues=[dict(text=str(exc))], pending=[])])
        if initial_failure:
            report = report_for([initial_failure, *report["rows"]])
        path = dest/"motion-preflight.json"
        if path.is_file():
            report = include_search_views(read(path), report)
        write(path, report)
        with self.lock:
            self.current["preflight"] = report
            self._save()
        if self.stop.is_set():
            raise InterruptedError()
        if report["state"] == "failed" and not initial_failure:
            raise MotionCheckFailed(report["message"])

    def _run(self, task, steps, planned, dest):
        terminal = "complete"
        message = "初期姿勢の処理が完了しました" if self.current["action"] == "home" else "再生処理が完了しました"
        if self.current["action"] == "recover":
            message = "選択したロボットの修正動作が完了しました"
        problem = None
        failure_ns = None
        inputs = {}
        actions = {}
        dispatched = False
        checks = []
        gate = 0
        owner = (dest / "owner.lock").open("a")
        fcntl.flock(owner, fcntl.LOCK_EX)
        try:
            if planned:
                steps, actions = self._accept_plan(task, steps, dest)
                if "teaching_events" in task:
                    targets = initial_tool_args(actions.values())["targets"]
                    inputs["selected_tool_targets"] = targets
                    with self.lock:
                        self.current["selected_tool_targets"] = targets
                        self._save()
            if self.current["action"] == "check":
                checks = motion_steps(steps, actions, self.catalog.skills)
                # Normal startup observation can move the wrists to clear the camera.
                # Rehearse directly, using only the inspection skills for live inputs.
                self._check_motion(dest, 1, checks, inputs)
                report = self.current["preflight"]
                pending = sum(bool(row["pending"]) for row in report["rows"])
                message = f"到達チェック完了（{len(report['rows'])}区間）。確認した範囲で問題はありません。"
                if pending:
                    message += f"{pending}区間は実行時に再確認が必要です。"
                return
            if self.preflight and self.current["action"] != "home":
                checks = motion_steps(steps, actions, self.catalog.skills)
                # Obtain the scene first. Generate the executable plan after the check so its
                # freshness window does not include time spent inspecting the whole task.
                # The perception service checks the plan before any optional search movement.
                while gate < len(steps) and steps[gate]["skill"] in {
                        "observe-initial-tools", "observe-initial-kensui", "observe-anchor"}:
                    gate += 1
            for i, step in enumerate(steps):
                if self.stop.is_set():
                    raise InterruptedError()
                if checks and i == gate:
                    self._check_motion(dest, i+1, checks, inputs)
                with self.lock:
                    self.current.update(step=i + 1, skill=step["skill"])
                    if planned:
                        ids = step["action_ids"]
                        following = next((s["action_ids"] for s in steps[i+1:]
                                          if s["action_ids"] and s["action_ids"] != ids), [])
                        self.current["current_actions"] = [actions[k] for k in ids]
                        self.current["next_actions"] = [actions[k] for k in following]
                    self._save()
                skill = dict(self.catalog.skills[step["skill"]], id=step["skill"], args=step.get("args", {}), inputs=inputs.copy())
                if checks and step["skill"] == "observe-initial-tools":
                    skill["args"] = dict(skill["args"], preflight_steps=checks)
                if planned:
                    skill["task_name"] = "・".join(actions[k]["name"] for k in step["action_ids"])
                dispatched = True
                try:
                    result = self.run_step(skill, self.catalog.profiles[step["profile"]], self.mode,
                                           dest / f"step-{i + 1}", self.stop, self._progress)
                except (InterruptedError, MotionCheckFailed):
                    raise
                except Exception as exc:
                    if checks and i < gate and not self.stop.is_set():
                        snapshot = dest / f"step-{i+1}" / "initial-tools.json"
                        if snapshot.is_file():
                            inputs["initial_tools"] = read(snapshot)["observations"]
                        observations = dict(inputs, initial_observation_failed=True)
                        self._check_motion(dest, i+1, checks, observations, dict(step=i+1, label=skill["name"],
                                           skill=skill["id"], pending=[], issues=[dict(text=str(exc))]))
                    raise
                with self.lock:
                    if self.current["action"] == "recover":
                        self.current["correction_result"] = dict(label=result["label"], commanded_deg=result["commanded_delta_deg"],
                                                                 measured_deg=result["measured_delta_deg"])
                        message = f"修正動作の完了　{result['label']}。実測の変化 {result['measured_delta_deg']:+g}°"
                    elif task.get("return_home_after_selection") and result.get("phase") == "return":
                        message = "所作が完了し、通しの初期姿勢に戻りました"
                    self.current["results"].append(result)
                    inputs.update(result.get("outputs", {}))
                    if planned and "initial_tools" in inputs:
                        # A grasp, carry or placement makes the original location unsuitable for a later action.
                        following_ids = steps[i+1]["action_ids"] if i+1 < len(steps) else ()
                        for key in set(step["action_ids"]).difference(following_ids):
                            action = actions[key]
                            changed = {TOOL_TARGETS.get(action["object"])}
                            if action["action"] == "place" and action["destination"] == "bowl":
                                changed.add("bowl")  # The opening now contains another utensil.
                            inputs["initial_tools"] = {k:v for k,v in inputs["initial_tools"].items() if k not in changed}
                            inputs["initial_tool_regions"] = {k:v for k,v in inputs.get("initial_tool_regions", {}).items()
                                                             if k not in changed}
                    self._save()
        except InterruptedError:
            terminal, message = "stopped", "停止しました"
        except Exception as exc:
            failure_ns = time.monotonic_ns()
            problem = exc
        finally:
            try:
                if dispatched and hasattr(self.run_step, "finish"):
                    summary = self.run_step.finish(dest, self.mode, problem is not None or self.stop.is_set())
                    if summary:
                        with self.lock:
                            self.current["io"] = summary
            except Exception as exc:
                problem = problem or exc
            finally:
                owner.close()
            review = None
            problem = self.stop.failure or problem
            if (problem is not None and self.mode == "live" and dispatched and (self.stop.failure or not self.stop.is_set())
                    and hasattr(self.run_step, "assess_failure")):
                prior = dest / f"step-{self.current['step']}" / "qwen-readiness.json"
                if prior.is_file():
                    review = read(prior)
                    if review.get("decision") == "can_continue" or review.get("state") == "checking":
                        # The retry failed. Its earlier authorization is no longer valid.
                        review = dict(state="retry_failed", decision="human_check", checkpoint_review=review,
                                      reason="再確認後もエラーが解消しなかったため停止しました。")
                elif not (step.get("args", {}).get("measured_grasp") or step.get("args", {}).get("ik_grasp")
                          or any(a.get("action") == "grasp" for a in self.current.get("current_actions", []))
                          or "grasp" in step["skill"]):
                    # Grasp reviews require stationary feedback from the trajectory service.
                    with self.lock:
                        self.current.update(readiness=dict(state="checking"), message="D435で現在の所作を続けられるかQwenが確認中")
                        self._save()
                        snapshot = copy.deepcopy(self.current)
                    try:
                        review = self.run_step.assess_failure(dest, snapshot, step["profile"], problem)
                    except InterruptedError:
                        review = dict(state="stopped", decision="human_check", reason="続行判断を停止しました")
                    except Exception as exc:
                        review = dict(state="failed", decision="human_check", reason=f"続行判断を取得できませんでした。{exc}")
                if review is not None:
                    write(dest / "qwen-readiness.json", review)
            with self.lock:
                error = None
                if review is not None:
                    self.current["readiness"] = review
                if isinstance(problem, MotionCheckFailed) and (dest/"motion-preflight.json").is_file():
                    self.current["preflight"] = read(dest/"motion-preflight.json")
                if self.stop.failure is not None:
                    problem = self.stop.failure
                elif self.stop.is_set():
                    terminal, message, problem = "stopped", "停止しました", None
                if terminal == "stopped" and self.current.get("preflight", {}).get("state") == "checking":
                    self.current["preflight"] = dict(state="stopped", message="事前チェックを停止しました")
                if problem is not None:
                    terminal, message = "error", str(problem)
                    if review and review.get("state") == "retry_failed":
                        message += " ／ " + review["reason"]
                    elif review:
                        verdict = {"can_continue": "続行可能と判断", "needs_adjustment": "調整が必要", "human_check": "現場確認が必要"}
                        message += f" ／ Qwen：{verdict[review['decision']]}。{review.get('observation', '')} {review['reason']} {review.get('next_check', '')}"
                    if self.auto_recovery and self.current["action"] != "check":
                        self.current["operator_call"] = "ロボットが停止しました。現場の確認をお願いします。"
                    self.current["failure_monotonic_ns"] = failure_ns or time.monotonic_ns()
                    error = {"code": getattr(problem, "code", "execution_error")}
                    if isinstance(problem, MotionCheckFailed):
                        self.current["skill"] = "check-motion-plan"
                    if isinstance(problem, TargetNotDetected):
                        error.update(source=problem.source, attempts=problem.attempts)
                if self.current.get("understanding", {}).get("state") == "planning":
                    self.current["understanding"]["state"] = terminal
                if planned:
                    self.current["next_actions"] = []
                    if terminal == "complete":
                        self.current["current_actions"] = []
                self.current.update(state=terminal, message=message, error=error, ended_ns=time.time_ns())
                try:
                    self._save()
                finally:
                    self.worker = None

    def cancel(self, run_id):
        with self.lock:
            if self.current.get("run_id") != run_id:
                raise Conflict("実行IDが更新されています")
            if self.worker is not None:
                self.stop.set()
                (self.runs / run_id / "stop-review").touch()
                (self.runs / run_id / "cancelled").touch()
                if self.current["action"] != "check" and self.current.get("step") and hasattr(self.run_step, "cancel"):
                    self.run_step.cancel(self.runs / run_id, self.mode)
                self.current.update(state="stopping", message="停止中")
                self._save()
            return copy.deepcopy(self.current)

    def close(self):
        with self.lock:
            self.closed = True
            worker = self.worker
            self.stop.set()
            if worker is not None:
                (self.runs / self.current["run_id"] / "stop-review").touch()
                (self.runs / self.current["run_id"] / "cancelled").touch()
        if worker is not None:
            worker.join()
