"""Turn Qwen's task decisions into registered skill calls on the original teaching clock."""
from itertools import pairwise
import json

from .grasp_geometry import grasp_windows, recorded_section
from .teaching_events import digest, refinement


def load_teaching(path, profile, bundle):
    data = json.loads(path.read_bytes())
    ref, expected = data["reference"], profile["reference"]
    manifest = bundle / "manifest.json"
    if digest(manifest) != expected["bundle_sha256"]:
        raise ValueError("Teaching bundle checksum differs")
    info = json.loads(manifest.read_bytes())
    if (data["schema"] != "kata-teaching-events-v1" or not data["annotator"].lower().startswith("qwen")
            or data["recording_manifest_sha256"] != expected["recording_manifest_sha256"]
            or any(ref[k] != info[k] for k in ("session","episode","origin_ns","fps","frames"))
            or any(ref[k] != expected[k] for k in ("session","episode","fps"))
            or ref["sha256"] != info["sha256"]["trajectory.npz"]):
        raise ValueError("Qwen events and teaching reference differ")
    return data


def check_sections(source):
    count = source["reference"]["frames"]
    actions = source["actions"]
    if count < 2 or [a["id"] for a in actions] != list(range(1, len(actions)+1)):
        raise ValueError("Invalid teaching event IDs or frame count")
    for action in actions:
        span = action["reference"]
        if not 0 <= span["start_frame"] <= action["event_frame"] < span["stop_frame"] <= count:
            raise ValueError("Event lies outside its teaching interval")
    cursor = 0
    for section in source["reference_sections"]:
        start, stop = section["start_frame"], section["stop_frame"]
        if type(start) != int or type(stop) != int or start != cursor or not start < stop <= count:
            raise ValueError("Teaching sections have a gap or overlap")
        owners = [a["id"] for a in actions if start < a["reference"]["stop_frame"]
                  and a["reference"]["start_frame"] < stop]
        if (owners != section["action_ids"] or any(not (a["reference"]["start_frame"] <= start
                and stop <= a["reference"]["stop_frame"]) for a in actions if a["id"] in owners)):
            raise ValueError("Teaching section owners differ from the observed actions")
        cursor = stop
    if cursor != count:
        raise ValueError("Incomplete teaching sections")


def teaching_choices(source, profile, skills, bundle="/sadocomplete"):
    check_sections(source)
    windows = grasp_windows(profile, bundle)
    choices = {}
    for action in source["actions"]:
        span = action["reference"]
        if not profile.get("measured_grasps_sha256") and recorded_section(profile, span["start_frame"], span["stop_frame"]):
            choices[action["id"]] = None
            continue
        choice = refinement(action, skills, windows)
        if choice:
            target = skills[choice["skill"]]["teaching_refinement"]["grasp_window"]
            window = windows[target]
            if "measured_reference" in window:
                choice["measured_grasp"] = target
                if "closure_position_tolerance_m" in window:
                    choice["closure_position_tolerance_m"] = window["closure_position_tolerance_m"]
            if window.get("live_checkpoint", {}).get("bowl_position_source") == "fixed_depth":
                choice["observe_bowl"] = dict(target=target, frame=window["approach_frame"])
            if window.get("live_checkpoint", {}).get("retarget_approach"):
                key = "observe_kettle" if target == "kettle" else "observe_utensil"
                choice[key] = dict(target=target, frame=window["approach_frame"])
        choices[action["id"]] = choice
    return choices


def task_name(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 120:
        raise ValueError("Missing or invalid task name in Qwen response")
    return value.strip()


# Keep the apparatus vocabulary stable in the operator's current and next tasks.
OBJECT_NAMES = {"bowl":"茶碗", "kettle":"やかん", "cloth":"茶巾", "whisk":"茶筅",
                "caddy":"棗", "waste_bowl":"建水", "other":"道具", "unknown":"対象物"}
TOOL_TARGETS = {"bowl":"bowl", "kettle":"kettle", "cloth":"chakin", "whisk":"chasen",
                "caddy":"caddy", "waste_bowl":"kensui"}


def initial_tool_args(actions):
    targets = {}
    occupied = False
    kensui_purpose = None
    for action in actions:
        for ident in (action["object"], action["destination"]):
            if ident not in TOOL_TARGETS or ident in targets:
                continue
            if ident == "whisk" and action["object"] == "whisk" and action["action"] == "place":
                # A selection starting at placement already has the whisk in the right hand.
                continue
            target = TOOL_TARGETS[ident]
            if ident == "bowl":
                right = action["object"] == "bowl" and action["hand"] == "right"
                target = "right-cup" if right else "left-cup"
                occupied = action["object"] == "whisk" and action["destination"] == "bowl"
            if ident == "waste_bowl":
                kensui_purpose = "pour" if action["destination"] == ident else "grasp"
            targets[ident] = target
    args = dict(targets=list(targets.values()), allow_bowl_contents=occupied)
    if kensui_purpose:
        args["kensui_purpose"] = kensui_purpose
    return args


LOCATIONS = {**OBJECT_NAMES, "center_table":"机の中央", "rear_center_table":"机の奥中央",
             "previous_spot":"元の位置", "left_table":"机の左側", "rear_left_stand":"左奥の台座",
             "rear_left_table":"机の左奥", "front_left_table":"机の左手前"}


def teaching_name(observed, model_name):
    kind = observed["action"]
    who = {"right":"右手","left":"左手"}[observed["hand"]]
    obj = OBJECT_NAMES.get(observed["object"])
    where = LOCATIONS.get(observed["destination"])
    if obj is None:
        return model_name
    if kind == "grasp":
        return f"{who}で{obj}を掴む"
    if kind == "place":
        if observed["destination"] in {"unknown",None}:
            return f"{who}で{obj}を置く（置き先不明）"
        return f"{who}で{obj}を{where}に置く" if where else model_name
    if kind == "discard" and where:
        return f"{who}で{obj}の水を{where}に捨てる"
    if kind == "pour" and where:
        return f"{who}で{obj}から{where}へ水を注ぐ所作"
    return model_name


def selectable_dp3(task):
    if not task.get("selectable_dp3"):
        return {}
    return {rule["action_id"]: key for key, rule in task.items() if key.endswith("_dp3") and isinstance(rule, dict)}


def selectable_approaches(task):
    """Map selectable policies that refine an IK approach inside reference-ik."""
    return {**selectable_dp3(task), **{rule["action_id"]: key for key, rule in task.items()
                                      if key.endswith("_vs12") and isinstance(rule, dict)}}


def configured_teaching(task, source, choices, skills):
    rows, ik_grasps = [], {}
    overrides = task["action_refinement_modes"]
    approaches = selectable_approaches(task)
    for observed in source["actions"]:
        action_id = observed["id"]
        choice = choices[action_id]
        mode = overrides.get(str(action_id), task["refinement_mode"])
        skill = choice["skill"] if choice else None
        if skill and (mode == "ik" or action_id in approaches):
            ik_grasps[action_id] = skills[skill]["teaching_refinement"]["grasp_window"]
            skill = None
        elif mode == "replay":
            skill = None
        rows.append(dict(id=action_id, name=f"所作 {action_id}", refinement_skill=skill))
    return dict(actions=rows), ik_grasps


def teaching_plan(task, source, choices, decision, ik_grasps=None):
    rows = decision["actions"]
    if (not isinstance(rows,list) or any(type(r.get("id")) != int for r in rows)
            or [r["id"] for r in rows] != [a["id"] for a in source["actions"]]):
        raise ValueError("Qwen omitted, repeated or reordered a teaching event")
    actions, windows = [], []
    bowl_observations = {}
    object_observations = {}
    ik_sections = {}
    replay_args = {}
    ik_grasps = ik_grasps or {}
    for observed, row in zip(source["actions"], rows):
        action_id = observed["id"]
        entry = choices[action_id]
        skill = row["refinement_skill"]
        mode = task.get("action_refinement_modes", {}).get(str(action_id), task.get("refinement_mode"))
        if entry and mode == "replay" and "closure_position_tolerance_m" not in entry:
            replay_args[action_id] = {"reference_only": True}
            if task.get("observe_tools_at_start"):
                target = initial_tool_args([observed])["targets"][0]
                replay_args[action_id]["measured_grasp"] = target
        elif entry and "measured_grasp" in entry:
            replay_args[action_id] = {"measured_grasp": entry["measured_grasp"]}
        if action_id in ik_grasps:
            if entry is None or skill is not None:
                raise ValueError(f"Incompatible IK grasp at event {action_id}")
            ik_sections[observed["reference"]["start_frame"]] = (action_id, ik_grasps[action_id], entry["rejoin_frame"])
        for key, targets in (("observe_kettle", ("kettle",)), ("observe_utensil", ("chakin","chasen"))):
            if entry and key in entry and (mode != "replay" or entry.get("measured_grasp") == "kettle"):
                shot = entry[key]
                if shot["target"] not in targets or shot["frame"] != observed["reference"]["start_frame"]:
                    raise ValueError("Object localization must start its own taught approach")
                object_observations[shot["frame"]] = (key, shot["target"])
        if skill is not None:
            if entry is None or skill != entry["skill"]:
                raise ValueError(f"Incompatible grasp refinement at event {observed['id']}")
            windows.append((entry["entry_frame"], entry["rejoin_frame"], skill, observed["id"]))
            if "observe_bowl" in entry:
                shot = entry["observe_bowl"]
                if not observed["reference"]["start_frame"] <= shot["frame"] < entry["entry_frame"]:
                    raise ValueError("Bowl observation must precede the selected grasp within its approach")
                bowl_observations[shot["frame"]] = shot["target"]
        actions.append(dict(id=observed["id"], name=teaching_name(observed, task_name(row["name"])),
                            **{k:observed[k] for k in ("hand","action","object","destination","confidence",
                                                       "event_frame","reference")},
                            refinement=entry if skill else None))
    windows.sort()
    if any(first[1] > second[0] for first,second in pairwise(windows)):
        raise ValueError("Selected DP windows overlap")
    if any(a <= frame < b for frame in (*bowl_observations, *object_observations) for a,b,_,_ in windows):
        raise ValueError("Object observation falls inside a DP window")
    last = source["reference"]["frames"]-1
    sections = source["reference_sections"]
    # Command segments share their handoff sample, including the final recorded sample.
    cuts = {0, last, *bowl_observations, *object_observations, *(s["start_frame"] for s in sections), *(t for a,b,_,_ in windows for t in (a,b))}
    points = sorted(c for c in cuts if c <= last and not any(a < c < b for a,b,_,_ in windows))
    profile = task["profile"]

    def step(skill, ids, **args):
        return dict(skill=skill, profile=profile, args=args, action_ids=ids)

    steps = [step("plan-taught-reference", []), step("reference-home-v1", [], phase="start")]
    if task.get("observe_tools_at_start"):
        steps.insert(0, step("observe-initial-tools", [], **initial_tool_args(actions)))
    for section in (() if task.get("observe_tools_at_start") else task.get("recorded_sections", ())):
        if rule := section.get("kensui_pour"):
            owners = [a["id"] for a in actions if a["action"] == "discard" and a["destination"] == "waste_bowl"
                      and (a["reference"]["start_frame"], a["reference"]["stop_frame"]) ==
                          (rule["first_frame"], rule["last_frame"])]
            if len(owners) != 1:
                raise ValueError("建水の開始時観測に対応する湯捨て区間を特定できません")
            steps.insert(0, step("observe-initial-kensui", [], for_action=owners[0]))
    for start, stop in pairwise(points):
        owners = sorted({i for s in sections if start < s["stop_frame"] and s["start_frame"] < stop
                         for i in s["action_ids"]})
        policy = next((w for w in windows if w[:2] == (start,stop)), None)
        if policy:
            if policy[3] not in owners:
                raise ValueError("DP window belongs to a different task")
            steps.append(step(policy[2], owners))
        else:
            args = dict(first_frame=start, last_frame=stop)
            for owner in owners:
                args.update(replay_args.get(owner, {}))
            if start in bowl_observations:
                args["observe_bowl"] = bowl_observations[start]
            if start in object_observations:
                key, target = object_observations[start]
                args[key] = target
            if start in ik_sections:
                action_id, target, contact = ik_sections.pop(start)
                if action_id not in owners or not start < contact < stop:
                    raise ValueError("IK grasp must include its approach and finger closure")
                args["ik_grasp"] = target
            steps.append(step("replay-taught-section", owners, **args))
    if ik_sections:
        raise ValueError("Missing taught IK grasp section")
    steps.append(step("reference-home-v1", [], phase="return"))
    return actions, steps


def recipe_plan(steps, decision):
    """Qwen groups a registered anchor recipe while retaining its measured handoffs."""
    result, actions = [], []
    previous = 0
    for i, row in enumerate(decision["actions"], 1):
        end = row["through_step"]
        if type(end) != int or not previous < end <= len(steps):
            raise ValueError("Invalid Qwen recipe boundary")
        actions.append(dict(id=i, name=task_name(row["name"]), first_step=previous+1, last_step=end))
        result.extend(dict(s, action_ids=[i]) for s in steps[previous:end])
        previous = end
    if previous != len(steps):
        raise ValueError("Qwen did not cover the registered recipe")
    return actions, result
