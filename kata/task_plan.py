"""Turn Qwen's task decisions into registered skill calls on the original teaching clock."""
from itertools import pairwise
import json

from .grasp_geometry import grasp_windows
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
    return {a["id"]: refinement(a, skills, windows) for a in source["actions"]}


def task_name(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 120:
        raise ValueError("Missing or invalid task name in Qwen response")
    return value.strip()


# Keep the apparatus vocabulary stable in the operator's current and next tasks.
OBJECT_NAMES = {"bowl":"茶碗", "kettle":"やかん", "cloth":"茶巾", "whisk":"茶筅",
                "caddy":"棗", "waste_bowl":"建水", "other":"道具", "unknown":"対象物"}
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


def teaching_plan(task, source, choices, decision):
    rows = decision["actions"]
    if (not isinstance(rows,list) or any(type(r.get("id")) != int for r in rows)
            or [r["id"] for r in rows] != [a["id"] for a in source["actions"]]):
        raise ValueError("Qwen omitted, repeated or reordered a teaching event")
    actions, windows = [], []
    for observed, row in zip(source["actions"], rows):
        entry = choices[observed["id"]]
        skill = row["refinement_skill"]
        if skill is not None:
            if entry is None or skill != entry["skill"]:
                raise ValueError(f"Incompatible grasp refinement at event {observed['id']}")
            windows.append((entry["entry_frame"], entry["rejoin_frame"], skill, observed["id"]))
        actions.append(dict(id=observed["id"], name=teaching_name(observed, task_name(row["name"])),
                            **{k:observed[k] for k in ("hand","action","object","destination","confidence",
                                                       "event_frame","reference")},
                            refinement=entry if skill else None))
    windows.sort()
    if any(first[1] > second[0] for first,second in pairwise(windows)):
        raise ValueError("Selected DP windows overlap")
    last = source["reference"]["frames"]-1
    sections = source["reference_sections"]
    # Command segments share their handoff sample, including the final recorded sample.
    cuts = {0, last, *(s["start_frame"] for s in sections), *(t for a,b,_,_ in windows for t in (a,b))}
    points = sorted(c for c in cuts if c <= last and not any(a < c < b for a,b,_,_ in windows))
    profile = task["profile"]

    def step(skill, ids, **args):
        return dict(skill=skill, profile=profile, args=args, action_ids=ids)

    steps = [step("plan-taught-reference", []), step("reference-home-v1", [], phase="start")]
    for start, stop in pairwise(points):
        owners = sorted({i for s in sections if start < s["stop_frame"] and s["start_frame"] < stop
                         for i in s["action_ids"]})
        policy = next((w for w in windows if w[:2] == (start,stop)), None)
        if policy:
            if policy[3] not in owners:
                raise ValueError("DP window belongs to a different task")
            steps.append(step(policy[2], owners))
        else:
            steps.append(step("replay-taught-section", owners, first_frame=start, last_frame=stop))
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
