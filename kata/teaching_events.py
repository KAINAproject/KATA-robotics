"""Index observed events against a pinned joint trajectory, without invoking the executor."""
import argparse
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
from itertools import groupby, pairwise
import json
import math
from pathlib import Path

from .hand_events import geometry


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def frame(sec, fps):
    return int((Decimal(str(sec))*fps).to_integral_value(rounding=ROUND_CEILING))


def apply_geometry(rows, observed):
    """Use a model's object label on a measured flex/extend. Preserve its original visual landmark."""
    changes = {c["id"]:(side,c) for side,cs in observed["changes"].items() for c in cs}
    holds = {g["candidate"]:g for g in observed["holds"]}
    indexed, unmatched, used = [], [], set()
    for row in rows:
        kind, side = row["action"], row["hand"]
        explicit = row.get("finger_event_id")
        event = row["event_s"]
        group = holds.get(row.get("candidate"))
        if group and group["hand"] != side:
            raise ValueError("Hand differs from grip candidate")
        if kind in {"pour","discard"} and group:
            peaks = [p for p in group["tilt_candidates"] if p["start_s"]-2 <= event <= p["return_s"]+2]
            if peaks:
                tilt = min(peaks, key=lambda p:abs(p["peak_s"]-event))
                row = dict(row, visual_event_s=event, visual_window_s=[row["start_s"],row["end_s"]],
                           geometry_tilt=tilt, event_s=tilt["peak_s"],
                           start_s=min(row["start_s"], tilt["start_s"]), end_s=max(row["end_s"],tilt["return_s"]))
        if kind not in {"grasp","place"} and not explicit:
            indexed.append(row)
            continue
        direction = {"grasp":"flex", "place":"extend"}.get(kind)
        if explicit:
            who, cue = changes[explicit]
            if side != who or (direction and cue["change"] != direction):
                raise ValueError("Finger event belongs to a different hand or direction")
            if group and cue not in [*group["flex"], group["extend"]]:
                raise ValueError("Finger event belongs to a different grip candidate")
        else:
            candidates = observed["changes"][side]
            if group:
                candidates = group["flex"] if direction == "flex" else ([group["extend"]] if group["extend"] else [])
            matches = [c for c in candidates if c["change"] == direction and c["id"] not in used]
            # The visual landmark can fall between adjacent 2 s camera samples.
            matches = [c for c in matches if c["from_s"]-2 <= event <= c["to_s"]+2]
            if not matches:
                unmatched.append(row)
                continue
            cue = min(matches, key=lambda c:abs(c["event_s"]-event))
        if cue["id"] in used:
            unmatched.append(row)
            continue
        used.add(cue["id"])
        indexed.append(dict(row, visual_event_s=event, visual_window_s=[row["start_s"],row["end_s"]],
                            event_s=cue["event_s"], start_s=min(row["start_s"],cue["from_s"]),
                            end_s=max(row["end_s"],cue["to_s"]), finger_event_id=cue["id"],
                            finger_change_s=[cue["from_s"],cue["to_s"]]))
    return indexed, unmatched, [c for _,c in changes.values() if c["id"] not in used]


def reviewed_liquids(rows, report):
    # A closer view only revises the matching tilt of the same hand in the same hold.
    replaced = []
    for review in report["tilt_reviews"]:
        tilt = review["tilt"]
        keep = []
        for row in rows:
            if (row["action"] in {"pour","discard"} and row.get("candidate") == review["candidate"]
                    and tilt["start_s"]-2 <= row["event_s"] <= tilt["return_s"]+2):
                replaced.append(row)
            else:
                keep.append(row)
        rows = keep
    return rows + report["actions"], replaced


def event_ranges(rows, fps, count):
    """Keep observation times and derive nonduplicated same-hand reference cuts around their landmarks."""
    events, cues = [], []
    duration = (count-1)/fps
    for row in rows:
        start, event, end = (row[k] for k in ("start_s", "event_s", "end_s"))
        if (not all(type(t) in (int, float) and math.isfinite(t) for t in (start,event,end))
                or not 0 <= start <= event <= end <= duration or start >= end):
            raise ValueError(f"Invalid event times: {(start,event,end)}")
        if row["hand"] not in {"left","right"} or row["confidence"] not in {"high","medium","low"}:
            raise ValueError("Invalid hand or confidence")
        kind = row["action"]
        if not row.get("object") or kind not in {"grasp","place","pour","discard","other"}:
            raise ValueError("Missing object or unknown action")
        if kind == "other":
            cues.append(row)
            continue
        if kind in {"place","pour","discard"} and not row.get("destination"):
            raise ValueError("Place and liquid events require a destination or 'unknown'")
        event_frame = frame(event, fps)
        stop = count if end == duration else max(frame(end, fps), event_frame+1)
        events.append(dict(row, event_frame=event_frame,
                           reference={"start_frame":frame(start, fps), "stop_frame":stop}))
    events.sort(key=lambda a:a["event_s"])
    previous = {}
    for index, action in enumerate(events, 1):
        action["id"] = index
        ref = action["reference"]
        prior = previous.get(action["hand"])
        if (prior and ref["start_frame"] < prior["reference"]["stop_frame"]
                and prior["event_frame"] < action["event_frame"]):
            # Distinct contact or tilt landmarks in overlapping observation windows.
            cut = min(prior["reference"]["stop_frame"], action["event_frame"])
            prior["reference"]["stop_frame"] = cut
            ref["start_frame"] = cut
        previous[action["hand"]] = action
    # Carry an otherwise unassigned lead-in into the upcoming task. Both arms still use
    # the original joint commands; genuinely simultaneous events can share frames.
    frontier = 0
    ordered = sorted(events, key=lambda a:a["reference"]["start_frame"])
    for start, items in groupby(ordered, key=lambda a:a["reference"]["start_frame"]):
        group = list(items)
        for item in group:
            item["reference"]["start_frame"] = min(start, frontier)
        frontier = max(frontier, *(a["reference"]["stop_frame"] for a in group))
    return events, cues


def refinement(event, catalog, windows):
    if event["action"] != "grasp" or event["confidence"] == "low":
        return None
    for skill, spec in catalog.items():
        match = spec.get("teaching_refinement")
        if not match or (match["hand"],match["object"]) != (event["hand"],event["object"]):
            continue
        window = windows.get(match["grasp_window"])
        if window and window["side"] == event["hand"]:
            entry, rejoin = window["start_frame"], window["end_frame"]
            if event["reference"]["start_frame"] <= entry < rejoin <= event["event_frame"]:
                return dict(skill=skill, phase="approach_before_closure",
                            entry_frame=entry, rejoin_frame=rejoin)
    return None


def compile_events(annotation, info, skills, profile=None, bundle="/sadocomplete"):
    from .grasp_geometry import grasp_windows
    fps, count = info["fps"], info["frames"]
    events, cues = event_ranges(annotation["actions"], fps, count)
    windows = grasp_windows(profile, bundle) if profile else {}
    for event in events:
        event["terminal_refinement"] = refinement(event, skills, windows)
    cuts = sorted({0, count, *(f for a in events for f in a["reference"].values())})
    sections = []
    for start, stop in pairwise(cuts):
        owners = [a["id"] for a in events if a["reference"]["start_frame"] <= start < a["reference"]["stop_frame"]]
        sections.append(dict(start_frame=start, stop_frame=stop, action_ids=owners))
    return dict(schema="kata-teaching-events-v1", reference=dict(session=info["session"], episode=info["episode"],
                origin_ns=info["origin_ns"], fps=fps, frames=count, asset="trajectory.npz",
                sha256=info["sha256"]["trajectory.npz"], frame_range="[start_frame, stop_frame)"),
                actions=events, other_events=cues, reference_sections=sections)


def index(args):
    def read(path):
        return json.loads(path.read_bytes())
    manifest = args.bundle/"manifest.json"
    info = read(manifest)
    obs = read(args.evidence/"observations.json")
    identity = (info["session"], info["episode"], info["origin_ns"], (info["frames"]-1)/info["fps"])
    if identity != (obs["source"], obs["episode"], obs["origin_ns"], obs["end_s"]):
        raise ValueError("Observation and reference clocks differ")
    if set(info["parts"]) != set(obs["mcap_sha256"].values()):
        raise ValueError("Observation and reference MCAPs differ")
    if digest(args.bundle/"trajectory.npz") != info["sha256"]["trajectory.npz"]:
        raise ValueError("Reference trajectory checksum differs")
    profile = None
    if args.profile:
        profile = read(args.library/"profiles"/(args.profile+".json"))
        ref = profile["reference"]
        if (ref["bundle_sha256"] != digest(manifest)
                or ref["recording_manifest_sha256"] != obs["recording_manifest_sha256"]):
            raise ValueError("Refinement profile belongs to a different teaching")
    annotation = read(args.annotation)
    provenance = annotation.get("source", {})
    expected = {k:obs[k] for k in ("source","episode","origin_ns","recording_manifest_sha256")}
    if provenance and provenance != expected:
        raise ValueError("Annotation belongs to a different teaching")
    observed = geometry(args.evidence)
    rows = annotation["actions"]
    replaced = []
    if args.tilt_review:
        review = read(args.tilt_review)
        if review["source"] != expected:
            raise ValueError("Tilt review belongs to a different teaching")
        rows, replaced = reviewed_liquids(rows, review)
    rows, unmatched, unassigned = apply_geometry(rows, observed)
    result = compile_events({"actions": rows}, info, read(args.library/"skills.json"), profile, args.bundle)
    result.update(unmatched_visual_events=unmatched, unassigned_finger_changes=unassigned,
                  tilt_review_sha256=digest(args.tilt_review) if args.tilt_review else None,
                  superseded_liquid_annotations=replaced)
    result.update(annotator=args.author, annotation_sha256=digest(args.annotation),
                  recording_manifest_sha256=obs["recording_manifest_sha256"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = args.out.with_suffix(".tmp")
    output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    output.replace(args.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("annotation", type=Path)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("bundle", type=Path, help="directory containing manifest.json and trajectory.npz")
    cli.add_argument("out", type=Path)
    cli.add_argument("--author", required=True)
    cli.add_argument("--library", type=Path, default=Path(__file__).resolve().parents[1]/"library")
    cli.add_argument("--tilt-review", type=Path, help="optional close-up reviews of geometric tilt candidates")
    cli.add_argument("--profile", help="optional installed grasp skills tied to this exact reference")
    index(cli.parse_args())
