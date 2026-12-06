"""Time-indexed, measured D435 tool poses for the two teaching recordings."""
from bisect import bisect_left
import gzip
import json
from zipfile import ZipFile

import numpy as np

from .display_pose import DisplayToolPoses


def grasp_intervals(task, library, reference):
    if task == "sadocupyakan-v2":
        from policies.reference_replay.pick_place_phases import find_phases
        phases = find_phases(reference["commands_rad"], pick_start_frames=reference["pick_start_frames"])
        intervals = [("tea_bowl", side, next(p.peak for p in phases if p.side == side and p.stage == "pick"),
                 next(p.peak for p in phases if p.side == side and p.stage == "place")) for side in ("right", "left")]
        profile = json.loads((library / "profiles/sadocupyakan-v2.json").read_bytes())
        first, last = profile["planning"]["kettle_reference_frames"]
        fingers = np.asarray(reference["commands_rad"])[first:last+1, [28, 30, 32, 36]].mean(axis=1)
        change = fingers[4:] - fingers[:-4]
        closing = int(np.argmax(change))
        opening = closing + 1 + int(np.argmin(change[closing+1:]))
        intervals.append(("kettle", "left", first + closing + 2, first + opening + 2))
        return intervals
    if task != "sadocomplete":
        return []
    annotation = json.loads((library / "annotations/sadocomplete.qwen.json").read_bytes())
    names = {"bowl":"tea_bowl", "waste_bowl":"black_bowl", "kettle":"kettle", "cloth":"tea_cloth",
             "whisk":"tea_whisk", "caddy":"tea_caddy"}
    held, intervals = {}, []
    for event in annotation["actions"]:
        key = (names.get(event["object"]), event["hand"])
        if not key[0]:
            continue
        if event["action"] == "grasp":
            held[key] = event["event_frame"]
        elif event["action"] == "place" and key in held:
            intervals.append((*key, held.pop(key), event["event_frame"]))
    return intervals


def held_at(intervals, frame):
    return {ident:side for ident,side,start,end in intervals if start <= frame < end}


def tool_recording_metadata(index):
    """The optional JPEG index is independent of the RGB-D frames used for tool poses."""
    return {name: value for name, value in index.items() if name != "images"}


class RecordedTools:
    def __init__(self, task, directory, archive_dir, *, intervals=(), catalog=None):
        with gzip.open(directory / (task+".tracks.json.gz"), "rt") as f:
            data = json.load(f)
        with ZipFile(archive_dir / (task+".zip")) as z:
            recording = tool_recording_metadata(json.loads(z.read("index.json")))
        if tool_recording_metadata(data["recording"]) != recording or recording["task"] != task:
            raise ValueError("茶道具の位置記録と点群の教示が一致しません")
        self.origin = int(recording["origin_ns"])
        self.fps = recording["fps"]
        self.stamps = [int(row[0]) for row in data["samples"]]
        self.samples = data["samples"]
        self.hand_pose_source = data.get("hand_pose_source")
        self.intervals = intervals
        self.display = DisplayToolPoses(catalog or {})
        self.processed = 0

    def sample(self, frame):
        desired = self.origin + round(frame * 1e9 / self.fps)
        if not self.stamps:
            return None
        i = bisect_left(self.stamps, desired)
        nearest = min(range(max(0,i-1), min(len(self.stamps), i+1)), key=lambda j: abs(self.stamps[j]-desired))
        if abs(self.stamps[nearest]-desired) > 300_000_000:
            return None
        # Filter each capture once in recording order, also when the operator seeks.
        while self.processed <= nearest:
            stamp, raw = self.samples[self.processed]
            capture_frame = (int(stamp) - self.origin) * self.fps / 1e9
            holding = held_at(self.intervals, capture_frame)
            self.samples[self.processed] = stamp, self.display.update(raw, stamp, holding)
            self.processed += 1
        stamp, objects = self.samples[nearest]
        packet = dict(timestamp_ns=stamp, objects=objects)
        if self.hand_pose_source:
            packet["hand_pose_source"] = self.hand_pose_source
        return packet
