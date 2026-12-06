"""Measure finger opening, closing and palm tilt in a recorded demonstration."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

def filtered_flexion(angles):
    return [median(angles[i-1:i+2]) if 0 < i < len(angles)-1 else value
            for i,value in enumerate(angles)]


def finger_changes(times, angles):
    """Group flex/extend changes at 1 Hz. The minimum excursion includes shallow grasps."""
    smooth = filtered_flexion(angles)
    spans = []
    for i in range(1, len(smooth)):
        delta = smooth[i] - smooth[i-1]
        if abs(delta) < 2:
            continue
        direction = "flex" if delta > 0 else "extend"
        if spans and spans[-1][0] == direction and times[i-1] - times[spans[-1][2]] <= 2:
            spans[-1][2] = i
        else:
            spans.append([direction, i-1, i])
    return [dict(change=direction, from_s=times[a], to_s=times[b], from_deg=smooth[a], to_deg=smooth[b])
            for direction, a, b in spans if abs(smooth[b] - smooth[a]) >= 8]


def hold_windows(hints, end_s):
    """Group preparatory flexions with the next extension on the same hand."""
    windows = []
    for hand, changes in hints.items():
        if not changes:
            # Some demonstrations start and end holding a vessel without moving the fingers.
            windows.append(dict(hand=hand, flex=[], extend=None, window=[0,end_s]))
            continue
        pending = []
        previous_release = 0
        for change in changes:
            if change["change"] == "flex":
                pending.append(change)
                continue
            start = pending[0]["from_s"] if pending else previous_release
            windows.append(dict(hand=hand, flex=pending, extend=change,
                                window=[max(0, start-10), min(end_s, change["to_s"]+4)]))
            pending = []
            previous_release = change["to_s"]
        if pending:
            windows.append(dict(hand=hand, flex=pending, extend=None,
                                window=[max(0, pending[0]["from_s"]-10), end_s]))
    return sorted(windows, key=lambda x: (x["window"][0], x["hand"]))


def angle(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def tilt_changes(poses):
    """Find a vertical-direction excursion with a measured return within five seconds on each side."""
    peaks = []
    for i, (t, mid) in enumerate(poses):
        before = [(s, v) for s,v in poses[max(0,i-5):i] if t-s <= 5]
        after = [(s, v) for s,v in poses[i+1:i+6] if s-t <= 5]
        for start, initial in before:
            for end, final in after:
                swing = min(angle(initial, mid), angle(mid, final))
                residual = angle(initial, final)
                if swing >= 16 and residual < min(14, swing/2):
                    peaks.append((swing-residual/2, start, t, end, swing, residual))
    accepted = []
    for _, a, t, b, swing, residual in sorted(peaks, reverse=True):
        if all(a >= p["return_s"] or b <= p["start_s"] for p in accepted):
            accepted.append(dict(start_s=a, peak_s=t, return_s=b, swing_deg=round(swing,1),
                                 residual_deg=round(residual,1)))
    return sorted(accepted, key=lambda p:p["peak_s"])


def geometry(directory, palm_path=None):
    data = json.loads((directory/"observations.json").read_bytes())
    with (directory/"hand-motion.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    times = [float(r["t_s"]) for r in rows]
    if times != data["joint_s"] or any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError("Joint observation clock mismatch")
    poses = {}
    palm_path = palm_path or directory/"palm-up.csv"
    if palm_path.exists():
        with palm_path.open() as stream:
            orientations = list(csv.DictReader(stream))
        if [float(r["t_s"]) for r in orientations] != times:
            raise ValueError("Palm orientation clock mismatch")
        for hand in ("left","right"):
            vectors = []
            for row in orientations:
                v = [float(row[hand[0].upper()+"_up_"+axis]) for axis in "xyz"]
                length = math.hypot(*v)
                if not math.isfinite(length) or length < .99 or length > 1.01:
                    raise ValueError("Invalid palm up vector")
                vectors.append(tuple(x/length for x in v))
            poses[hand] = list(zip(times, vectors))
    hints = {}
    for hand in ("right","left"):
        values = [float(row[hand[0].upper()+"_fingers_deg"]) for row in rows]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Nonfinite finger flexion")
        changes = finger_changes(times, values)
        filtered = filtered_flexion(values)
        for i, c in enumerate(changes, 1):
            sign = 1 if c["change"] == "flex" else -1
            half = (c["from_deg"] + c["to_deg"])/2
            middle = next(t for t,v in zip(times,filtered)
                          if c["from_s"] <= t <= c["to_s"] and sign*(v-half) >= 0)
            c.update(id=f"{hand[0].upper()}{i}", event_s=middle)
        hints[hand] = changes
    holds = hold_windows(hints, data["end_s"])
    for idx, group in enumerate(holds,1):
        group["candidate"] = idx
        start = group["flex"][-1]["to_s"] if group["flex"] else group["window"][0]
        end = group["extend"]["from_s"] if group["extend"] else group["window"][1]
        candidates = [(t,v) for t,v in poses.get(group["hand"],[]) if start <= t <= end]
        group["tilt_candidates"] = tilt_changes(candidates)
    measurement = dict(fingers="mean absolute index/middle MP/PIP flexion in degrees", nominal_period_s=1,
                       median_samples=3, minimum_step_deg=2, minimum_excursion_deg=8,
                       event_s="first filtered sample crossing half of the observed angle excursion")
    return dict(schema="kata-hand-events-v1", measurement=measurement, source={k:data[k] for k in (
        "source","episode","origin_ns","recording_manifest_sha256")}, changes=hints, holds=holds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(geometry(args.evidence), ensure_ascii=False, indent=2)+"\n")
