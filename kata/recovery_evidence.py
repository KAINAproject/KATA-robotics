"""Build the operator's diagnosis from a finished run on its original sensor clocks."""
import base64
from collections import deque
import json
import math
from pathlib import Path

from .motion_diagnosis import ARM, VERSION, arm_start, joint_evidence, options, interpret
from .modules import read, write
from .skill_trace import QwenTrace


def collect(directory, state):
    failure = int(state.get("failure_monotonic_ns", 0))
    rows = deque(maxlen=151)
    path = directory/"robot-io.jsonl"
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                stamp = int(r["monotonic_ns"])
                if failure and stamp > failure:
                    break
                if r["phase"] == "repeat":
                    continue
                rows.append(dict(time_s=stamp/1e9, feedback_s=int(r["measured_ns"])/1e9 if r.get("measured_ns") else None,
                                 phase=r["phase"], command=r["command"], measured=r["measured"]))
    step = directory / f"step-{state.get('step',0)}"
    captures = read(step/"motion-frames.json") if (step/"motion-frames.json").is_file() else []
    side = next((c["side"] for c in captures if c.get("grasp")), None)
    if side is None:
        text = state.get("skill","") + " " + (state.get("message") or "")
        side = next((s for s,words in (("right",("right","右手","chakin")),("left",("left","左手","kettle")))
                     if any(w in text for w in words)),None)
    if side is None:
        actions = " ".join(a.get("name","") for a in state.get("current_actions",[]))
        if ("左手" in actions) != ("右手" in actions):
            side = "左手" in actions and "left" or "right"
    feedback = []
    if state["mode"]=="live" and (directory/"motion-feedback.json").is_file():
        feedback=[(int(t)/1e9,q) for t,q in read(directory/"motion-feedback.json") if not failure or int(t)<=failure]
    photos, sync = [], []
    for n,c in enumerate(captures):
        if not (step/f"motion-{n}.jpg").is_file():
            continue
        stamp = int(c["stamp_ns"])
        sample = None
        if state["mode"] == "live" and rows:
            sample = min(rows,key=lambda r:abs(r["time_s"]-stamp/1e9))
            if abs(sample["time_s"]-stamp/1e9) > .05:
                sample = None
        arm = arm_start(c["side"]) if c["side"] != "front" else None
        def degrees(q):
            if q is None:
                return None
            values = list(q[:7])+list(q[19:26]) if arm is None else q[arm:arm+7]
            return [round(math.degrees(v),2) for v in values]
        measured = c.get("measured")
        feedback_offset_ms = None
        if measured is None and state["mode"]=="live":
            timed = feedback or [(r["feedback_s"],r["measured"]) for r in rows if r["feedback_s"] is not None]
            if timed:
                timestamp, angles = min(timed,key=lambda sample:abs(sample[0]-stamp/1e9))
                offset = (timestamp-stamp/1e9)*1000
                if abs(offset) <= 50:
                    measured = angles
                    feedback_offset_ms = round(offset,2)
        photos.append(base64.b64encode((step/f"motion-{n}.jpg").read_bytes()).decode())
        sync.append(dict(side=c["side"],stamp_ns=str(stamp), arm_joints=ARM if arm is not None else ["right."+n for n in ARM]+["left."+n for n in ARM],
                         timebase="recording" if state["mode"]=="recorded" else "robot_monotonic",
                         measured_deg=degrees(measured), feedback_offset_ms=feedback_offset_ms, command_deg=degrees(sample["command"] if sample else None),
                         journal_offset_ms=round(1000*(sample["time_s"]-stamp/1e9),2) if sample else None))
    timeline = list(rows)
    if timeline:
        origin = timeline[0]["time_s"]
        for r in timeline:
            r["time_s"] -= origin
    evidence = dict(mode=state["mode"], stop_reason=state.get("message"), error=state.get("error"),
                    skill=state.get("skill"), side=side, images=sync, command_phase=[r["phase"] for r in (timeline[:1]+timeline[-1:])],
                    joint_source="指令送信ログの実測" if state["mode"]=="live" else "録画ドライランの模擬I/O。画像と対になった実測は教示のセンサー時刻。",
                    joint_windows=[joint_evidence(timeline,side)] if timeline else [])
    if len(timeline)>1 and timeline[-1]["time_s"]-timeline[0]["time_s"]>.3:
        tail=[r for r in timeline if timeline[-1]["time_s"]-r["time_s"]<=.3]
        evidence["joint_windows"].append(joint_evidence(tail,side))
    if (directory/"motion-fault.json").is_file():
        fault = read(directory/"motion-fault.json")
        evidence["io_fault"] = dict(stamp_ns=fault["stamp_ns"], reason=fault["reason"],
           note="最後に実際に送信した指令と、エラー時に取得した実測。次の送信予定値は実行済み指令に含めない。")
        if fault.get("last_sent") is not None:
            evidence["io_fault"]["comparison"] = joint_evidence([dict(time_s=0,command=fault["last_sent"],
                                                            measured=fault["measured"])],side)
    convergence = step/"convergence.json"
    if convergence.is_file():
        check = read(convergence)
        evidence["last_grasp_check"] = {key:check[key] for key in ("reason","translation_m","distance_m","converged")
                                        if key in check}
        if (step/"request.json").is_file():
            profile = read(step/"request.json")["profile"]
            ik = read(directory/"profiles"/(profile+".json")).get("ik",{})
            evidence["last_grasp_check"]["ik_tolerances"] = {key:ik[key] for key in
                                ("position_tolerance_m","rotation_tolerance_rad") if key in ik}
    error = state.get("error") or {}
    message = (state.get("message") or "").lower()
    observed = any(p["side"] in (side,"front") and p["measured_deg"] is not None for p in sync)
    relevant = error.get("code") in {"target_not_detected","grasp_not_converged"} or any(
        s in message for s in ("tracking error","追従","収束","逆運動学","ik error"))
    latest = feedback[-1][1] if feedback else (rows[-1]["measured"] if rows else None)
    choices = options(side,latest) if relevant and observed else []
    return evidence, photos, choices


def diagnose(directory, *, parent=None):
    state = read(directory/"state.json")
    if state["state"] != "error":
        raise ValueError("エラーで終了した試行を選んでください")
    path = directory/"motion-diagnosis.json"
    if path.exists():
        saved = read(path)
        if saved.get("version") == VERSION and saved.get("state")=="ready":
            return saved
    evidence, images, choices = collect(directory,state)
    trace = QwenTrace(directory / "skill-calls.jsonl", state.get("step", 0), parent)
    result = interpret(evidence, images, choices, trace=trace)
    result.update(run_id=state["run_id"], side=evidence["side"])
    write(path,result)
    return result
