"""Foxglove WebSocket services and read-only views of the executor's run artifacts."""
import json
import logging
from pathlib import Path
import signal
from threading import Event, Thread
import time

import foxglove
from foxglove.channels import LogChannel
from foxglove.messages import Log, LogLevel, Timestamp
import numpy as np
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from .teaching_telemetry import RecordedChannel, NAMES
from .http_client import request_json
from .foxglove_observations import OperatorObservations
from .foxglove_clouds import OperatorClouds
from .foxglove_images import OperatorImages
from .foxglove_scene import RunView
from .foxglove_tools import OperatorTools

RUNS = Path("/runs")
API = "http://executor:8080/api/"
ACTIONS = {"inference/auto-recovery":"auto-recovery", "inference/home":"home", "inference/start":"start", "inference/stop":"stop",
           "inference/home-selected":"home-selected", "inference/start-selected":"start-selected",
           "inference/recover":"recover", "inference/diagnose":"diagnose",
           "teaching/start":"teaching/start", "teaching/stop":"teaching/stop"}


def read(path):
    return json.loads(path.read_bytes())


def service(action, route):
    fields = ["run_id"] if route.endswith("stop") or route == "diagnose" else ["task", "request_id"]
    if route == "recover":
        fields = ["run_id","option_id","request_id"]
    props = {k:{"type":"string"} for k in fields}
    if route == "auto-recovery":
        fields = ["enabled"]
        props = {"enabled":{"type":"boolean"}}
    if route in {"start", "home", "start-selected", "home-selected"}:
        props["action_ids"] = {"type":"array", "items":{"type":"integer"}, "minItems":1, "uniqueItems":True}
    if route in {"start", "start-selected"}:
        mode = {"type": "string", "enum": ["replay", "ai", "ik"]}
        props["refinement_mode"] = mode
        props["action_refinement_modes"] = {"type": "object", "additionalProperties": mode}
    if route.endswith("-selected"):
        fields.append("action_ids")
    def schema(name, props, required=()):
        doc = dict(type="object", properties=props, required=list(required))
        return foxglove.MessageSchema(encoding="json", schema=foxglove.Schema(
            name=name, encoding="jsonschema", data=json.dumps(doc).encode()))
    spec = foxglove.ServiceSchema(name="kata." + action.replace("/", "."),
        request=schema("kata." + action.replace("/", ".") + ".Request", props, fields),
        response=schema("kata.Receipt", {"ok":{"type":"boolean"},"run_id":{"type":"string"},"state":{"type":"string"}}))
    def handle(request):
        if request.encoding != "json" or len(request.payload) > 4096:
            raise ValueError("Invalid control request")
        data = json.loads(request.payload)
        result = request_json("POST", API + route, {k:data[k] for k in props if k in data}, timeout=8)
        return json.dumps(dict(ok=True,run_id=result["run_id"], state=result["state"])).encode()
    return foxglove.Service("/kata/"+action, schema=spec, handler=handle)


def main():
    ready = Path("/tmp/operator-ready")
    ready.unlink(missing_ok=True)
    stop = Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    skills = read(Path("/kata/library/skills.json"))
    view = RunView(read(Path("/reference/reference.json")), TablePinocchioIK(np.eye(4)), skills)
    tools = OperatorTools(view.ref, view.solver)
    observations = OperatorObservations(RUNS, Path("/reference/operator-scenes"))
    clouds = OperatorClouds(read(Path("/reference/d435_mount.json")), view.ref["ee_frame"])
    cameras = read(Path("/kata/library/profiles/sadocupyakan-v2.json"))["cameras"]
    images = OperatorImages(cameras, Path("/reference/operator-scenes"))
    channels = {name:RecordedChannel(name, foxglove.Channel("/kata/operator/"+name, schema={
                    "title":"kata.Operator"+name.title(), "type":"object", "additionalProperties":True}))
                for name in NAMES}
    recognition = LogChannel("/kata/operator/kensui_recognition")
    tools_recognition = LogChannel("/kata/operator/tool_recognition")
    recognition_run, last_recognition_ns = None, 0
    server = foxglove.start_server(name="KATA", host="0.0.0.0", port=8765, capabilities=[foxglove.Capability.Services],
                                   supported_encodings=["json"], services=[service(k,v) for k,v in ACTIONS.items()],
                                   server_listener=images)
    camera_worker = Thread(target=images.run, args=(stop,), name="camera-images")
    camera_worker.start()
    last_error = None
    scene_error = None
    power = None
    power_poll_at = power_alert_at = 0.
    power_alert = "robot-power"
    try:
        while not stop.is_set():
            tick = time.monotonic()
            try:
                status = request_json("GET", API+"status", timeout=2)
                teaching = request_json("GET", API+"teaching/status", timeout=2)
                if status["mode"] == "live":
                    if tick >= power_poll_at:
                        power_poll_at = tick + 1
                        try:
                            voltage = request_json("GET", "http://robot-power:8080/status", timeout=.25)
                        except (RuntimeError, ValueError):
                            voltage = dict(state="unavailable", message="実機の電圧監視サービスと通信できません")
                        previous_power_state = (power or {}).get("state")
                        if voltage["state"] == "ok":
                            if previous_power_state not in (None, "ok"):
                                server.remove_status([power_alert])
                        elif voltage["state"] != previous_power_state or tick >= power_alert_at:
                            # The SDK broadcasts only to current clients. Refresh this status ID for new connections.
                            level = foxglove.StatusLevel.Error if voltage["state"] == "fault" else foxglove.StatusLevel.Warning
                            server.publish_status(voltage["message"], level, id=power_alert)
                            power_alert_at = tick + 5
                        power = voltage
                    status["power"] = power
                elif power is not None:
                    server.remove_status([power_alert])
                    power = None
                run = status.pop("run")
                if recognition_run != run.get("run_id"):
                    recognition_run, last_recognition_ns = run.get("run_id"), 0
                events = status.get("recognition_log", ())
                for row in events:
                    if row["time_ns"] <= last_recognition_ns:
                        continue
                    sec, nsec = divmod(row["time_ns"], 10**9)
                    if row["event"] in {"unavailable", "observation_error"}:
                        level = LogLevel.Error
                    elif row["event"] in {"miss", "qwen_started", "qwen_no_region", "qwen_miss", "initial_fallback"}:
                        level = LogLevel.Warning
                    else:
                        level = LogLevel.Info
                    entry = Log(timestamp=Timestamp(sec=sec, nsec=nsec), level=level,
                                name="D435・道具認識", message=row["message"])
                    tools_recognition.log(entry)
                    if row.get("target", "kensui") == "kensui":
                        recognition.log(entry)
                    last_recognition_ns = row["time_ns"]
                # Older operator panels use this hint to show a banner above the controls.
                status.pop("qwen_recognition", None)
                channels["status"].log(dict(**status, online=True, recording=teaching,
                                            run=dict({k:v for k,v in run.items() if k != "results"},
                                                     skill_name=view.labels.get(run.get("skill")))))
                try:
                    scene = view.update(run, recognition_log=events)
                    scene_error = None
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    # A missing or damaged visualization artifact must not disable the stop service.
                    scene = dict(run_id=run.get("run_id"), fault=str(exc))
                    if str(exc) != scene_error:
                        logging.exception("Run visualization")
                    scene_error = str(exc)
                recording_run = dict(run, task=run.get("recording_task", run.get("task")))
                images.update(status["mode"], recording_run, view.reference_frame)
                channels["scene"].log(scene)
                channels["skills"].log(dict(run_id=view.run_id, calls=view.skill_calls(run, recognition_log=events)))
                observations.poll(channels["perception"], recording_run, status["mode"])
                clouds.poll(channels["cloud"], recording_run, status["mode"], view.reference_frame, scene.get("table"))
                tools.poll(channels["objects"], recording_run, status["mode"], scene, observations.packet,
                           grasp_shots=view.grasp_shots)
                ready.touch()
                last_error = None
            except Exception as exc:
                channels["status"].log(dict(online=False,message=str(exc)))
                if str(exc) != last_error:
                    logging.exception("Operator telemetry")
                    last_error = str(exc)
            stop.wait(max(0., tick + .1 - time.monotonic()))
    finally:
        stop.set()
        camera_worker.join()
        server.stop()
        ready.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
