"""Foxglove WebSocket services and read-only views of the executor's run artifacts."""
import json
import logging
from pathlib import Path
import signal
from threading import Event, Thread
import time

import foxglove
import numpy as np
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from .http_client import request_json
from .foxglove_observations import OperatorObservations
from .foxglove_clouds import OperatorClouds
from .foxglove_images import OperatorImages
from .foxglove_scene import RunView
from .foxglove_tools import OperatorTools

RUNS = Path("/runs")
API = "http://executor:8080/api/"
ACTIONS = {"inference/home":"home", "inference/start":"start", "inference/stop":"stop",
           "teaching/start":"teaching/start", "teaching/stop":"teaching/stop"}


def read(path):
    return json.loads(path.read_bytes())


def service(action, route):
    fields = ["run_id"] if route.endswith("stop") else ["task", "request_id"]
    def schema(name, props, required=()):
        doc = dict(type="object", properties=props, required=list(required))
        return foxglove.MessageSchema(encoding="json", schema=foxglove.Schema(
            name=name, encoding="jsonschema", data=json.dumps(doc).encode()))
    spec = foxglove.ServiceSchema(name="kata." + action.replace("/", "."),
        request=schema("kata." + action.replace("/", ".") + ".Request", {k:{"type":"string"} for k in fields}, fields),
        response=schema("kata.Receipt", {"ok":{"type":"boolean"},"run_id":{"type":"string"},"state":{"type":"string"}}))
    def handle(request):
        if request.encoding != "json" or len(request.payload) > 4096:
            raise ValueError("Invalid control request")
        data = json.loads(request.payload)
        result = request_json("POST", API + route, {k:data[k] for k in fields}, timeout=8)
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
    channels = {name:foxglove.Channel("/kata/operator/"+name, schema={
                    "title":"kata.Operator"+name.title(), "type":"object", "additionalProperties":True})
                for name in ("status","scene","skills","perception","cloud","objects")}
    server = foxglove.start_server(name="KATA", host="0.0.0.0", port=8765, capabilities=[foxglove.Capability.Services],
                                   supported_encodings=["json"], services=[service(k,v) for k,v in ACTIONS.items()],
                                   server_listener=images)
    camera_worker = Thread(target=images.run, args=(stop,), name="camera-images")
    camera_worker.start()
    last_error = None
    scene_error = None
    try:
        while not stop.is_set():
            tick = time.monotonic()
            try:
                status = request_json("GET", API+"status", timeout=2)
                teaching = request_json("GET", API+"teaching/status", timeout=2)
                run = status.pop("run")
                channels["status"].log(dict(**status, online=True, recording=teaching,
                                            run=dict({k:v for k,v in run.items() if k != "results"},
                                                     skill_name=view.labels.get(run.get("skill")))))
                try:
                    scene = view.update(run)
                    scene_error = None
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    # A missing or damaged visualization artifact must not disable the stop service.
                    scene = dict(run_id=run.get("run_id"), fault=str(exc))
                    if str(exc) != scene_error:
                        logging.exception("Run visualization")
                    scene_error = str(exc)
                images.update(status["mode"], run, view.reference_frame)
                channels["scene"].log(scene)
                calls = list(view.calls.values())
                if run["state"] in {"stopped", "interrupted", "error"}:
                    calls = [dict(c, state="interrupted") if c["state"] == "running" else c for c in calls]
                channels["skills"].log(dict(run_id=view.run_id, calls=calls))
                observations.poll(channels["perception"], run, status["mode"])
                clouds.poll(channels["cloud"], run, status["mode"], view.reference_frame, scene.get("table"))
                tools.poll(channels["objects"], run, status["mode"], scene, observations.packet)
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
