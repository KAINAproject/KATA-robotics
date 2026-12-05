"""Foxglove WebSocket services and read-only views of the executor's run artifacts."""
from collections import deque
import json
import logging
from pathlib import Path
import signal
from threading import Event
import time
from uuid import UUID

import foxglove
import numpy as np
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from .http_client import request_json
from .foxglove_observations import OperatorObservations

RUNS = Path("/runs")
API = "http://executor:8080/api/"
ACTIONS = {"inference/home":"home", "inference/start":"start", "inference/stop":"stop",
           "teaching/start":"teaching/start", "teaching/stop":"teaching/stop"}


def read(path):
    return json.loads(path.read_bytes())


class Tail:
    """Leave partial lines at the cursor until the journal writer finishes them."""
    def __init__(self, path):
        self.path = path
        self.offset = 0

    def rows(self):
        if not self.path.is_file():
            return
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                yield json.loads(line)


class RunView:
    def __init__(self, reference, solver, labels):
        self.ref, self.solver, self.labels = reference, solver, labels
        self.reset(None)

    def reset(self, run_id):
        self.run_id = run_id
        self.directory = RUNS / str(UUID(run_id)) if run_id else None
        self.motion = Tail(self.directory / "robot-io.jsonl") if run_id else None
        self.events = Tail(self.directory / "skill-calls.jsonl") if run_id else None
        self.calls = {}
        self.trail = deque(maxlen=1000)
        self.plan = []
        self.plan_step = None
        self.last_point = 0
        self.latest = None
        self.target = []
        self.first_call = None

    def update(self, run):
        if run.get("run_id") != self.run_id:
            self.reset(run.get("run_id"))
        table, origin = self.ref["anchors"]["table"], "reference"
        for item in run.get("results", []):
            outputs = item.get("outputs", {})
            for key in ("initial","verified","handover"):
                if key in outputs and "anchors" in outputs[key]:
                    table, origin = outputs[key]["anchors"]["table"], key
            step = outputs.get("plan")
            if isinstance(step, int) and step != self.plan_step:
                path = self.directory / f"step-{step}" / "plan" / "trajectory.npz"
                if path.is_file():
                    with np.load(path, allow_pickle=False) as plan:
                        self.plan = np.round(plan["ee_root_poses"][::4, :, :3, 3], 5).tolist()
                    self.plan_step = step
        if self.motion:
            for row in self.motion.rows():
                self.latest = row
                ns = int(row["monotonic_ns"])
                if ns - self.last_point >= 95_000_000:
                    self.trail.append(self.ee(row["command"]))
                    self.last_point = ns
        if self.events:
            for event in self.events.rows():
                ident, ns = event["id"], event["monotonic_ns"]
                if self.first_call is None:
                    self.first_call = ns
                if event["event"] == "call":
                    self.calls[ident] = dict(id=ident, parent=event["parent"], step=event["step"],
                                             skill=event["skill"], name=self.labels.get(event["skill"],event["skill"]),
                                             module=event["service"], at=round((ns-self.first_call)*1e-9,3),
                                             state="running", outputs=[])
                elif ident in self.calls:
                    self.calls[ident].update(state=event["event"], outputs=event.get("outputs", []),
                                             error=(event.get("error") or {}).get("message"))
        latest = self.latest
        joints = latest["measured"] if latest else self.ref["commands_rad"][0]
        return dict(run_id=self.run_id, frame=self.ref["ee_frame"], measured=joints, table=table,
                    joint_source="feedback" if latest else "reference", table_source=origin,
                    targets=self.ee(latest["command"]) if latest else [], trail=list(self.trail), plan=self.plan)

    def ee(self, q):
        return self.solver.forward(np.asarray(q))[:, :3, 3].round(5).tolist()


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
    view = RunView(read(Path("/reference/reference.json")), TablePinocchioIK(np.eye(4)),
                   {k:v.get("name",k) for k,v in skills.items()})
    observations = OperatorObservations(RUNS, Path("/reference/operator-scenes"))
    channels = {name:foxglove.Channel("/kata/operator/"+name, schema={
                    "title":"kata.Operator"+name.title(), "type":"object", "additionalProperties":True})
                for name in ("status","scene","skills","perception")}
    server = foxglove.start_server(name="KATA", host="0.0.0.0", port=8765, capabilities=[foxglove.Capability.Services],
                                   supported_encodings=["json"], services=[service(k,v) for k,v in ACTIONS.items()])
    last_error = None
    scene_error = None
    try:
        while not stop.is_set():
            try:
                status = request_json("GET", API+"status", timeout=2)
                teaching = request_json("GET", API+"teaching/status", timeout=2)
                run = status.pop("run")
                channels["status"].log(dict(**status, online=True, recording=teaching,
                                            run={k:v for k,v in run.items() if k != "results"}))
                try:
                    channels["scene"].log(view.update(run))
                    scene_error = None
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    # A missing or damaged visualization artifact must not disable the stop service.
                    channels["scene"].log(dict(run_id=run.get("run_id"), fault=str(exc)))
                    if str(exc) != scene_error:
                        logging.exception("Run visualization")
                    scene_error = str(exc)
                calls = list(view.calls.values())
                if run["state"] in {"stopped", "interrupted", "error"}:
                    calls = [dict(c, state="interrupted") if c["state"] == "running" else c for c in calls]
                channels["skills"].log(dict(run_id=view.run_id, calls=calls))
                observations.poll(channels["perception"], run, status["mode"])
                ready.touch()
                last_error = None
            except Exception as exc:
                channels["status"].log(dict(online=False,message=str(exc)))
                if str(exc) != last_error:
                    logging.exception("Operator telemetry")
                    last_error = str(exc)
            stop.wait(.25)
    finally:
        server.stop()
        ready.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
