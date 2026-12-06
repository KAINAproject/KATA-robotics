"""Executor resolves skill names, owns motion sessions and passes results between services."""
import json
from math import degrees, dist, isfinite
from threading import Lock
from time import monotonic_ns
from uuid import uuid4

from .http_client import request_json
from .modules import SKILL_SERVICES, alive, error_detail, read, run_dir
from .skill_dialog import drive


class SkillDispatcher:
    def __init__(self, library):
        self.skills = read(library / "skills.json")
        self.sessions = {}
        self.lock = Lock()
        for name, skill in self.skills.items():
            for child in skill.get("uses", []):
                if self.skills[child].get("service") not in SKILL_SERVICES:
                    raise ValueError(f"Unknown dependency {child} in {name}")

    def __call__(self, skill, profile, mode, output, stop, progress):
        if stop.is_set():
            raise InterruptedError("停止しました")
        progress(skill.get("name", skill["id"]))
        job = dict(run_id=output.parent.name, step=int(output.name.split("-")[-1]),
                   profile=profile.stem, mode=mode, args=skill["args"], inputs=skill["inputs"])
        if skill.get("task_name"):
            job["task_name"] = skill["task_name"]
        return self.invoke(skill["id"], job, root=True)

    def trace(self, job, name, parent, call_id, event, **fields):
        if "run_id" in job:
            row = dict(step=job["step"], skill=name, parent=parent, id=call_id, event=event,
                       monotonic_ns=monotonic_ns(), **fields)
            with self.lock, (run_dir(job) / "skill-calls.jsonl").open("a") as log:
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def invoke(self, name, job, *, root=False, parent=None):
        spec = self.skills[name]
        service, operation = spec["service"], spec["operation"]
        url = SKILL_SERVICES[service]
        job = dict(job, operation=operation)
        call_id = str(uuid4())
        self.trace(job, name, parent, call_id, "call", service=service, task_name=job.get("task_name"))
        try:
            if "run_id" in job:
                if name not in {"stop-motion", "finish-motion"} and not alive(run_dir(job)):
                    raise InterruptedError("実行が終了しました")
                if service == "robot-io" and operation in {"play", "segment", "state", "cut"}:
                    with self.lock:
                        job["token"] = self.sessions.get(job["run_id"])

            def dependency(child, args):
                if child not in spec["uses"] or not isinstance(args, dict):
                    raise ValueError(f"{name} cannot invoke {child}")
                context = {k:job[k] for k in ("run_id", "mode", "profile", "step")}
                return self.invoke(child, dict(context, args=args), parent=call_id)

            route = "skill" if root else "action"
            if spec.get("uses"):
                result = drive(url, "/dialog/" + route, job, dependency, error_detail,
                               lambda: (run_dir(job) / "cancelled").touch())
            else:
                result = request_json("POST", url + "/" + route, job,
                                      timeout=5 if name in {"stop-motion", "finish-motion"} else None)
            if name == "open-motion":
                with self.lock:
                    self.sessions[job["run_id"]] = result["token"]
                result = {"ready": True}
            stamp = result.get("sent_ns", result.get("observed_ns"))
            if name == "observe-wrist-history":
                stamp = result["history"][-1]["monotonic_ns"]
            self.trace(job, name, parent, call_id, "return", outputs=list(result.get("outputs", {})), stamp_ns=stamp)
            return result
        except Exception as exc:
            self.trace(job, name, parent, call_id, "error", error=error_detail(exc))
            raise

    def cancel(self, directory, mode):
        try:
            return self.finish(directory, mode, True)
        except RuntimeError:
            # The persistent cancellation marker also reaches the I/O worker.
            pass

    def finish(self, directory, mode, failed):
        if failed:
            (directory / "cancelled").touch()
        job = dict(run_id=directory.name, mode=mode, step=0, args={})
        try:
            return self.invoke("stop-motion" if failed else "finish-motion", job)
        finally:
            with self.lock:
                self.sessions.pop(directory.name, None)

    def wrist_infer(self, observation, context):
        if "detector_sha256" not in observation:
            observation = self.invoke("mask-wrist-images", {"args":{"observation": observation}})
        return self.invoke("predict-wrist", {"args":{"observation": observation, "context": context}})

    def check_wrist(self, bundle):
        checks = []
        for side in ("right", "left"):
            example = self.invoke("observe-recorded-wrist", {"args":{"side": side, "bundle": bundle}})
            result = self.wrist_infer(example["observation"], {"side": side})
            action, expected = result["action"], example["expected"]
            if action is None or len(action) != 6:
                raise ValueError(f"{side} UMI returned no target for the recorded cup")
            mm, deg = 1000 * dist(action[:3], expected[:3]), degrees(dist(action[3:], expected[3:]))
            if not all(isfinite(n) and n <= .01 for n in (mm, deg)):
                raise ValueError(f"{side} UMI differs from the recorded target")
            checks.append(dict(side=side, position_difference_mm=mm, rotation_vector_difference_deg=deg))
        self.invoke("reset-wrist", {"args": {}})
        return checks
