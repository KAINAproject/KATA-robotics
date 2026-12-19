"""Phone-facing task orchestration API."""
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
from threading import Thread

from .dispatch import SkillDispatcher
from .http_client import request_json
from .kettle_edit import KettleTrajectoryEditor, PROFILE, StaleKettleEdit
from .modules import error_detail
from .teaching import TeachingSessions
from .tasks import Conflict, TaskRunner


def handler(runner, teaching=None, kettle_editor=None):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/wrist/health":
                try:
                    return self.reply(200, runner.run_step.invoke("describe-wrist", {"args":{}}))
                except Exception as exc:
                    return self.reply(503, {"error":error_detail(exc)})
            if teaching and self.path == "/api/teaching/status":
                return self.reply(200, teaching.status())
            if kettle_editor and self.path == "/api/kettle-trajectory":
                return self.edit_kettle()
            if self.path == "/api/status":
                self.reply(200, runner.status())
            else:
                self.reply(404, {"error": "Unknown route"})

        def edit_kettle(self, body=None):
            try:
                result = kettle_editor.edit(body, save=self.path.endswith("/save"))
            except StaleKettleEdit as exc:
                return self.reply(409, {"error": str(exc)})
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                return self.reply(400, {"error": str(exc)})
            except OSError as exc:
                return self.reply(503, {"error": str(exc)})
            return self.reply(200, result)

        def do_POST(self):
            if self.path in {"/wrist/infer", "/wrist/reset", "/wrist/check"}:
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 <= size <= 64 * 1024 * 1024:
                        raise ValueError("Invalid wrist message size")
                    data = json.loads(self.rfile.read(size)) if size else {}
                    dispatcher = runner.run_step
                    if self.path == "/wrist/infer":
                        result = dispatcher.wrist_infer(data["observation"], data["context"])
                    elif self.path == "/wrist/check":
                        result = {"recorded_checks":dispatcher.check_wrist(data["bundle"])}
                    else:
                        result = dispatcher.invoke("reset-wrist", {"args":{}})
                    return self.reply(200, result)
                except Exception as exc:
                    return self.reply(409, {"error":error_detail(exc)})
            if self.path not in {"/api/start", "/api/home", "/api/start-selected", "/api/home-selected", "/api/check-selected",
                                 "/api/auto-recovery", "/api/stop", "/api/recover", "/api/diagnose", "/api/teaching/start", "/api/teaching/stop",
                                 "/api/kettle-trajectory/preview", "/api/kettle-trajectory/save"}:
                return self.reply(404, {"error": "Unknown route"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request length")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if self.path.startswith("/api/kettle-trajectory/"):
                    return self.edit_kettle(body) if kettle_editor else self.reply(404, {"error": "Unknown route"})
                if teaching and self.path == "/api/teaching/start":
                    result = teaching.start(body["task"], body["request_id"])
                elif teaching and self.path == "/api/teaching/stop":
                    result = teaching.stop(body["run_id"])
                elif self.path == "/api/auto-recovery":
                    result = runner.set_auto_recovery(body["enabled"])
                elif self.path == "/api/recover":
                    result = runner.recover(body["run_id"],body["option_id"],body["request_id"])
                elif self.path == "/api/diagnose":
                    result = runner.diagnose(body["run_id"])
                elif self.path == "/api/stop":
                    result = runner.cancel(body["run_id"])
                else:
                    action = self.path.rsplit("/", 1)[1]
                    if (action.endswith("-selected") or "action_ids" in body) and not isinstance(body.get("action_ids"), list):
                        raise ValueError("実行する所作を選んでください")
                    result = runner.start(body["task"], action.removesuffix("-selected"), str(body["request_id"]),
                                          action_ids=body.get("action_ids"), refinement_mode=body.get("refinement_mode"),
                                          action_refinement_modes=body.get("action_refinement_modes"))
            except Conflict as exc:
                return self.reply(409, {"error": str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                return self.reply(400, {"error": str(exc)})
            self.reply(202, result)

        def log_message(self, *args):
            pass
    return Handler


def request_plan(task, steps, directory, mode, stop):
    return request_json("POST", "http://task-understanding:8080/action",
                        dict(operation="plan", task=task, recipe=steps, run_id=directory.name, mode=mode),
                        timeout=None, stop=stop)


def request_diagnosis(dispatcher, directory, state):
    job = dict(run_id=directory.name, step=state.get("step",0), mode=state["mode"], args={})
    if state.get("step"):
        step = directory / f"step-{state['step']}"
        if (step/"request.json").is_file() and state.get("failure_monotonic_ns"):
            profile = json.loads((step/"request.json").read_bytes())["profile"]
            try:
                dispatcher.invoke("capture-failure-observations", dict(job, profile=profile,
                                  args={"failure_ns":state["failure_monotonic_ns"]}))
            except (OSError,RuntimeError,ValueError):
                pass  # The diagnosis will identify missing camera samples.
    return dispatcher.invoke("diagnose-robot-motion", job)


def main():
    runs = Path(os.environ.get("KATA_RUNS", "/runs"))
    runs.mkdir(exist_ok=True, parents=True)
    with (runs / ".executor.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        library = Path("/kata/library")
        dispatcher = SkillDispatcher(library)
        identity = dispatcher.invoke("describe-wrist", {"args":{}})
        print(json.dumps({"recorded_checks": dispatcher.check_wrist(identity["bundle"])}), flush=True)
        runner = TaskRunner(library, runs, os.environ["KATA_MODE"], dispatcher, planner=request_plan,
                            diagnoser=lambda d,s:request_diagnosis(dispatcher,d,s), preflight=dispatcher.preflight)
        teaching = TeachingSessions(runner)
        profile = runner.catalog.profiles.get(PROFILE)
        kettle_editor = KettleTrajectoryEditor(profile, runs) if profile else None
        with ThreadingHTTPServer(("0.0.0.0", 8080), handler(runner, teaching, kettle_editor)) as server:
            def shutdown(*args):
                runner.stop.set()
                Thread(target=server.shutdown, daemon=True).start()
            signal.signal(signal.SIGTERM, shutdown)
            signal.signal(signal.SIGINT, shutdown)
            try:
                server.serve_forever(.1)
            finally:
                teaching.close()
                runner.close()


if __name__ == "__main__":
    main()
