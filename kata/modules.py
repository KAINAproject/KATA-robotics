"""Private HTTP protocol for skill services. Requests use a run ID and numbered artifacts."""
from contextlib import contextmanager
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
from threading import Event, Thread
from uuid import UUID

from .detection import ObservationUnavailable, RunSignal, TargetNotDetected
from .skill_dialog import SkillDialogs

RUNS = Path(os.environ.get("KATA_RUNS", "/runs"))
MODE = os.environ.get("KATA_MODE", "recorded")
SKILL_SERVICES = {
    "robot-io": "http://robot-io:8080",
    "perception": "http://perception:8080",
    "trajectory/reference-ik": "http://reference-ik:8080",
    "trajectory/wrist-dp": "http://wrist-dp:8081",
}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run_dir(job):
    if job["mode"] != MODE:
        raise ValueError("Run mode differs from service mode")
    return RUNS / str(UUID(job["run_id"]))


def step_dir(job, key=None):
    step = job["step"] if key is None else job["inputs"][key]
    if type(step) is not int or step < 1 or step > job["step"]:
        raise ValueError("Invalid skill artifact reference")
    return run_dir(job) / f"step-{step}"


def profile_path(job):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", job["profile"]):
        raise ValueError("Invalid profile")
    return run_dir(job) / "profiles" / (job["profile"] + ".json")


def owned(directory):
    try:
        with (directory / "owner.lock").open("r") as owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def alive(directory):
    return not (directory / "cancelled").exists() and owned(directory)


@contextmanager
def watching(job, *, on_failure=None):
    directory = run_dir(job)
    if not alive(directory):
        raise InterruptedError("実行が終了しました")
    stop, done = RunSignal(on_failure), Event()
    def watch():
        while not done.wait(.05):
            if not alive(directory):
                stop.set()
                return
    thread = Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield stop
        if stop.failure:
            raise stop.failure
        if stop.is_set():
            raise InterruptedError("停止しました")
    except Exception as exc:
        if stop.failure is not None and stop.failure is not exc:
            raise stop.failure from exc
        raise
    finally:
        done.set()
        thread.join()


def error_detail(exc):
    error = {"message": str(exc), "code": getattr(exc, "code", "execution_error")}
    if isinstance(exc, TargetNotDetected):
        error.update(source=exc.source, attempts=exc.attempts)
    if isinstance(exc, InterruptedError):
        error["code"] = "stopped"
    return error


def skill_once(service, job):
    """A retransmitted run/step gets its durable receipt, including across a service restart."""
    dest = step_dir(job)
    dest.mkdir(exist_ok=True)
    with (dest / ".skill.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        request, receipt = dest / "request.json", dest / "result.json"
        identity = dict(job, service=service.name)
        if request.exists():
            if read(request) != identity:
                raise ValueError("Skill step ID was already used with different arguments")
            failure = dest / "failure.json"
            if failure.exists():
                error = read(failure)
                if error["code"] == "target_not_detected":
                    raise TargetNotDetected(error["source"], error["attempts"])
                if error["code"] == "observation_unavailable":
                    raise ObservationUnavailable(error["message"])
                if error["code"] == "stopped":
                    raise InterruptedError(error["message"])
                raise RuntimeError(error["message"])
            if not receipt.exists():
                raise InterruptedError("開始済みのステップが中断されました")
            return read(receipt)
        if not alive(run_dir(job)):
            raise InterruptedError("実行が終了しました")
        write(request, identity)
        try:
            result = service.handle(job["operation"], job)
        except Exception as exc:
            write(dest / "failure.json", error_detail(exc))
            raise
        write(receipt, result)
        return result


def serve(service, port=8080, *, max_request_bytes=16 * 1024 * 1024):
    dialogs = SkillDialogs()

    class Handler(BaseHTTPRequestHandler):
        disable_nagle_algorithm = True
        def answer(self, status, result):
            data = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def do_GET(self):
            if self.path == "/health":
                info = service.health() if hasattr(service, "health") else {}
                self.answer(200, {"status":"ok", "service":service.name, "mode":MODE, **info})
            else:
                self.answer(404, {})

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 <= size <= max_request_bytes or (size == 0 and self.path != "/reset"):
                    raise ValueError("Invalid message size")
                body = json.loads(self.rfile.read(size)) if size else {}
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                route = self.path.lstrip("/")
                if route == "reply":
                    result = dialogs.reply(body)
                elif route in {"dialog/skill", "dialog/action"}:
                    def run(job):
                        if route == "dialog/skill":
                            return skill_once(service, job)
                        return service.handle(job["operation"], job)
                    return dialogs.serve(self, body, run, lambda: owned(run_dir(body)), error_detail)
                elif route == "skill":
                    result = skill_once(service, body)
                elif route == "action":
                    result = service.handle(body["operation"], body)
                else:
                    return self.answer(404, {})
            except (ConnectionResetError, BrokenPipeError):
                return
            except Exception as exc:
                self.answer(409, {"error":error_detail(exc)})
            else:
                self.answer(200, result)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("0.0.0.0", port), Handler) as server:
        def shutdown(*_):
            Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, shutdown)
        signal.signal(signal.SIGINT, shutdown)
        try:
            server.serve_forever(.1)
        finally:
            if hasattr(service, "close"):
                service.close()
