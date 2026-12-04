"""Internal task execution API. Only this service can open the robot command transport."""
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
from threading import Thread

from .anchor import run_step
from .tasks import Conflict, TaskRunner


def handler(runner):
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
            if self.path == "/api/status":
                self.reply(200, runner.status())
            else:
                self.reply(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path not in {"/api/start", "/api/home", "/api/stop"}:
                return self.reply(404, {"error": "Unknown route"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request length")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/stop":
                    result = runner.cancel(body["run_id"])
                else:
                    result = runner.start(body["task"], self.path.rsplit("/", 1)[1], str(body["request_id"]))
            except Conflict as exc:
                return self.reply(409, {"error": str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                return self.reply(400, {"error": str(exc)})
            self.reply(202, result)

        def log_message(self, *args):
            pass
    return Handler


def main():
    runs = Path(os.environ.get("KATA_RUNS", "/runs"))
    runs.mkdir(exist_ok=True, parents=True)
    with (runs / ".executor.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = TaskRunner(Path("/kata/library"), runs, os.environ["KATA_MODE"], run_step)
        with ThreadingHTTPServer(("0.0.0.0", 8080), handler(runner)) as server:
            def shutdown(*args):
                runner.stop.set()
                Thread(target=server.shutdown, daemon=True).start()
            signal.signal(signal.SIGTERM, shutdown)
            signal.signal(signal.SIGINT, shutdown)
            try:
                server.serve_forever(.1)
            finally:
                runner.close()


if __name__ == "__main__":
    main()
