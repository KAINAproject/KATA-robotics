"""A running skill yields named dependencies on the HTTP request opened by Executor.

Only Executor opens connections. Replies can arrive out of order while a wrist
observation and a motion segment are in flight on different worker threads.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from http.client import HTTPConnection
import json
from select import select
from socket import MSG_PEEK, SHUT_RDWR
from threading import Lock
from time import monotonic_ns
from urllib.parse import urlsplit
from uuid import uuid4

from .http_client import raise_detail, request_json


class SkillJob(dict):
    def __init__(self, job, ask):
        super().__init__(job)
        self.ask = ask


class SkillDialogs:
    def __init__(self):
        self.pending = {}
        self.lock = Lock()

    def reply(self, message):
        with self.lock:
            future = self.pending.get(message["id"])
            if future is None or future.done():
                raise ValueError("Skill request has expired")
            future.set_result(message)
        return {"received": True}

    def serve(self, handler, job, run, active, error_detail):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/x-ndjson")
        handler.end_headers()
        output_lock = Lock()

        def emit(message, timing=None):
            if timing is not None:
                message["timed"] = True
                timing["encode_start"] = monotonic_ns()
            line = json.dumps(message, allow_nan=False).encode() + b"\n"
            if timing is not None:
                timing["encoded"] = monotonic_ns()
            with output_lock:
                handler.wfile.write(line)
                handler.wfile.flush()
                if timing is not None:
                    timing["sent"] = monotonic_ns()

        def ask(name, *, _timing=None, **args):
            key, future = str(uuid4()), Future()
            with self.lock:
                self.pending[key] = future
            try:
                emit({"id": key, "need": name, "args": args}, _timing)
                while True:
                    try:
                        reply = future.result(timeout=.1)
                        break
                    except TimeoutError:
                        # Allow an I/O stop receipt to arrive after cancellation while
                        # the executor still owns the run and its connection is open.
                        readable, _, _ = select([handler.connection], [], [], 0)
                        if not active() or (readable and not handler.connection.recv(1, MSG_PEEK)):
                            raise InterruptedError("実行が終了しました")
                if _timing is not None:
                    _timing.update(reply.get("timing", {}), replied=monotonic_ns())
                if "error" in reply:
                    raise_detail(reply["error"])
                return reply["result"]
            finally:
                with self.lock:
                    self.pending.pop(key, None)

        try:
            result = run(SkillJob(job, ask))
        except Exception as exc:
            emit({"error": error_detail(exc)})
        else:
            emit({"result": result})


def drive(url, path, job, invoke, error_detail, abort):
    endpoint = urlsplit(url)
    connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=None)

    def answer(event, timing):
        if timing is not None:
            timing["worker"] = monotonic_ns()
        try:
            reply = {"result": invoke(event["need"], event["args"])}
        except Exception as exc:
            reply = {"error": error_detail(exc)}
        if timing is not None:
            reply["timing"] = dict(timing, answered=monotonic_ns())
        try:
            request_json("POST", url + "/reply", dict(reply, id=event["id"]), timeout=5)
        except Exception:
            # Wake the stream reader if a dependency result could not be delivered.
            abort()
            try:
                stream_socket.shutdown(SHUT_RDWR)
            except OSError:
                pass
            raise

    workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="skill-input")
    reported = False
    try:
        connection.request("POST", path, json.dumps(job, allow_nan=False).encode(), {"Content-Type":"application/json"})
        stream_socket = connection.sock
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{endpoint.hostname} returned HTTP {response.status}")
            for line in response:
                received = monotonic_ns()
                event = json.loads(line)
                if "need" in event:
                    timing = dict(received=received, decoded=monotonic_ns()) if event.get("timed") else None
                    workers.submit(answer, event, timing)
                elif "error" in event:
                    reported = True
                    raise_detail(event["error"])
                else:
                    return event["result"]
            raise RuntimeError(f"{endpoint.hostname} closed the skill without a result")
    except Exception:
        if not reported:
            abort()
        raise
    finally:
        connection.close()
        workers.shutdown(wait=True)
