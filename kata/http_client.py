"""Direct JSON requests between KATA services on the module network."""
from contextlib import contextmanager
from socket import SHUT_RDWR
from threading import Event, Thread
from time import monotonic_ns

from .detection import GraspNotConverged, MotionCheckFailed, ObservationUnavailable, TargetNotDetected
from http.client import HTTPConnection, HTTPException
import json
from urllib.parse import urlsplit


def raise_detail(detail, service=None):
    code, message = detail.get("code"), detail["message"]
    if code == "target_not_detected":
        raise TargetNotDetected(detail["source"], detail["attempts"], message=message)
    if code == "grasp_not_converged":
        raise GraspNotConverged(message)
    if code == "motion_preflight_failed":
        raise MotionCheckFailed(message)
    if code == "observation_unavailable":
        raise ObservationUnavailable(message)
    if code == "stopped":
        raise InterruptedError(message)
    raise RuntimeError(f"{service}: {message}" if service else message)


@contextmanager
def module_connection(host, port, timeout, stop=None):
    connection = HTTPConnection(host, port, timeout=timeout if stop is None else 8)
    if stop is None:
        try:
            yield connection
        finally:
            connection.close()
        return
    finished, watcher = Event(), None
    try:
        if stop.is_set():
            raise InterruptedError("停止しました")
        connection.connect()
        sock = connection.sock
        sock.settimeout(timeout)

        def interrupt():
            while not finished.wait(.1):
                if stop.is_set():
                    try:
                        sock.shutdown(SHUT_RDWR)
                    except OSError:
                        pass
                    return

        watcher = Thread(target=interrupt, daemon=True)
        watcher.start()
        yield connection
    finally:
        if watcher:
            finished.set()
            watcher.join()
        connection.close()
        if stop.is_set():
            raise InterruptedError("停止しました")


def request_json(method, url, payload=None, timeout=5, *, stop=None):
    timing = {} if isinstance(payload, dict) and payload.get("operation") == "feedback" else None
    endpoint = urlsplit(url)
    if endpoint.scheme != "http" or not endpoint.hostname:
        raise ValueError(f"Invalid module endpoint {url}")
    path = endpoint.path or "/"
    if endpoint.query:
        path += "?" + endpoint.query
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    try:
        with module_connection(endpoint.hostname, endpoint.port, timeout, stop) as connection:
            if timing is not None:
                timing["connect_start"] = monotonic_ns()
                if connection.sock is None:
                    connection.connect()
                timing["connected"] = monotonic_ns()
            connection.request(method, path, body, {"Content-Type": "application/json"})
            if timing is not None:
                timing["sent"] = monotonic_ns()
            response = connection.getresponse()
            if timing is not None:
                timing["headers"] = monotonic_ns()
            data = response.read()
            if not 200 <= response.status < 300:
                try:
                    detail = json.loads(data).get("error")
                except (ValueError, AttributeError):
                    detail = None
                if isinstance(detail, dict):
                    raise_detail(detail, endpoint.hostname)
                raise RuntimeError(f"{method} {url} returned HTTP {response.status}: {data.decode(errors='replace')}")
    except InterruptedError:
        raise
    except (HTTPException, OSError) as exc:
        raise RuntimeError(f"{method} {url} failed: {exc}") from exc
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError(f"{method} {url} returned a non-object response")
    if timing is not None:
        timing["decoded"] = monotonic_ns()
        result["_client_ns"] = timing
    return result
