from __future__ import annotations

import json
import logging
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol
from urllib.parse import urlsplit


LOG = logging.getLogger("kaina-policy-service")


class Policy(Protocol):
    def health(self) -> dict[str, Any]: ...

    def infer(self, observation: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]: ...

    def prepare(self, context: dict[str, Any]) -> dict[str, Any]: ...

    def reset(self) -> None: ...


def serve(policy: Policy, port: int = 8080, *, host: str = "0.0.0.0") -> None:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            LOG.info("%s - %s", self.client_address[0], format % args)

        def read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if length > 64 * 1024 * 1024:
                raise ValueError("request body exceeds 64 MiB")
            value = json.loads(self.rfile.read(length) if length else b"{}")
            if not isinstance(value, dict):
                raise ValueError("request body must be a JSON object")
            return value

        def send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status.value)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def dispatch(self) -> tuple[HTTPStatus, dict[str, Any]]:
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if self.command == "GET" and path == "/health":
                health = policy.health()
                status = HTTPStatus.OK if health.get("status") == "ok" else HTTPStatus.SERVICE_UNAVAILABLE
                return status, health
            if self.command == "POST" and path == "/infer":
                body = self.read_json()
                observation = body.get("observation")
                context = body.get("context", {})
                if not isinstance(observation, dict):
                    raise ValueError("observation must be a JSON object")
                if not isinstance(context, dict):
                    raise ValueError("context must be a JSON object")
                return HTTPStatus.OK, policy.infer(observation, context)
            if self.command == "POST" and path == "/state_features":
                body = self.read_json()
                state_features = getattr(policy, "state_features", None)
                if not callable(state_features):
                    return HTTPStatus.NOT_FOUND, {
                        "error": "policy does not support state features"
                    }
                if "states" in body:
                    states = body["states"]
                    if not isinstance(states, dict) or not 1 <= len(states) <= 4:
                        raise ValueError("states must contain one to four named joint states")
                    return HTTPStatus.OK, {
                        "states": {name: state_features(state) for name, state in states.items()}
                    }
                return HTTPStatus.OK, state_features(body.get("state"))
            if self.command == "POST" and path == "/prepare":
                context = self.read_json()
                prepare = getattr(policy, "prepare", None)
                if not callable(prepare):
                    return HTTPStatus.NOT_FOUND, {
                        "error": "policy does not support preparation"
                    }
                return HTTPStatus.OK, prepare(context)
            if self.command == "POST" and path == "/reset":
                self.read_json()
                policy.reset()
                return HTTPStatus.OK, {"status": "reset"}
            return HTTPStatus.NOT_FOUND, {"error": f"route not found: {self.command} {path}"}

        def handle_request(self) -> None:
            try:
                status, payload = self.dispatch()
            except ValueError as exc:
                status, payload = HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            except Exception as exc:  # Keep the service alive and surface model errors to the Hub.
                LOG.exception("inference request failed")
                status, payload = HTTPStatus.INTERNAL_SERVER_ERROR, {
                    "error": f"{type(exc).__name__}: {exc}"
                }
            self.send_json(status, payload)

        do_GET = handle_request
        do_POST = handle_request

    class LowLatencyThreadingHTTPServer(ThreadingHTTPServer):
        daemon_threads = True

        def get_request(self) -> tuple[Any, Any]:
            connection, address = super().get_request()
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return connection, address

    server = LowLatencyThreadingHTTPServer((host, port), Handler)
    LOG.info("%s listening on %s:%d", policy.health().get("name", "policy"), host, port)
    server.serve_forever()
