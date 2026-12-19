"""Serve the phone UI, Foxglove downloads, and fixed task executor routes."""
from base64 import b64decode
from functools import lru_cache
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from shutil import copyfileobj
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
FOXGLOVE = ROOT.parent / "foxglove"
EXTENSION_URL = "/downloads/kata-operator.foxe"
LAYOUT_URL = "/downloads/operator-layout.json"
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/voice-start.wav": ("voice-start.wav", "audio/wav"),
          "/voice-stop.wav": ("voice-stop.wav", "audio/wav"),
          "/voice-home.wav": ("voice-home.wav", "audio/wav"),
          "/voltage-low.wav": ("voltage-low.wav", "audio/wav"),
          "/teaching-actions.js": ("teaching-actions.js", "text/javascript; charset=utf-8"),
          "/motion-check.js": ("motion-check.js", "text/javascript; charset=utf-8"),
          "/kettle-trajectory": ("kettle-trajectory.html", "text/html; charset=utf-8"),
          "/kettle-trajectory.js": ("kettle-trajectory.js", "text/javascript; charset=utf-8"),
          "/kettle-trajectory.css": ("kettle-trajectory.css", "text/css; charset=utf-8"),
          "/kettle-trajectory-scene.js": ("kettle-trajectory-scene.js", "text/javascript; charset=utf-8"),
          "/trajectory-assets/three.module.min.js": ("vendor/three-0.160.1/three.module.min.js", "text/javascript; charset=utf-8"),
          "/trajectory-assets/OrbitControls.js": ("vendor/three-0.160.1/OrbitControls.js", "text/javascript; charset=utf-8"),
          "/trajectory-assets/TransformControls.js": ("vendor/three-0.160.1/TransformControls.js", "text/javascript; charset=utf-8"),
          "/trajectory-assets/three-license.txt": ("vendor/three-0.160.1/LICENSE", "text/plain; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}


@lru_cache(maxsize=1)
def robot_geometry():
    text = (FOXGLOVE / "src" / "assets" / "robotAsset.ts").read_bytes()
    data = re.search(rb'ROBOT_ASSET_GZIP\s*=\s*"([A-Za-z0-9+/=]+)"', text)
    if data is None:
        raise ValueError("KAINA robot asset is missing")
    return b64decode(data[1], validate=True)


def power_status():
    conn = HTTPConnection("robot-power", 8080, timeout=.5)
    try:
        conn.request("GET", "/status")
        response = conn.getresponse()
        if response.status == 200:
            return json.loads(response.read())
    except (OSError, HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return dict(state="unavailable", message="実機の電圧監視サービスと通信できません")


class Handler(BaseHTTPRequestHandler):
    def content_headers(self, status, content_type, length, filename=None, encoding=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def reply(self, status, data, content_type="application/json; charset=utf-8", *, encoding=None):
        self.content_headers(status, content_type, len(data), encoding=encoding)
        if self.command != "HEAD":
            self.wfile.write(data)

    def download(self, path):
        try:
            if path == EXTENSION_URL:
                manifest = json.loads((FOXGLOVE / "package.json").read_text())
                filename = "{publisher}.{name}-{version}.foxe".format_map(manifest)
                content_type = "application/octet-stream"
            else:
                filename = "operator-layout.json"
                content_type = "application/json"
            stream = (FOXGLOVE / filename).open("rb")
        except FileNotFoundError:
            return self.reply(404, b'{}')

        with stream:
            self.content_headers(200, content_type, os.fstat(stream.fileno()).st_size, filename)
            if self.command != "HEAD":
                copyfileobj(stream, self.wfile)

    def forward(self, body=None):
        timeout = 15 if self.path.startswith("/api/kettle-trajectory") else 4
        conn = HTTPConnection("executor", 8080, timeout=timeout)
        try:
            method = "GET" if self.command == "HEAD" else self.command
            conn.request(method, self.path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            if self.command == "GET" and self.path == "/api/status" and response.status == 200:
                status = json.loads(data)
                if status["mode"] == "live":
                    status["power"] = power_status()
                    data = json.dumps(status, ensure_ascii=False).encode()
            self.reply(response.status, data)
        except (OSError, HTTPException):
            self.reply(503, json.dumps({"error": "KATA実行器と通信できません"}, ensure_ascii=False).encode())
        finally:
            conn.close()

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path in (EXTENSION_URL, LAYOUT_URL):
            return self.download(path)
        if path == "/trajectory-assets/robot.json":
            try:
                return self.reply(200, robot_geometry(), encoding="gzip")
            except (OSError, ValueError):
                return self.reply(404, b'{"error":"KAINA robot geometry unavailable"}')
        if path in ASSETS:
            name, content_type = ASSETS[path]
            return self.reply(200, (ROOT / name).read_bytes(), content_type)
        if self.path in {"/api/status", "/api/teaching/status", "/api/kettle-trajectory"}:
            return self.forward()
        self.reply(404, b'{}')

    do_HEAD = do_GET

    def do_POST(self):
        if self.path not in {"/api/start", "/api/stop", "/api/home", "/api/start-selected", "/api/home-selected", "/api/check-selected",
                             "/api/auto-recovery", "/api/recover", "/api/diagnose",
                             "/api/teaching/start", "/api/teaching/stop",
                             "/api/kettle-trajectory/preview", "/api/kettle-trajectory/save"}:
            return self.reply(404, b'{}')
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.reply(403, b'{}')
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, b'{}')
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.reply(400, b'{}')
        if not 0 < length <= 4096:
            return self.reply(400, b'{}')
        self.forward(self.rfile.read(length))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
