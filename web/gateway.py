"""Serve the phone UI, Foxglove downloads, and fixed task executor routes."""
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
FOXGLOVE = ROOT.parent / "foxglove"
EXTENSION_URL = "/downloads/kata-operator.foxe"
LAYOUT_URL = "/downloads/operator-layout.json"
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}


class Handler(BaseHTTPRequestHandler):
    def content_headers(self, status, content_type, length, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

    def reply(self, status, data, content_type="application/json; charset=utf-8"):
        self.content_headers(status, content_type, len(data))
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
        conn = HTTPConnection("executor", 8080, timeout=4)
        try:
            method = "GET" if self.command == "HEAD" else self.command
            conn.request(method, self.path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.reply(response.status, response.read())
        except (OSError, HTTPException):
            self.reply(503, json.dumps({"error": "KATA実行器と通信できません"}, ensure_ascii=False).encode())
        finally:
            conn.close()

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path in (EXTENSION_URL, LAYOUT_URL):
            return self.download(path)
        if path in ASSETS:
            name, content_type = ASSETS[path]
            return self.reply(200, (ROOT / name).read_bytes(), content_type)
        if self.path == "/api/status":
            return self.forward()
        self.reply(404, b'{}')

    do_HEAD = do_GET

    def do_POST(self):
        if self.path not in {"/api/start", "/api/stop", "/api/home"}:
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
