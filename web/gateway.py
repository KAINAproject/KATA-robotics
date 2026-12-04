"""Serve the phone UI and forward its four fixed routes to the task executor."""
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).parent
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def forward(self, body=None):
        conn = HTTPConnection("executor", 8080, timeout=4)
        try:
            conn.request(self.command, self.path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            self.reply(response.status, response.read())
        except (OSError, HTTPException):
            self.reply(503, json.dumps({"error": "KATA実行器と通信できません"}, ensure_ascii=False).encode())
        finally:
            conn.close()

    def do_GET(self):
        if self.path in ASSETS:
            name, content_type = ASSETS[self.path]
            return self.reply(200, (ROOT / name).read_bytes(), content_type)
        if self.path == "/api/status":
            return self.forward()
        self.reply(404, b'{}')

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
