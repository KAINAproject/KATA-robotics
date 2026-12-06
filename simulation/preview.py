"""Read-only video player for completed MuJoCo runs."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

MEDIA = {"rollout.mp4", "summary.json", "steps.jsonl", "prediction.jpg", "scene.jpg", "camera-comparison.jpg"}


class Player(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.serve(False)

    def do_GET(self):
        self.serve(True)

    def serve(self, body):
        path = unquote(urlsplit(self.path).path)
        if path in ("/", "/runs.json"):
            if path == "/":
                content = Path(__file__).with_name("preview.html").read_bytes()
                kind = "text/html; charset=utf-8"
            else:
                runs = []
                for summary in sorted(self.server.root.glob("*/summary.json"), reverse=True):
                    try:
                        info = json.loads(summary.read_bytes())
                    except (OSError, ValueError):
                        continue
                    if (summary.parent / "rollout.mp4").is_file():
                        runs.append(
                            dict(
                                id=summary.parent.name,
                                mask_iou=info.get("median_mask_iou"),
                                has_camera_comparison=(summary.parent / "camera-comparison.jpg").is_file(),
                                **{
                                    k: info[k]
                                    for k in (
                                        "target",
                                        "mask_source",
                                        "offset_xy_m",
                                        "status",
                                        "predictions",
                                        "final_distance_m",
                                    )
                                },
                            )
                        )
                content, kind = json.dumps(runs).encode(), "application/json"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            if body:
                self.wfile.write(content)
            return
        parts = path.strip("/").split("/")
        if len(parts) != 2 or not re.fullmatch("[a-zA-Z0-9.-]+", parts[0]) or parts[1] not in MEDIA:
            self.send_error(404)
            return
        src = (self.server.root / parts[0] / parts[1]).resolve()
        if not src.is_relative_to(self.server.root) or not src.is_file():
            self.send_error(404)
            return
        with src.open("rb") as stream:
            length = src.stat().st_size
            first, last = 0, length - 1
            request_range = self.headers.get("Range")
            if request_range:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", request_range)
                if not match or not any(match.groups()):
                    self.send_error(416)
                    return
                start, end = match.groups()
                first = int(start) if start else max(0, length - int(end))
                last = min(int(end), length - 1) if start and end else length - 1
                if not 0 <= first <= last < length:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{length}")
                    self.end_headers()
                    return
            self.send_response(206 if request_range else 200)
            self.send_header(
                "Content-Type", mimetypes.guess_type(src.name)[0] or "application/octet-stream"
            )
            self.send_header("Accept-Ranges", "bytes")
            if request_range:
                self.send_header("Content-Range", f"bytes {first}-{last}/{length}")
            remaining = last - first + 1
            self.send_header("Content-Length", str(remaining))
            self.end_headers()
            stream.seek(first)
            while body and remaining:
                chunk = stream.read(min(remaining, 64 * 1024))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, default=19071)
    parser.add_argument("--root", type=Path, default=Path("runs/mujoco"))
    args = parser.parse_args()
    with ThreadingHTTPServer((args.bind, args.port), Player) as server:
        server.root = args.root.resolve()
        print(f"http://{args.bind}:{args.port}/", flush=True)
        server.serve_forever()
