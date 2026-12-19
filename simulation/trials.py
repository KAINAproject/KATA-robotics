"""Run browser-requested trials in the dedicated MuJoCo Compose project."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
from threading import Lock
from uuid import UUID


PROJECT = Path(__file__).resolve().parents[1]
DIAGNOSABLE = {"target_not_detected", "step_limit", "ik_error", "invalid_prediction"}
TARGETS = ("right-cup", "left-cup", "kettle", "chakin")


@contextmanager
def gpu_slot(directory):
    """Coordinate the simulator and its diagnostics on the Jetson's shared GPU."""
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def write_json(path, data):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def validate_request(data):
    if not isinstance(data, dict) or data.get("target") not in TARGETS or data.get("mask") not in ("rgb", "sim"):
        raise ValueError("動作と認識方法を選んでください。")
    offsets = [data.get(key) for key in ("dx_cm", "dy_cm")]
    try:
        finite = all(type(n) in (int, float) and math.isfinite(n) for n in offsets)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError("道具の移動量を有限の数値で入力してください。")
    try:
        request_id = str(UUID(str(data.get("request_id"))))
    except ValueError as exc:
        raise ValueError("試行のリクエストIDが無効です。") from exc
    return dict(target=data["target"], mask=data["mask"], dx_cm=offsets[0], dy_cm=offsets[1],
                request_id=request_id)


class TrialConflict(Exception):
    pass


class Trials:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.current = root / ".operator.json"
        self.lock = Lock()

    @staticmethod
    def _container(trial):
        return "kata-mujoco-web-" + trial["id"].lower()

    def status(self):
        with self.lock:
            return self._status()

    def _status(self):
        if not self.current.exists():
            return None
        trial = json.loads(self.current.read_bytes())
        directory = self.root / trial["id"]
        summary = directory / "summary.json"
        if summary.exists():
            return dict(trial, state="finished", reason=json.loads(summary.read_bytes())["status"])
        error = directory / "error.json"
        if not error.exists():
            name = self._container(trial)
            listing = subprocess.run(["docker", "ps", "--all", "--quiet", "--filter", f"name=^/{name}$"],
                                     check=True, capture_output=True, text=True, timeout=8)
            if not listing.stdout.strip():
                write_json(error, {"message": "シミュレーターが結果を保存する前に終了しました。"})
        if error.exists():
            return dict(trial, state="failed", reason=json.loads(error.read_bytes())["message"])
        path = directory / "progress.json"
        progress = json.loads(path.read_bytes()) if path.exists() else None
        state = "running" if progress else "starting"
        if (directory / "stop.request").exists():
            state = "stopping"
        return dict(trial, state=state, progress=progress)

    def start(self, data, *, recommendation=None):
        if recommendation is None:
            request = validate_request(data)
        else:
            option, source = recommendation
            summary = json.loads((self.root / source["source_run"] / "summary.json").read_bytes())
            x, y = summary["offset_xy_m"]
            request = validate_request(dict(target=summary["target"], mask=summary["mask_source"],
                dx_cm=x*100, dy_cm=y*100, request_id=data.get("request_id")))
            request.update(view_rotation_deg=summary.get("view_rotation_deg", [0,0,0]), steps=summary["step_limit"],
                           corrections=[*summary.get("corrections", []), {"at_s": summary["sim_seconds"], "move": option["id"]}],
                           retry_of=source)
        with self.lock:
            previous = self._status()
            if previous and request["request_id"] == previous["request_id"]:
                if any(previous[key] != value for key, value in request.items()):
                    raise TrialConflict("同じリクエストIDの設定が異なります。")
                return previous
            if previous and previous["state"] not in ("finished", "failed"):
                raise TrialConflict("別の試行を実行中です。")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            trial = dict(request, id=f"{stamp}-{request['target']}-{request['mask']}")
            directory = self.root / trial["id"]
            directory.mkdir()
            if recommendation:
                write_json(directory / "retry.json", trial["retry_of"])
            write_json(self.current, trial)
            args = ["docker", "compose", "-f", str(PROJECT / "compose.mujoco.yaml"), "run",
                    "--detach", "--rm", "--no-deps", "-T", "--name", self._container(trial),
                    "--user", f"{os.getuid()}:{os.getgid()}", "--volume", f"{self.root}:/output",
                    "sim", "--operator-time", stamp, "--target", request["target"], "--mask", request["mask"],
                    "--dx", str(request["dx_cm"] / 100), "--dy", str(request["dy_cm"] / 100)]
            if recommendation:
                args.extend(["--steps", str(request["steps"]), "--corrections", json.dumps(request["corrections"])])
                # Older trials can have a non-default mount. Inherit it exactly for comparison.
                if any(request["view_rotation_deg"]):
                    args.extend(["--view-rotation-deg", *(str(n) for n in request["view_rotation_deg"])])
            try:
                subprocess.run(args, cwd=PROJECT, capture_output=True, text=True, check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                message = (getattr(exc, "stderr", "") or str(exc)).strip().splitlines()
                write_json(directory / "error.json", {"message": message[-1] if message else "MuJoCoを起動できませんでした。"})
                return self._status()
            return dict(trial, state="starting", progress=None)

    def stop(self, run_id):
        with self.lock:
            trial = self._status()
            if not trial or trial["id"] != run_id:
                raise TrialConflict("選んだ試行は現在の試行と異なります。")
            if trial["state"] in ("finished", "failed"):
                return trial
            (self.root / run_id / "stop.request").touch()
            return dict(trial, state="stopping")
