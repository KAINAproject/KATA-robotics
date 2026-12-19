"""Ground local Qwen's diagnosis in the saved MuJoCo observations and measured retry settings."""
import base64
import fcntl
import logging
import json
import math
from pathlib import Path
from queue import Queue
import re
import subprocess
from threading import Lock, Thread
from time import sleep
from uuid import uuid4

from kata.motion_diagnosis import MOVES, VERSION, joint_evidence, movement
from .trials import DIAGNOSABLE, PROJECT, gpu_slot, write_json

GPU_SLOT = PROJECT / "runs/mujoco/.gpu-slot"
RUN_NAME = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z-(?:kettle|chakin|right-cup|left-cup)-(?:rgb|sim)")


def observations(run, summary):
    rows = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
    seen = [r for r in rows if "visible_pixels" in r]
    ai = [r for r in seen if r["phase"] == "AI REFINEMENT"]
    refinement = None
    if ai and "prediction_local" in ai[-1] and "palm_xyz_m" in ai[0]:
        first, last = ai[0], ai[-1]
        point = last["prediction_local"][0]
        refinement = dict(observed_predictions=len(ai), last_step_mm=round(1000*math.hypot(*point[:3]),3),
            last_turn_deg=round(math.degrees(math.hypot(*point[3:])),3),
            measured_palm_displacement_mm=round(1000*math.dist(first["palm_xyz_m"],last["palm_xyz_m"]),2),
            grasp_distance_start_mm=round(1000*first["distance_to_taught_grasp_m"],2),
            grasp_distance_final_mm=round(1000*summary["final_distance_m"],2))
        if "applied_goal_xyz_m" in last:
            refinement["last_goal_from_measured_palm_mm"] = round(1000*math.dist(last["applied_goal_xyz_m"],last["palm_xyz_m"]),3)
    def counts(r):
        return dict(visible_px=r["visible_pixels"], mask_px=r["mask_pixels"], time_s=r["time_s"])
    return dict(refinement=refinement, target=summary["target"], mask=summary["mask_source"], offset_xy_m=summary["offset_xy_m"],
                status=summary["status"], predictions=summary["predictions"],
                predictions_with_overlap=sum((r["visible_pixels"] > 0 if summary["mask_source"] == "sim"
                                              else r.get("mask_iou", 0) > 0) for r in ai),
                entry=counts(seen[0]) if seen else None,
                peak_visible_px=max((r["visible_pixels"] for r in seen), default=0),
                peak_mask_px=max((r["mask_pixels"] for r in seen), default=0),
                last_observations=[counts(r) for r in seen[-3:]])


def _invoke(args, *, payload=None, timeout):
    result = subprocess.run(["docker", "compose", *args], cwd=PROJECT, input=payload, capture_output=True,
                            text=True, timeout=timeout)
    if result.returncode:
        message = result.stderr.strip().splitlines()
        raise RuntimeError(message[-1][:320] if message else "Dockerサービスから応答がありません。")
    return result.stdout


def inspect_entry(run):
    saved = run / "qwen-motion-probe.json"
    if saved.exists():
        cached = json.loads(saved.read_bytes())
        if cached.get("version") in (4, VERSION) and cached.get("probe", {}).get("available"):
            return cached["probe"]
    container = "kata-mujoco-diagnosis-" + uuid4().hex
    try:
        out = _invoke(["-f", "compose.mujoco.yaml", "run", "--rm", "--no-deps", "-T",
                       "--name", container, "--entrypoint", "python", "--volume", f"{run.parent}:/output:ro",
                       "sim", "-m", "simulation.diagnosis_probe", "/output/"+run.name], timeout=360)
    except subprocess.TimeoutExpired:
        # A detached daemon can keep a compose-run container alive after its CLI times out.
        subprocess.run(["docker", "stop", "--time", "2", container], capture_output=True, timeout=12)
        raise
    line = next((s for s in out.splitlines() if s.startswith("KATA_MOTION=")), None)
    if not line:
        raise ValueError("停止時の画像・関節計測を取得できませんでした。")
    probe = json.loads(line.split("=", 1)[1])
    write_json(saved, dict(version=VERSION, probe=probe))
    return probe



def candidate_motions(stop_reason, hand, probe):
    if not probe.get("available"):
        return []
    before = probe["before"]
    moves = [c for c in probe["candidates"] if c["id"] in MOVES]
    if before["rgb_mask_px"] == 0:
        recovered = [c for c in moves if c["rgb_mask_px"] > 0]
        moves = recovered or [c for c in moves if c["grasp_distance_mm"] < before["grasp_distance_mm"]]
    elif stop_reason == "step_limit":
        # Both tracking the tool in RGB and approaching the taught grasp matter in this trial.
        moves = [c for c in moves if c["rgb_mask_px"] > 0 and c["grasp_distance_mm"] < before["grasp_distance_mm"]]
    moves.sort(key=lambda c:(c["grasp_distance_mm"], -c["rgb_mask_px"], abs(c["measured_delta_deg"])))
    return [dict(id=c["id"],label=movement(hand,c["id"]),trial=c,
                 distance_reduced_mm=round(before["grasp_distance_mm"]-c["grasp_distance_mm"],1))
            for c in moves[:5]]


def analyze(run):
    summary = json.loads((run / "summary.json").read_bytes())
    observed = observations(run, summary)
    try:
        probe = inspect_entry(run)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        probe = {"available": False, "note": str(exc)}
    candidates = candidate_motions(summary["status"],summary["side"],probe)
    facts = {k:v for k,v in probe.items() if k not in ("image", "candidates")}
    if not facts.get("joint_windows"):
        rows = [json.loads(s) for s in (run/"steps.jsonl").read_text().splitlines()]
        logged = [r for r in rows[-6:] if "measured" in r and "command" in r]
        if logged:
            facts.update(joint_source="試行に保存した関節実測・指令",
                         joint_windows=[joint_evidence(logged, summary["side"])])
    facts.update(mode="MuJoCo", target=summary["target"], side=summary["side"], stop_reason=summary["status"],
                 predictions=summary["predictions"], peak_input_mask_px=observed["peak_mask_px"], last_input_mask_px=[s["mask_px"] for s in observed["last_observations"]])
    if observed["refinement"]:
        facts["refinement"] = observed["refinement"].copy()
        ik = summary.get("ik_settings")
        if ik is None and probe.get("joint_source","").startswith("旧試行を同条件で再現"):
            ik = json.loads((PROJECT/"library/profiles/sadocomplete.json").read_bytes())["ik"]
            facts["refinement"]["ik_source"] = "保存した掌時系列を再現したIK設定"
        if ik:
            facts["refinement"].update(ik_position_tolerance_mm=ik["position_tolerance_m"]*1000,
                                        ik_rotation_tolerance_deg=round(math.degrees(ik["rotation_tolerance_rad"]),3))
    photos = []
    if probe.get("image"):
        photos.append(probe["image"])
        facts["image_description"] = "元の動画。上からframesの順。各段の左は全景、右上は手首。frame_anglesが同じ時刻。"
    elif (run/"live.jpg").is_file():
        photos.append(base64.b64encode((run/"live.jpg").read_bytes()).decode())
        facts["image_description"] = "停止時の全景と手首"
    if (run/"camera-comparison.jpg").is_file():
        photos.append(base64.b64encode((run/"camera-comparison.jpg").read_bytes()).decode())
        facts["comparison_image"] = "教示時の比較画像。停止時の観測とは異なる。"
    job = json.dumps(dict(evidence=facts, images=photos, candidates=candidates))
    client = "import json,sys;from kata.motion_diagnosis import interpret;print(json.dumps(interpret(**json.load(sys.stdin))))"
    with gpu_slot(GPU_SLOT):
        reply = json.loads(_invoke(["exec", "-T", "task-understanding", "python", "-c", client], payload=job, timeout=380))
    return dict(reply, observed=observed, probe={"available": probe.get("available",False), "note":probe.get("note")})


class Diagnoses:
    def __init__(self, root):
        self.root = root.resolve()
        self.pending = {}
        self.lock = Lock()
        self.queue = Queue()

    def directory(self, run_id):
        if not isinstance(run_id, str) or not RUN_NAME.fullmatch(run_id):
            raise ValueError("試行IDが無効です。")
        run = (self.root / run_id).resolve()
        if run.parent != self.root or not (run / "summary.json").is_file():
            raise ValueError("完了した試行が見つかりません。")
        return run

    @staticmethod
    def compatible(saved):
        return saved.get("version") == VERSION and (not saved.get("observed",{}).get("predictions")
                    or "refinement" in saved.get("observed",{}))

    def request(self, run_id, *, enqueue=False, retry=False):
        run = self.directory(run_id)
        if json.loads((run / "summary.json").read_bytes())["status"] not in DIAGNOSABLE:
            raise ValueError("この試行は動作診断の対象外です。")
        with self.lock:
            if run_id in self.pending:
                return {"state": self.pending[run_id]}
            path = run / "qwen-diagnosis.json"
            if path.is_file():
                saved = json.loads(path.read_bytes())
                incomplete = saved["state"] == "failed" or not saved.get("probe", {}).get("available")
                if self.compatible(saved) and not (retry and incomplete):
                    return saved
            if enqueue:
                self.pending[run_id] = "queued"
                self.queue.put(run)
                return {"state": "queued"}
            return {"state":"idle"}

    def start_workers(self):
        Thread(target=self._work, name="qwen-diagnosis", daemon=True).start()
        Thread(target=self._watch, name="mujoco-results", daemon=True).start()

    def _watch(self):
        # A completed rollout leaves a marker even if the operator has closed the browser.
        while True:
            for marker in self.root.glob("*/qwen.request"):
                try:
                    state = self.request(marker.parent.name, enqueue=True)["state"]
                    if state in ("ready", "failed"):
                        marker.unlink(missing_ok=True)
                except (OSError, ValueError) as exc:
                    logging.warning("Could not read MuJoCo diagnosis request: %s", exc)
            sleep(2)

    def _work(self):
        while True:
            run = self.queue.get()
            try:
                with self.lock:
                    self.pending[run.name] = "analyzing"
                with (run / ".qwen.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    path = run / "qwen-diagnosis.json"
                    if path.is_file():
                        prior = json.loads(path.read_bytes())
                        if (self.compatible(prior) and prior.get("state") == "ready"
                                and prior.get("probe", {}).get("available")):
                            continue
                    try:
                        result = analyze(run)
                    except Exception as exc:
                        result = dict(state="failed", error=f"Qwenの診断を完了できませんでした。{exc}")
                    write_json(path, dict(result, version=VERSION, run_id=run.name))
            except (OSError, ValueError):
                logging.exception("Could not save MuJoCo diagnosis for %s", run.name)
            finally:
                with self.lock:
                    self.pending.pop(run.name, None)
                self.queue.task_done()

    def selection(self, run_id, option_id):
        result = self.request(run_id)
        if result["state"] != "ready":
            raise ValueError("この試行の診断が完了していません。")
        option = next((o for o in result["options"] if o["id"] == option_id), None)
        if option is None or option_id not in MOVES:
            raise ValueError("この試行に保存された修正案を選んでください。")
        return option, dict(source_run=run_id, option_id=option_id, label=option["label"],
                            model=result["model"], model_digest=result["digest"],
                            before={k:result["observed"][k] for k in ("status","predictions","predictions_with_overlap")})
