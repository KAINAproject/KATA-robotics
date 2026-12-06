"""Resolve a Qwen visual annotation for the exact recording, model and extraction code."""
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from .modules import read, write
from .task_plan import load_teaching
from .teaching_events import digest

ROOT = Path(__file__).resolve().parents[1]
INFER = ROOT / "scripts/infer-teaching-events"


def evidence_key(evidence, model_digest):
    files = [evidence/"observations.json", evidence/"hand-motion.csv", evidence/"palm-up.csv",
             INFER, ROOT/"kata/hand_events.py", ROOT/"kata/teaching_events.py"]
    vessels = evidence/"vessel-positions.json"
    if vessels.is_file():
        files.append(vessels)
    return sha256(json.dumps([model_digest, *(digest(f) for f in files)]).encode()).hexdigest()


def run_stage(command, stop, log):
    if stop.is_set():
        raise InterruptedError("教示の理解を停止しました")
    with log.open("a") as output:
        process = subprocess.Popen([sys.executable, *command], stdout=output, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if stop.wait(.15):
                    raise InterruptedError("教示の理解を停止しました")
            if process.returncode:
                raise RuntimeError(f"教示の解析に失敗しました。{log.name}: " + log.read_text()[-600:])
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def teaching_evidence(task, profile, bundle, stop):
    spec = task["teaching_events"]
    evidence = bundle / spec["evidence"]
    if Path(spec["evidence"]).name != spec["evidence"]:
        raise ValueError("Invalid teaching evidence directory")
    data = read(evidence/"observations.json")
    expected = profile["reference"]
    if (data["source"],data["episode"],data["recording_manifest_sha256"]) != (
            expected["session"],expected["episode"],expected["recording_manifest_sha256"]):
        raise ValueError("Visual evidence belongs to another teaching")
    for name, expected_hash in data["view_sha256"].items():
        if stop.is_set():
            raise InterruptedError("教示の理解を停止しました")
        if name != Path(name).name or digest(evidence/"views"/name) != expected_hash:
            raise ValueError(f"Image differs from the teaching manifest: {name}")
    return evidence


def resolve_teaching(task, profile, library, bundle, cache, tag, stop, *, evidence=None):
    spec = task["teaching_events"]
    if evidence is None:
        evidence = teaching_evidence(task, profile, bundle, stop)
    key = evidence_key(evidence, tag["digest"])
    seed = spec.get("verified", {})
    if seed.get("evidence_key") == key:
        if Path(seed["file"]).name != seed["file"]:
            raise ValueError("Invalid verified annotation filename")
        source = library/"annotations"/seed["file"]
        if source.is_file() and digest(source) == seed["sha256"]:
            return load_teaching(source, profile, bundle), dict(visual_source="verified", evidence_key=key,
                                                              annotation_sha256=seed["sha256"])
    # The same visual answers can be indexed against an updated reference or skill catalogue.
    index_key = sha256(json.dumps([profile,digest(library/"skills.json")],sort_keys=True).encode()).hexdigest()
    out = cache / key
    out.mkdir(exist_ok=True, parents=True)
    with (out/".lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if stop.wait(.1):
                    raise InterruptedError("教示の理解を停止しました")
        source, receipt = out/f"events-{index_key}.json", out/f"receipt-{index_key}.json"
        if source.exists() and receipt.exists() and digest(source) == read(receipt)["sha256"]:
            return load_teaching(source, profile, bundle), dict(visual_source="cache", evidence_key=key,
                                                                annotation_sha256=digest(source))
        log = out/"inference.log"
        for mode in ("holds","tilts"):
            context = ["--hold-events", str(out/"holds/qwen.raw.json")] if mode == "tilts" else []
            run_stage([str(INFER), str(evidence), str(out/mode), "--mode",mode, *context,
                       "--model",tag["name"],"--endpoint","http://qwen-model:11434"], stop, log)
        run_stage(["-m","kata.teaching_events",str(out/"holds/qwen.raw.json"),str(evidence),str(bundle),
                   str(source),"--author",tag["name"],"--library",str(library),"--profile",task["profile"],
                   "--tilt-review",str(out/"tilts/qwen.raw.json")], stop, log)
        annotation = load_teaching(source, profile, bundle)
        checksum = digest(source)
        write(receipt, dict(sha256=checksum))
        return annotation, dict(visual_source="inferred", evidence_key=key, annotation_sha256=checksum)
