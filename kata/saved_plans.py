"""Durable, input-matched Qwen planning results shared by inference runs."""
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json

from .modules import read, write


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


@contextmanager
def plan_lock(path, stop):
    with path.open("a") as lock:
        while not stop.is_set():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stop.wait(.05)
            else:
                yield
                return
        raise InterruptedError("タスク計画の準備を停止しました")


def read_saved(path):
    try:
        doc = read(path)
        result = doc["result"]
        if (doc["schema"] == "kata-saved-plan-v1" and doc["key"] == path.stem
                and doc["sha256"] == fingerprint([path.stem, result])):
            return result
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    return None


def save_result(path, result):
    write(path, dict(schema="kata-saved-plan-v1", key=path.stem,
                     sha256=fingerprint([path.stem, result]), result=result))


def matching_results(store, identity, revision, provenance):
    """Return fingerprinted results with the same model input and teaching evidence."""
    for path in sorted(store.glob("*.json")):
        result = read_saved(path)
        if result is None or result.get("model_revision", revision) != revision:
            continue
        plan = result.get("plan")
        if (not isinstance(plan, dict) or plan.get("schema") != "kata-task-plan-v1"
                or plan.get("input_sha256") != identity):
            continue
        if all(plan.get(key) == value for key, value in provenance.items() if key != "visual_source"):
            yield result


def legacy_results(directory, task_id, identity, profiles, provenance):
    """Offer compatible completed runs made before the shared plan store existed."""
    if any((directory.parent/"plans"/task_id).glob("*.json")):
        return
    for path in directory.parent.glob("*/qwen-decision.json"):
        previous = path.parent
        if previous == directory:
            continue
        try:
            receipt = read(path)
            if "plan_result" in receipt or receipt["input_sha256"] != identity:
                continue
            if any(receipt.get(k) != v for k,v in provenance.items() if k != "visual_source"):
                continue
            state = read(previous/"state.json")
            if (state["run_id"], state["task"], state["state"]) != (previous.name, task_id, "complete"):
                continue
            if {p.stem:read(p) for p in (previous/"profiles").glob("*.json")} != profiles:
                continue
            plan = read(previous/"task-plan.json")
            if (plan["schema"] == "kata-task-plan-v1" and plan["task"] == task_id and plan["model"] == receipt["model"]
                    and plan["input_sha256"] == identity and plan["model_digest"] == receipt["model_digest"]):
                yield previous.name, receipt, plan
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            continue
