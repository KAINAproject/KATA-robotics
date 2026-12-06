"""Operator commands for the running KATA Executor. Used by scripts/kata inside its container."""
import argparse
import json
from uuid import uuid4

from kata.http_client import request_json


API = "http://127.0.0.1:8080/api"


def operate(action, task):
    status = request_json("GET", f"{API}/status")
    mode, run = status["mode"], status["run"]
    if action != "status" and mode != "live":
        raise RuntimeError(f"Executorは{mode}モードです。先に make live を実行してください。")

    if action in ("start", "home"):
        run = request_json("POST", f"{API}/{action}", {"task": task, "request_id": str(uuid4())})
    elif action == "stop" and run["state"] == "running":
        run = request_json("POST", f"{API}/stop", {"run_id": run["run_id"]})

    fields = ("run_id", "mode", "task", "action", "state", "skill", "message", "error")
    return {"mode": mode, "run": {key: run[key] for key in fields if key in run}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "home", "stop", "status"))
    parser.add_argument("task")
    args = parser.parse_args()
    try:
        receipt = operate(args.action, args.task)
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
