"""Dispatch each standalone approach through recorded perception, wrist DP and Robot I/O."""
import json
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from kata.dispatch import SkillDispatcher
from kata.modules import MODE, RUNS
from kata.tasks import TaskRunner


def check():
    if MODE != "recorded":
        raise RuntimeError("This integration test requires the recorded Compose project")
    library = Path("/kata/library")
    catalog = json.loads((library / "references/pickup-approaches.json").read_bytes())
    runner = TaskRunner(library, RUNS, MODE, SkillDispatcher(library))
    try:
        for name in catalog:
            task = f"approach-{name}-dp"
            run_id = str(uuid4())
            runner.start(task, "start", run_id)
            deadline = monotonic() + 120
            while runner.status()["run"]["state"] == "running" and monotonic() < deadline:
                sleep(.2)
            state = runner.status()["run"]
            assert state["state"] == "complete", (run_id, state.get("error"), state["message"])
            model = json.loads((library / "references" / f"pickup-{name}.json").read_bytes())
            result, = state["results"]
            assert result["target"] == name and result["checkpoint_sha256"] == model["checkpoint_sha256"]
            check = result["termination"]
            assert check["stationary"] and check["observed_ns"] > check["sent_ns"]
            if check["tracking_error_m"] > model["tracking_tolerance_m"]:
                assert check["warning"]
            assert state["io"]["segments"] >= 1 and state["io"]["robot_commands_sent"] is False
            log = (RUNS / run_id / "skill-calls.jsonl").read_text().splitlines()
            calls = {(row["skill"], row["event"]) for row in map(json.loads, log)}
            for child in (task, "observe-pickup-depth", "observe-pickup-wrist", "read-joints", "begin-motion", "read-motion"):
                assert {(child, "call"), (child, "return")} <= calls
            print(task, run_id, result["predictions"], "prediction(s), confirmed IO receipt", flush=True)
    finally:
        runner.close()


if __name__ == "__main__":
    check()
