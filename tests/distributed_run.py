"""Exercise the complete public Web path against the pre-split Jetson recorded baseline."""
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
from uuid import uuid4

GOLDEN = {
    "commands":"f7455b248d58c95a1731466a373acb0a76ffeb0b4b84760372a40b0fc01c4dac",
    "time_s":"de0a293f79366980b0e31b44beb0dad87993a8ee70e945fa0399b67c4a8878d5",
    "ee_root_poses":"2356b7432bceba844f09e9720be15b2d281d423ab67d8a83e6fdaa06f4f2ce3a",
    "reference_ee_root_poses":"b18928731cf12451a2a61dfcaaf711601eaa6c6133d1661336c71d546b37525f",
}


def verify(url, runs):
    def api(name, body=None):
        req = Request(url + "/api/" + name, data=json.dumps(body).encode() if body else None,
                      headers={"Content-Type":"application/json"})
        with urlopen(req, timeout=5) as response:
            return json.load(response)

    def wait(rid, valid, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            state = api("status")
            assert state["mode"] == "recorded"
            run = state["run"]
            assert run["run_id"] == rid, run
            if valid(run):
                return run
            if run["state"] in {"error","stopped","complete"}:
                raise AssertionError(run)
            time.sleep(.1)
        raise TimeoutError("Task did not reach the expected step")

    assert api("status")["mode"] == "recorded"
    rid = str(uuid4())
    start = {"request_id":rid,"task":"sadocupyakan-v2"}
    api("start", start)
    wait(rid, lambda run: run.get("skill") == "replay-anchored", 30)
    time.sleep(.2)
    api("stop", {"run_id":rid})
    stopped = wait(rid, lambda run: run["state"] == "stopped", 10)
    assert not stopped["io"]["robot_commands_sent"]
    journal = runs / rid / "robot-io.jsonl"
    size = journal.stat().st_size
    time.sleep(.15)
    assert journal.stat().st_size == size
    assert api("start", start)["state"] == "stopped"
    print("Web stop during motion: no further samples; repeated start ID stays stopped", flush=True)

    rid = str(uuid4())
    api("start", {"request_id":rid,"task":"sadocupyakan-v2"})
    run = wait(rid, lambda run: run["state"] == "complete", 150)
    results = run["results"]
    assert [r["service"] for r in results] == ["perception","trajectory","perception","trajectory","perception",
                                                "trajectory","trajectory","perception","trajectory","trajectory"]
    plan, right, kettle, observation, left = (results[i] for i in (1,5,6,7,8))
    assert plan["frames"] == 540 and plan["array_sha256"] == GOLDEN, plan
    assert [(r["first_frame"],r["last_frame"]) for r in (right,kettle,left)] == [(0,143),(143,328),(328,539)]
    assert observation["observed_ns"] > kettle["sent_ns"]
    for side, row in (("right",right),("left",left)):
        assert row["recorded_prediction"] == {"side":side,"position_difference_mm":0.,"rotation_difference_deg":0.}
    io = run["io"]
    assert io["samples"] >= 2500 and io["segments"] == 5 and not io["robot_commands_sent"] and io["fault"] is None, io
    print(f"Web dry-run {rid}: 10 skills, 540x38 samples identical to baseline, "
          f"both GPU results identical, frame 328 reacquired, {io['samples']} simulated ticks, 0 physical commands",
          flush=True)


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]))
