"""Exercise the complete public Web path against the pre-split Jetson recorded baseline."""
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np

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
    wait(rid, lambda run: run.get("skill") == "correct-cup-wrist-dp", 45)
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
    check_replay(run, runs / rid)


def check_replay(run, directory):
    results = run["results"]
    ik, dp, vision = "trajectory/reference-ik", "trajectory/wrist-dp", "perception"
    expected = [vision, ik, vision, ik, vision, ik, dp, ik, ik, vision, ik, dp, ik, ik]
    assert [row["service"] for row in results] == expected
    for index, service in enumerate(expected, 1):
        request = json.loads((directory / f"step-{index}" / "request.json").read_text())
        assert request["service"] == service, (index, request)
    plan = results[1]
    assert plan["frames"] == 540 and plan["array_sha256"] == GOLDEN, plan
    assert results[9]["observed_ns"] > results[8]["sent_ns"]
    for side, row in (("right", results[6]), ("left", results[11])):
        assert row["recorded_prediction"] == {"side":side, "position_difference_mm":0., "rotation_difference_deg":0.}
    io = run["io"]
    assert io["samples"] >= 2500 and io["segments"] == 9 and not io["robot_commands_sent"] and io["fault"] is None, io
    journal = [json.loads(line) for line in (directory / "robot-io.jsonl").read_text().splitlines()]
    assert len(journal) == io["samples"]
    phases = [(5, "right_approach", 0, 42), (6, "right_wrist_dp", 42, 48), (7, "right_carry_place", 48, 143),
              (8, "kettle_reference", 143, 328), (10, "left_approach", 328, 367),
              (11, "left_wrist_dp", 367, 373), (12, "left_carry_place", 373, 539)]
    with np.load(directory / "step-2/plan/trajectory.npz", allow_pickle=False) as data:
        commands, times = data["commands"], data["time_s"]
    for index, label, first, last in phases:
        assert (results[index]["first_frame"], results[index]["last_frame"]) == (first, last)
        actual = np.array([row["command"] for row in journal if row["phase"] == label])
        relative = times[first:last + 1] - times[first]
        ticks = np.arange(len(actual), dtype=float) / io["command_hz"]
        expected_q = np.column_stack([np.interp(ticks, relative, joint) for joint in commands[first:last + 1].T])
        np.testing.assert_array_equal(actual[0], commands[first])
        np.testing.assert_array_equal(actual[-1], commands[last])
        np.testing.assert_allclose(actual, expected_q, rtol=0, atol=1e-5)
    print(f"Web dry-run {run['run_id']}: 14 direct skills, 540x38 samples identical to baseline, both GPU predictions "
          f"identical, all seven motion intervals verified at 50 Hz, {io['samples']} simulated ticks, 0 physical commands",
          flush=True)


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]))
