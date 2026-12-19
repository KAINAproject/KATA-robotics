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


def verify(url, runs, failure=None):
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
                raise AssertionError((run["state"], run.get("skill"), run.get("message"), run.get("error")))
            time.sleep(.1)
        raise TimeoutError("Task did not reach the expected step")

    def start_with_plan(body):
        api("start", body)
        run = wait(body["request_id"], lambda r:r.get("understanding", {}).get("state") == "ready", 600)
        assert run["understanding"]["model"].startswith("qwen4")

    assert api("status")["mode"] == "recorded"
    if failure:
        rid = str(uuid4())
        table = failure == "empty_table"
        start_with_plan({"request_id":rid, "task":"test-empty-table" if table else "test-empty-wrist"})
        run = wait(rid, lambda run: run["state"] == "error", 90)
        directory = runs / rid
        if table:
            assert run["skill"] == "observe-anchor" and not run["results"]
            assert run["error"] == {"code":"target_not_detected", "source":"D435", "attempts":3}
            assert run["io"]["samples"] == 0 and not run["io"]["robot_commands_sent"]
            assert not (directory / "io-session").exists() and not (directory / "step-2").exists()
            print("Executor D435 failure: 3 fresh frames, no plan or motion session", flush=True)
            return
        assert run["skill"] == "correct-cup-wrist-dp" and len(run["results"]) == 6
        assert run["error"]["code"] == failure, run["error"]
        assert not (directory / "step-8").exists()
        assert not run["io"]["robot_commands_sent"] and run["io"]["fault"] is None
        events = [json.loads(line) for line in (directory / "skill-calls.jsonl").read_text().splitlines()]
        assert any(e["skill"] == "stop-motion" and e["event"] == "return" for e in events)
        if failure == "target_not_detected":
            assert run["error"]["attempts"] == 3 and run["error"]["source"] == "茶碗（右手首）"
            assert any(e["skill"] == "observe-grasp-wrist" and e["event"] == "error" for e in events)
        log = directory / "robot-io.jsonl"
        size = log.stat().st_size
        time.sleep(.15)
        assert log.stat().st_size == size
        print(f"Executor wrist failure: {failure}; simulated I/O stopped, no carry", flush=True)
        return

    rid = str(uuid4())
    start = {"request_id":rid,"task":"sadocupyakan-v2"}
    start_with_plan(start)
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
    api("home", {"request_id":rid, "task":"sadocupyakan-v2"})
    home = wait(rid, lambda run: run["state"] == "complete", 45)
    assert len(home["results"]) == 1 and home["results"][0]["phase"] == "manual"
    assert home["io"]["segments"] == 1 and not home["io"]["robot_commands_sent"]
    print("Web home: Executor completed a single simulated home segment", flush=True)

    rid = str(uuid4())
    start_with_plan({"request_id":rid,"task":"sadocupyakan-v2"})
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
    inputs = lambda step: json.loads((directory / f"step-{step}/request.json").read_text())["inputs"]
    for index, key, consumer in ((0,"initial",2), (2,"verified",4), (4,"verified",6), (9,"handover",11)):
        scene = results[index]["outputs"][key]
        assert scene == inputs(consumer)[key]
        assert scene["coordinate_frame"] and scene["frame"]["monotonic_ns"] == results[index]["observed_ns"]
        assert len(scene["anchors"]["table"]) == 4 and scene["quality"]
    assert inputs(10)["boundary_receipt"]["sent_ns"] == results[8]["sent_ns"]
    trace = [json.loads(line) for line in (directory / "skill-calls.jsonl").read_text().splitlines()]
    calls = {e["id"]:e for e in trace if e["event"] == "call"}
    assert {e["id"] for e in trace if e["event"] == "return"} == calls.keys()
    assert all(e["event"] != "error" for e in trace)
    assert all(e["parent"] is None or e["parent"] in calls for e in calls.values())
    assert sum(e["skill"] == "play-motion" for e in calls.values()) == 9
    observations = [e for e in calls.values() if e["skill"] == "observe-recorded-wrist"]
    assert len(observations) == 2 and all(calls[e["parent"]]["skill"] == "correct-cup-wrist-dp" for e in observations)
    plan = results[1]
    assert plan["frames"] == 540 and plan["array_sha256"] == GOLDEN, plan
    assert results[9]["observed_ns"] > results[8]["sent_ns"]
    # Saved Hub checkpoints evaluated with the eager model on the two recorded wrist pairs.
    expected_paths = json.loads((Path(__file__).parent / "fixtures/sadocupyakan-cup-path.json").read_bytes())
    profile = json.loads((directory / "profiles/sadocupyakan-v2.json").read_bytes())
    for side, row in (("right", results[6]), ("left", results[11])):
        if profile.get("cup_pick", {}).get("waypoint_selection") not in ("first", "first_unreached"):
            assert row["recorded_prediction"] == {"side":side, "position_difference_mm":0., "rotation_difference_deg":0.}
            continue
        spec = profile["grasps"][side + "-cup"]
        assert row["horizon"] == spec["horizon"] == 10 and row["checkpoint_sha256"] == spec["checkpoint_sha256"]
        assert row["recorded_prediction"]["side"] == side
        path = np.asarray(row["recorded_prediction"]["palm_local_path"])
        assert path.shape == (10, 6)
        np.testing.assert_allclose(path[:, :3], np.asarray(expected_paths[side])[:, :3], rtol=0, atol=.0001)
        np.testing.assert_allclose(path[:, 3:], np.asarray(expected_paths[side])[:, 3:], rtol=0, atol=.002)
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
          f"verified, all seven motion intervals verified at 50 Hz, {io['samples']} simulated ticks, 0 physical commands",
          flush=True)


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:])
