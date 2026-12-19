"""The real robot-io segment worker against a UDP/CDR PC inside --network none."""
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import zenoh

from kata.robot_io import RobotIO
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.integrations.zenoh import KAINA_JOINT_STATE_NAMES
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES


def main():
    config = json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_text())
    endpoint = "udp/127.0.0.1:17447?rel=0"
    config["zenoh"]["endpoint"] = endpoint
    net = {"mode":"router","listen":{"endpoints":[endpoint]},
           "scouting":{"multicast":{"enabled":False},"gossip":{"enabled":False}}}
    codec = Ros2CdrCodec()
    times, targets = [], []
    q = np.linspace(-.09,.09,38)
    target = q.copy()
    target[KAINA_COMMAND_NAMES.index("right_elbow")] += .6
    def received(sample):
        targets.append(codec.deserialize_command(sample.payload.to_bytes())["targets"])
        times.append(time.monotonic())
    with TemporaryDirectory() as directory, zenoh.open(zenoh.Config.from_json5(json.dumps(net))) as pc:
        base = Path(directory)
        profile = base / "profile.json"
        profile.write_text(json.dumps(config))
        rid = str(uuid4())
        (base / rid).mkdir()
        sub = pc.declare_subscriber(config["zenoh"]["policy_command_key"], received)
        done = Event()
        def send_feedback():
            while not done.wait(.012):
                feedback = codec.serialize_joint_state(KAINA_JOINT_STATE_NAMES, q.tolist())
                pc.put(config["zenoh"]["joint_state_key"], feedback)
        sender = Thread(target=send_feedback)
        sender.start()
        io = RobotIO()
        try:
            with (base/rid/"owner.lock").open("a") as owner, patch("kata.modules.RUNS",base), \
                 patch("kata.robot_io.profile_path",return_value=profile):
                fcntl.flock(owner,fcntl.LOCK_EX)
                job = dict(run_id=rid, mode="live", step=1, profile="test", seed=q.tolist())
                measured = io.handle("inspect-joints", dict(job, args=dict(history=True)))
                np.testing.assert_allclose(measured["joints"], q)
                assert measured["history"][-1][0] - measured["history"][0][0] >= 250_000_000
                assert not targets and io.session is None and not (base/rid/"io-session").exists()
                job.update(io.handle("open", job))
                segment = dict(job, segment_id=str(uuid4()), label="loopback",
                               times=[0., 1.], commands=[q.tolist(),target.tolist()])
                io.handle("segment", segment)
                # The client makes no calls while the worker interpolates, publishes and then holds.
                time.sleep(1.15)
                ack = io.handle("state", segment)
                assert ack["done"] and ack["elapsed"] == 1., ack
                np.testing.assert_allclose(ack["command"], target)
                summary = io.handle("cancel", job)
                time.sleep(.06)
                count = len(times)
                time.sleep(.1)
                assert len(times) == count and count >= 100, count
                np.testing.assert_allclose(targets[0], q)
                np.testing.assert_allclose(targets[-1], target)
                changes = np.count_nonzero(np.any(np.abs(np.diff(targets, axis=0)) > 1e-6, axis=1))
                assert 47 <= changes <= 50, changes
                gaps = 1000*np.diff(times)
                assert 8 < np.median(gaps) < 12, gaps
                assert summary["command_hz"] == 50 and summary["publish_hz"] == 100, summary
                rows = [json.loads(line) for line in (base/rid/"robot-io.jsonl").read_text().splitlines()]
                assert len(rows) == summary["samples"]
                repeats = [index for index, row in enumerate(rows) if row["phase"] == "repeat"]
                assert len(repeats) >= 45
                for index in repeats:
                    assert rows[index]["command"] == rows[index - 1]["command"]
                print(f"Robot I/O UDP/CDR loopback: {count} messages, median {np.median(gaps):.2f} ms, "
                      f"max {gaps.max():.2f} ms, 0 additional messages after stop")
        finally:
            io.close()
            done.set()
            sender.join()
            sub.undeclare()


if __name__ == "__main__":
    main()
