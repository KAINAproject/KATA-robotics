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


def main():
    config = json.loads(Path("/kata/library/profiles/sadocupyakan-v2.json").read_text())
    endpoint = "udp/127.0.0.1:17447?rel=0"
    config["zenoh"]["endpoint"] = endpoint
    net = {"mode":"router","listen":{"endpoints":[endpoint]},
           "scouting":{"multicast":{"enabled":False},"gossip":{"enabled":False}}}
    codec = Ros2CdrCodec()
    times, targets = [], []
    q = np.linspace(-.09,.09,38)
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
                job.update(io.handle("open", job))
                segment = dict(job, segment_id=str(uuid4()), label="loopback",
                               times=[0., 1.], commands=[q.tolist(),(q + .02).tolist()])
                io.handle("segment", segment)
                # The client makes no calls while the worker interpolates, publishes and then holds.
                time.sleep(1.15)
                ack = io.handle("state", segment)
                assert ack["done"] and ack["elapsed"] == 1., ack
                np.testing.assert_allclose(ack["command"], q + .02)
                io.handle("cancel", job)
                time.sleep(.06)
                count = len(times)
                time.sleep(.1)
                assert len(times) == count and count >= 51, count
                np.testing.assert_allclose(targets[0], q)
                np.testing.assert_allclose(targets[-1], q + .02)
                gaps = 1000*np.diff(times)
                assert 18 < np.median(gaps) < 22, gaps
                print(f"Robot I/O UDP/CDR loopback: {count} messages, median {np.median(gaps):.2f} ms, "
                      f"max {gaps.max():.2f} ms, 0 additional messages after stop")
        finally:
            io.close()
            done.set()
            sender.join()
            sub.undeclare()


if __name__ == "__main__":
    main()
