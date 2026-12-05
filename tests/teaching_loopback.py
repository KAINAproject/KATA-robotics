"""Capture camera rings and real ROS CDR on a loopback Zenoh router in --network none."""
import fcntl
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from unittest.mock import patch
from uuid import uuid4

import zenoh
from rosbags.rosbag2 import Reader
from kaina_policy.integrations.ros2_cdr import KAINA_JOINT_STATE_NAMES, Ros2CdrCodec
from kata.detection import RunSignal
from kata.modules import read
from kata.robot_io import RobotIO
from kata.skill_dialog import SkillJob
from kata.teaching_capture import record, REQUIRED


def main():
    endpoint = "udp/127.0.0.1:17448?rel=0"
    profile = read(Path("/kata/library/profiles/sadocupyakan-v2.json"))
    profile["zenoh"]["endpoint"] = endpoint
    net = {"mode":"router","listen":{"endpoints":[endpoint]},
           "scouting":{"multicast":{"enabled":False},"gossip":{"enabled":False}}}
    rid, codec, finished = str(uuid4()), Ros2CdrCodec(), Event()
    commands, calls = [], []
    io = RobotIO()
    with TemporaryDirectory() as base, zenoh.open(zenoh.Config.from_json5(json.dumps(net))) as pc:
        directory = Path(base) / rid
        (directory/"profiles").mkdir(parents=True)
        (directory/"profiles/test.json").write_text(json.dumps(profile))
        cmd = pc.declare_subscriber(profile["zenoh"]["policy_command_key"],lambda s:commands.append(s.payload.to_bytes()))
        q = [i/100 for i in range(38)]
        def publish():
            while not finished.wait(.012):
                pc.put(profile["zenoh"]["joint_state_key"],codec.serialize_joint_state(KAINA_JOINT_STATE_NAMES,q))
                p = directory/"teaching-progress.json"
                if p.exists() and read(p)["counts"].get("/joint_states",0) >= 45:
                    (directory/"teaching-stop").touch()
        worker = Thread(target=publish)
        worker.start()
        try:
            job = dict(run_id=rid, mode="live", profile="test", step=1,args={})
            def ask(name, **args):
                calls.append(name)
                verb = name.split("-",1)[0]
                return io.handle("teaching-"+verb, dict(job,args=args))
            with (directory/"owner.lock").open("a") as owner, patch("kata.modules.RUNS",Path(base)):
                fcntl.flock(owner,fcntl.LOCK_EX)
                result = record(SkillJob(job,ask),RunSignal())
            counts = Counter()
            with Reader(directory/"teaching") as bag:
                for c,ts,raw in bag.messages():
                    counts[c.topic] += 1
                    if counts[c.topic] != 1:
                        continue
                    msg = codec.typestore.deserialize_cdr(raw,c.msgtype)
                    if c.topic == "/joint_states":
                        assert list(msg.position) == q and len(msg.name) == 38
                    elif c.topic.endswith("depth") or c.topic.endswith("image_raw"):
                        assert msg.encoding == "16UC1" and len(msg.data) == msg.step*msg.height
                    elif "metadata" in c.topic:
                        assert json.loads(msg.data)["monotonic_ns"] > 0
                    else:
                        assert msg.format == "jpeg" and bytes(msg.data[:2]) == b"\xff\xd8"
            assert REQUIRED <= counts.keys() and dict(counts) == result["counts"], counts
            assert calls[0]=="open-teaching-feedback" and calls[-1]=="close-teaching-feedback",calls
            assert not commands and io.session is None and not io.teaching.subscriptions
            print("Teaching loopback",dict(counts),"physical/motion command messages",len(commands),flush=True)
        finally:
            finished.set(); worker.join(); cmd.undeclare(); io.close()


if __name__ == "__main__":
    main()
