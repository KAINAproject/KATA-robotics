"""Exercise the live PC wire contract inside a container with --network none."""
import json
import time
from threading import Event

import numpy as np
import zenoh

from kata.detection import RunSignal
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.integrations.zenoh import KAINA_JOINT_STATE_NAMES, Ros2CdrZenohAdapter
from policies.reference_replay.execution import CommandStream


def main():
    with open("/kata/library/profiles/sadocupyakan-v2.json") as file:
        config = json.load(file)
    endpoint = "udp/127.0.0.1:17447?rel=0"
    net = {"mode":"router","listen":{"endpoints":[endpoint]},
           "scouting":{"multicast":{"enabled":False},"gossip":{"enabled":False}}}
    settings = {**config["zenoh"], "allow_command_publish":True, "endpoint":endpoint}
    codec = Ros2CdrCodec()
    command_count = 50
    received_all = Event()
    targets, arrival_times = [], []

    def on_command(sample):
        targets.append(codec.deserialize_command(sample.payload.to_bytes())["targets"])
        arrival_times.append(time.monotonic())
        if len(targets) == command_count:
            received_all.set()

    positions = np.linspace(-.09,.09,38).tolist()
    with zenoh.open(zenoh.Config.from_json5(json.dumps(net))) as pc:
        sub = pc.declare_subscriber(settings["policy_command_key"], on_command)
        transport = Ros2CdrZenohAdapter(settings, lambda _: None)
        try:
            transport.start()
            deadline = time.monotonic() + 6
            while not transport.latest_joint_state():
                if time.monotonic() > deadline:
                    raise TimeoutError("No joint feedback from simulated PC")
                data = codec.serialize_joint_state(KAINA_JOINT_STATE_NAMES, positions)
                pc.put(settings["joint_state_key"], data)
                time.sleep(.02)
            stop = RunSignal()
            stream = CommandStream(transport, config["execution"], stop)
            period = 1 / config["execution"]["command_hz"]
            origin = time.monotonic()
            for tick in range(command_count):
                due = origin + tick * period
                time.sleep(max(0., due - time.monotonic()))
                pc.put(settings["joint_state_key"], codec.serialize_joint_state(KAINA_JOINT_STATE_NAMES, positions))
                np.testing.assert_allclose(stream.send(np.array(positions), due), positions)
            assert received_all.wait(2), f"Only {len(targets)} commands received"
            stop.set()
            try:
                stream.send(np.array(positions), time.monotonic())
            except InterruptedError:
                pass
            else:
                raise AssertionError("Published after stop")
            time.sleep(2 * period)
            assert len(targets) == command_count
            np.testing.assert_allclose(targets, np.tile(positions, (command_count, 1)))
            gaps = np.diff(arrival_times) * 1000
            print(f"Zenoh UDP loopback: {command_count} commands, 38 axes, "
                  f"median interval {np.median(gaps):.2f} ms, max {gaps.max():.2f} ms, "
                  "zero additional commands after stop")
        finally:
            transport.close()
            sub.undeclare()


if __name__ == "__main__":
    main()
