"""Exercise the live wrist acquisition route with synthetic cameras and recorded-mode I/O."""
import fcntl
from shutil import copytree
import time
from uuid import uuid4

import numpy as np
from kata.detection import RunSignal, TargetNotDetected, wrist_target
from kata.modules import call, profile_path, read, run_dir
from kata.motion_client import RemoteWrist
from kata.trajectory import abort_motion
from policies.reference_replay.pinocchio_ik import TablePinocchioIK


def main():
    job = dict(run_id=str(uuid4()), mode="recorded", step=1, profile="sadocupyakan-v2",
               args={"side":"right"}, inputs={})
    root = run_dir(job)
    root.mkdir()
    copytree("/kata/library/profiles", root / "profiles")
    config = read(profile_path(job))
    with (root/"owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        q = [0.] * 38
        token = call("robot-io","open",dict(job,seed=q))["token"]
        call("robot-io", "segment", dict(job,token=token, segment_id=str(uuid4()),label="test-hold",
                                        times=[0.,3.],commands=[q,q]))
        stop = RunSignal(lambda: abort_motion(job))
        try:
            client = RemoteWrist(job, config)
            solver = TablePinocchioIK(np.eye(4), config["ik"])
            wrist_target(client, "right", solver, time.monotonic_ns(), stop, 2., 3)
        except TargetNotDetected as exc:
            assert exc.attempts == 3 and stop.failure is exc
            assert (root / "cancelled").exists()
            summary = read(root / "robot-io.json")
            assert summary["samples"] and not summary["robot_commands_sent"] and summary["fault"] is None, summary
            journal = root / "robot-io.jsonl"
            size = journal.stat().st_size
            time.sleep(.1)
            assert journal.stat().st_size == size
        else:
            raise AssertionError("An all-black live observation produced a target")
        finally:
            call("robot-io", "cancel", job)
    print("3 fresh synchronized black wrist/Gemini observations crossed perception, trajectory and wrist-dp; robot-io stopped")


if __name__ == "__main__":
    main()
