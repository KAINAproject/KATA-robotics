"""Run the live wrist skill on synthetic camera rings with recorded-mode robot I/O."""
from contextlib import closing
from dataclasses import asdict
import fcntl
from pathlib import Path
from shutil import copytree
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from kata.detection import TargetNotDetected
from kata.modules import call, read, run_dir, skill_once, write
from kata.trajectory import wrist_dp
from kata.trajectory.artifacts import digest, save_arrays
from policies.reference_replay.pick_place_phases import Phase
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.cupmovev3_umi_service import CupMoveUmiService
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF


def main():
    job = dict(run_id=str(uuid4()), mode="recorded", profile="sadocupyakan-v2", step=3,
               operation="correct-grasp", args={"side":"right"}, inputs={"io":1, "plan":1, "approach":2})
    root = run_dir(job)
    root.mkdir()
    copytree("/kata/library/profiles", root / "profiles")
    config = read(root / "profiles/sadocupyakan-v2.json")
    first, approach = root / "step-1", root / "step-2"
    first.mkdir()
    approach.mkdir()
    q = np.zeros(38)
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    poses = solver.forward(q)
    commands = np.tile(q, (24, 1))
    checksum = save_arrays(approach / "approach.npz", commands=commands, times=np.arange(24) / 10,
                           nominal=np.repeat(poses[None], 24, axis=0), taught_joints=commands)
    pick = Phase("right", "pick", 2, 8, 11, 16)
    write(approach / "handoff.json", dict(pick=asdict(pick), rejoin_by=18, end=23, plan_step=1, sha256=checksum,
                                         urdf_sha256=digest(V4_URDF), joint_contract_sha256=digest(MODEL_SOURCE)))
    bundle = Path("/reference") / Path(config["refinement"]["checkpoint"]).name
    with closing(CupMoveUmiService(bundle)) as model, (root / "owner.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        opened = call("robot-io", "open", dict(job, step=1, seed=q.tolist()))
        write(first / "io.json", opened)
        segment = dict(job, **opened, step=2, segment_id=str(uuid4()))
        call("robot-io", "segment", dict(segment, label="test-approach", times=[0.], commands=[q.tolist()]))
        while True:
            ack = call("robot-io", "state", dict(segment, wait=.2))
            if ack["done"]:
                break
        write(approach / "boundary.json", dict(frame=pick.handoff, sent_ns=ack["sent_ns"], command=ack["command"]))
        try:
            # Use the live correction branch with isolated, simulated transport and actual GPU inference.
            with patch.object(wrist_dp, "MODE", "live"):
                skill_once(wrist_dp.WristDP(model, bundle), job)
        except TargetNotDetected as exc:
            assert exc.attempts == 3 and exc.source == "手首DP（right）"
            failure = read(root / "step-3/failure.json")
            assert failure["code"] == "target_not_detected" and failure["attempts"] == 3
            assert (root / "cancelled").exists() and not (root / "step-3/correction.json").exists()
            summary = read(root / "robot-io.json")
            assert summary["samples"] and not summary["robot_commands_sent"] and summary["fault"] is None, summary
            journal = root / "robot-io.jsonl"
            size = journal.stat().st_size
            time.sleep(.1)
            assert journal.stat().st_size == size
        else:
            raise AssertionError("The wrist correction skill accepted all-black observations")
        finally:
            call("robot-io", "cancel", job)
    print("Wrist skill: 3 fresh synchronized black observations, actual GPU policy, typed failure, no carry or further I/O")


if __name__ == "__main__":
    main()
