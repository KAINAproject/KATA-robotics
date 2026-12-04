"""The live carry must consume the preceding wrist skill's corrected arm and held fingers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from kata import modules
from kata.trajectory import reference_ik
from kata.trajectory.artifacts import digest, save_arrays
from policies.reference_replay.pick_place_phases import FINGER_JOINTS
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF


class TrajectoryHandoffTests(TestCase):
    def test_plan_consumes_observation_value_from_executor_without_a_scene_file(self):
        observation = dict(coordinate_frame="base", anchors={"right_cup":np.eye(4).tolist()})
        job = {"inputs":{"initial":observation}}
        record, anchors = reference_ik.scene(job, "initial", "base")
        self.assertIs(record, observation)
        np.testing.assert_array_equal(anchors["right_cup"], np.eye(4))
        with self.assertRaisesRegex(ValueError, "coordinate frames"):
            reference_ik.scene(job, "initial", "wrist")

    def test_carry_resumes_from_wrist_command_and_blends_fingers_back_to_reference(self):
        job = dict(run_id=str(uuid4()), step=4, mode="live", args={"side":"right"},
                   inputs={"plan":1, "approach":2, "correction":3})
        config = {"execution":{"rate":1., "max_speed_rad_s":None, "settle_seconds":1.}}
        joints = np.broadcast_to((np.arange(24) * .01)[:, None], (24,38)).copy()
        corrected = joints[8:11].copy()
        corrected[:, 0] += .15
        last_wrist_command = corrected[0].copy()
        last_wrist_command[FINGER_JOINTS] = joints[3, FINGER_JOINTS]

        with TemporaryDirectory() as tmp, patch.object(modules, "RUNS", Path(tmp)), \
             patch.object(modules, "MODE", "live"), patch.object(reference_ik, "MODE", "live"):
            root = modules.run_dir(job)
            approach, wrist, carry = (root / f"step-{i}" for i in (2,3,4))
            for path in (approach, wrist, carry):
                path.mkdir(parents=True)
            checksum = save_arrays(approach / "approach.npz", commands=joints, times=np.arange(24)/10)
            modules.write(approach / "handoff.json", dict(pick=dict(side="right", handoff=3, commit=8, hold_until=12),
                          plan_step=1, end=21, rejoin_by=17, sha256=checksum, urdf_sha256=digest(V4_URDF),
                          joint_contract_sha256=digest(MODEL_SOURCE)))
            checksum = save_arrays(wrist / "correction.npz", commands=corrected)
            modules.write(wrist / "correction.json", dict(side="right", approach_step=2, sha256=checksum))
            job["inputs"]["correction_receipt"] = dict(frame=8, sent_ns=500, command=last_wrist_command.tolist())
            motion = Mock(last_receipt=dict(sent_ns=800, command=joints[21].tolist()))
            with patch.object(reference_ik.RemoteMotion, "for_skill", return_value=motion):
                reference_ik.carry(job, config, None)
                label, sent, _ = motion.segment.call_args.args
                self.assertEqual(label, "right_carry_place")
                np.testing.assert_array_equal(sent[0], last_wrist_command)
                np.testing.assert_array_equal(sent[:3, 0], corrected[:, 0])
                self.assertTrue(np.all(sent[1, FINGER_JOINTS] > joints[3, FINGER_JOINTS]))
                self.assertTrue(np.all(sent[1, FINGER_JOINTS] < joints[9, FINGER_JOINTS]))
                np.testing.assert_array_equal(sent[4:], joints[12:22])
                # A receipt from the other handoff must never be played as this continuation.
                job["inputs"]["correction_receipt"]["command"] = joints[8].tolist()
                with self.assertRaisesRegex(ValueError, "last wrist command"):
                    reference_ik.carry(job, config, None)
                self.assertEqual(motion.segment.call_count, 1)
