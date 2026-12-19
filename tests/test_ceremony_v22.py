import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES

from kata import taught
from kata.detection import ObservationUnavailable
from kata.grasp_geometry import grasp_window
from kata.skill_dialog import SkillJob
from kata.tasks import TaskCatalog
from kata.trajectory import artifacts, bowl_placement, kensui_pour, kettle_carry, startup_search, taught_replay


class Ceremony22Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = TaskCatalog(Path("/kata/library"))
        cls.config = cls.catalog.profile_config("sadocompletev2.2", "sadocomplete")
        recording = taught.trajectory(cls.config)
        cls.commands, cls.times = recording["commands"], recording["time_s"]
        cls.source = cls.config["recorded_sections"][0]
        cls.solver = taught_replay.TablePinocchioIK(np.eye(4), cls.config["ik"])
        cls.palms = np.stack([cls.solver.forward(q) for q in cls.commands])

    def setUp(self):
        self.phases = []
        self.clock = 100
        self.motion = Mock()
        self.motion.segment.side_effect = self.play
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.enterContext(patch.object(taught_replay, "step_dir", return_value=Path(self.tmp.name)))
        self.enterContext(patch.object(artifacts, "step_dir", return_value=Path(self.tmp.name)))
        self.enterContext(patch.object(taught_replay, "load", return_value=({}, self.commands, self.times, self.palms)))
        self.enterContext(patch.object(taught_replay.RemoteMotion, "for_skill", return_value=self.motion))
        self.enterContext(patch.object(bowl_placement, "fresh_feedback", side_effect=self.feedback))
        self.enterContext(patch.object(kettle_carry, "fresh_feedback", side_effect=self.feedback))
        self.enterContext(patch("kata.trajectory.kettle_return.fresh_feedback", side_effect=self.feedback))
        self.stuck = False
        self.stale = False
        self.shift = np.zeros(3)
        self.measure = lambda joints: joints

    def play(self, label, rows, times, **kwargs):
        self.phases.append((label, rows.copy()))
        self.clock += 10**9
        self.motion.last_receipt = dict(command=rows[-1].tolist(), sent_ns=self.clock)

    def feedback(self, motion, settings, *, after=None, **kwargs):
        q = np.array(motion.last_receipt["command"])
        if self.stuck:
            q = self.commands[1550]
        for i in range(1, 20):
            yield self.measure(q), max(after or 0, motion.last_receipt["sent_ns"]) + i*20_000_000

    def anchor(self, skill, **args):
        if skill == "assess-task-readiness":
            self.assertEqual(args["recheck_id"], "K01")
            return dict(decision="human_check")
        if skill == "observe-grasp-kensui":
            self.assertEqual(args, dict(after_ns=self.clock, purpose="pour"))
            xyz = taught.kensui_pour_reference(self.config, self.source)
            name, landmark, side = "kensui", "rim_center", "left"
        else:
            self.assertEqual((skill, args), ("observe-grasp-utensil", {"target": "chasen"}))
            window = grasp_window(self.config, "chasen")
            xyz = window["reference_object_xyz_m"]
            name, landmark, side = "chasen", "whisk_upper_center", "right"
        return dict(target=name, landmark=landmark, side=side, frame=self.config["ee_frame"], camera="d435",
                    run_id="test", source="fixed_depth", session_id="test", xyz_m=(xyz+self.shift).tolist(),
                    monotonic_ns=self.clock + int(not self.stale), sequence=1)

    def run_section(self, first, last, *, inputs=None, **args):
        inputs = dict(io={"ready": True}, last_motion_receipt=dict(frame=first, sent_ns=self.clock,
                      command=self.commands[first].tolist()), **(inputs or {}))
        job = SkillJob(dict(run_id="test", mode="live", step=1, inputs=inputs,
                            args=dict(first_frame=first, last_frame=last, **args)), self.anchor)
        return taught_replay.replay(job, self.config, None)

    def caddy_observation(self, skill, **args):
        self.assertEqual((skill, args), ("observe-grasp-caddy", {"after_ns": self.clock}))
        rule = taught.caddy_reference(self.config)
        return dict(target="caddy", landmark="lid_center", side="right", frame=self.config["ee_frame"],
                    camera="d435", run_id="test", source="fixed_depth", session_id="camera", sequence=2,
                    monotonic_ns=self.clock+1, xyz_m=(rule["lid_xyz_m"] + self.shift).tolist())

    def test_caddy_replays_measured_arm_relative_to_lid_through_closure(self):
        rule = taught.caddy_reference(self.config)
        source = self.config["caddy_arm_reference"]
        recording = taught.asset({"reference": source}, "trajectory.npz")
        first, contact, carry = (rule[k] for k in ("approach_frame", "grasp_frame", "carry_frame"))
        self.assertEqual(recording["joint_ns"][contact-first], rule["grasp_joint_state_ns"])
        taught_poses = np.stack([self.solver.forward(q)[0] for q in recording["commands"]])
        lid = np.asarray(rule["lid_xyz_m"])
        np.testing.assert_allclose(taught_poses[contact-first, :3, 3] - lid, rule["palm_from_lid_m"], atol=1e-9)
        self.shift = np.array([-.0519, .0122, .035])
        xy_shift = np.r_[self.shift[:2], 0.]
        with patch.object(self, "anchor", side_effect=self.caddy_observation):
            result = self.run_section(first, carry)
        outputs = result["outputs"]
        fixed = outputs["fixed_caddy"]
        np.testing.assert_allclose(fixed["measured_xyz_m"], lid+self.shift)
        np.testing.assert_allclose(fixed["xyz_m"], lid+xy_shift)
        self.assertEqual(fixed["height_source"], "teaching")
        approach, near, close = (rows for _, rows in self.phases)
        np.testing.assert_array_equal(near[0], approach[-1])
        np.testing.assert_array_equal(close[0], near[-1])
        played = np.vstack([approach, near[1:], close[1:]])
        np.testing.assert_array_equal(played[:, 7:], self.commands[first:carry+1, 7:])
        blend = source["blend_in_frames"]
        actual = np.stack([self.solver.forward(q)[0] for q in played[blend:]])
        expected = taught_poses[blend:carry-first+1]
        errors = np.linalg.norm(actual[:, :3, 3] - expected[:, :3, 3] - xy_shift, axis=1)
        self.assertLessEqual(errors.max(), self.config["ik"]["position_tolerance_m"])
        angles = Rotation.from_matrix(actual[:, :3, :3] @ expected[:, :3, :3].transpose(0, 2, 1)).magnitude()
        self.assertLessEqual(angles.max(), self.config["ik"]["rotation_tolerance_rad"])
        entry_check, grip_check = result["caddy_checks"]
        self.assertLess(entry_check["frame"], contact)
        self.assertEqual(grip_check["frame"], contact)
        for check in (entry_check, grip_check):
            self.assertGreaterEqual(check["dwell_ns"], 200_000_000)
            self.assertLessEqual(check["position_error_m"], rule["tracking_tolerance_m"])
        np.testing.assert_allclose(grip_check["reference_ee_from_lid_m"], rule["palm_from_lid_m"])
        np.testing.assert_allclose(outputs["caddy_grasp_target_m"], rule["measured_palm_xyz_m"] + xy_shift)
        last = self.config["caddy_grasp"]["last_frame"]
        job = SkillJob(dict(run_id="test", mode="live", step=2, inputs=dict(outputs, io={"ready": True}),
                            args=dict(first_frame=carry, last_frame=last)), self.fail)
        taught_replay.replay(job, self.config, None)
        following = self.phases[-4][1]
        np.testing.assert_array_equal(following[0], close[-1])
        elapsed = self.times[carry:last+1] - self.times[carry]
        end = np.searchsorted(elapsed, 2.)
        lifted = np.stack([self.solver.forward(q)[0] for q in following[:end+1]])
        self.assertLess(np.linalg.norm(lifted[:, :2, 3] - lifted[0, :2, 3], axis=1).max(), .0003)
        self.assertAlmostEqual(lifted[-1, 2, 3] - lifted[0, 2, 3], .040, delta=.0003)
        rejoin = np.searchsorted(elapsed, 7.)
        carried = np.stack([self.solver.forward(q)[0, :3, 3] for q in following])
        np.testing.assert_allclose(carried[:, 0], carried[0, 0], atol=.0005)
        np.testing.assert_allclose(carried[end:rejoin+1, 2], carried[0, 2] + .040, atol=.0005)
        observed_y = outputs["fixed_caddy"]["xyz_m"][1]
        np.testing.assert_allclose(observed_y + carried[rejoin:, 1] - carried[0, 1], .050, atol=.0005)
        np.testing.assert_array_equal(self.phases[-1][1][-1], self.commands[last])

    def test_caddy_waits_for_measured_grasp_before_playing_finger_closure(self):
        rule = taught.caddy_reference(self.config)
        first, contact, carry = (rule[k] for k in ("approach_frame", "grasp_frame", "carry_frame"))
        self.measure = lambda q: q if len(self.phases) == 1 else self.commands[first]
        with patch.object(self, "anchor", side_effect=self.caddy_observation), self.assertLogs(level="WARNING"):
            result = self.run_section(first, carry)
        self.assertTrue(result["caddy_checks"][-1]["warning"])
        self.assertTrue(result["caddy_checks"][-1]["stationary"])
        self.assertGreater(len(self.phases), 2)
        np.testing.assert_array_equal(self.phases[1][1][-1, 7:], self.commands[contact, 7:])

    def test_natsume_catch_keeps_measured_grip_to_handoff_and_rebases_the_carry(self):
        self.config = self.catalog.profile_config("sadocompletev2.3", "sadocomplete")
        base = taught.base_trajectory(self.config)
        prepared = taught.with_recorded_sections(self.config, dict(base, commands=taught_replay.caddy_thumb_mpf(
            base["commands"], self.config)))
        self.commands, self.times = prepared["commands"], prepared["time_s"]
        self.palms = np.stack([self.solver.forward(q) for q in self.commands])
        taught_replay.load.return_value = ({}, self.commands, self.times, self.palms)
        rule = taught.caddy_reference(self.config)
        source = next(s for s in self.config["recorded_sections"] if s.get("caddy_pick"))
        raw = taught.asset({"reference": source}, "trajectory.npz")["commands"]
        first, contact, carry = (rule[k] for k in ("approach_frame", "grasp_frame", "carry_frame"))
        self.shift = np.array([-.029, .021, .003])
        with patch.object(self, "anchor", side_effect=self.caddy_observation):
            result = self.run_section(first, carry)
        outputs = result["outputs"]
        lid = np.array(rule["lid_xyz_m"])
        used = lid + np.r_[self.shift[:2], 0.]
        np.testing.assert_allclose(outputs["fixed_caddy"]["measured_xyz_m"], lid + self.shift)
        self.assertEqual(outputs["fixed_caddy"]["height_source"], "teaching")
        np.testing.assert_allclose(outputs["fixed_caddy"]["xyz_m"], used)
        grip = self.solver.forward(raw[source["caddy_closure"]["grip_sample"]])[0, :3, 3]
        np.testing.assert_allclose(outputs["caddy_grasp_target_m"], used + grip - lid)
        self.assertEqual(result["caddy_checks"][0]["position_tolerance_m"], .030)
        self.assertEqual(result["caddy_checks"][-1]["position_tolerance_m"], .010)
        self.assertEqual(result["caddy_checks"][-1]["frame"], contact)
        self.assertTrue(result["caddy_checks"][-1]["converged"])
        ticks, frames = [], []
        ceremony, native = np.asarray(source["frame_pairs"]).T
        for call in self.motion.segment.call_args_list:
            label, rows, stamps = call.args
            if label == "caddy_grasp_align":
                np.testing.assert_array_equal(rows[:, 7:19], np.tile(rows[0, 7:19], (len(rows), 1)))
                continue
            if label == "caddy_finger_closure":
                targets = np.asarray(call.kwargs["caddy_guard"]["targets_xyz_m"])
                for i, t in enumerate(stamps):
                    native_tick = round(t * source["fps"]) + rule["grasp_source_frame"]
                    if abs(native_tick - rule["grasp_source_frame"] - t * source["fps"]) < 1e-6:
                        np.testing.assert_allclose(targets[i], self.solver.forward(raw[native_tick])[0, :3, 3]+used-lid)
                self.assertEqual(call.kwargs["caddy_guard"]["tolerance_m"], .015)
                self.assertGreater(np.max(np.abs(rows[:, :7] - rows[0, :7])), .001)
            ticks.extend(np.interp(call.kwargs["first_frame"], ceremony, native) + stamps*source["fps"])
            frames.extend(rows)
        idx = np.abs(np.asarray(ticks)[:, None]-np.arange(len(raw))).argmin(axis=0)
        np.testing.assert_allclose(np.asarray(ticks)[idx], np.arange(len(raw)), atol=1e-8)
        entry = int(np.ceil(np.interp(first + source["blend_in_frames"], ceremony, native)))
        picked = np.asarray(frames)[idx]
        closed = source["caddy_closure"]["grip_sample"]
        np.testing.assert_allclose(picked[entry:closed, 7:19], raw[entry:closed, 7:19], atol=1e-10)
        np.testing.assert_allclose(picked[closed:, 7:19], np.tile(raw[closed, 7:19], (len(raw)-closed, 1)), atol=1e-10)
        np.testing.assert_allclose(picked[entry:, taught_replay.cup_wrist.YAW], np.deg2rad(-15.), atol=1e-9)
        expected = np.stack([self.solver.forward(q)[0, :3, 3] for q in raw[entry:]]) - lid
        actual = np.stack([self.solver.forward(q)[0, :3, 3] for q in picked[entry:]]) - used
        self.assertLess(np.max(np.linalg.norm(actual-expected, axis=1)), .003)
        self.assertLessEqual(np.linalg.norm(actual[-1] - (grip-lid)), .010)
        carry_lid = np.array(taught.ceremony_caddy_reference(self.config)["lid_xyz_m"])
        expected_shift = (self.solver.forward(picked[-1])[0, :3, 3] - self.solver.forward(raw[-1])[0, :3, 3]
                          + np.r_[lid[:2] - carry_lid[:2], 0.])
        np.testing.assert_allclose(outputs["caddy_lift_offset_m"], expected_shift)
        last = self.config["caddy_grasp"]["last_frame"]
        job = SkillJob(dict(run_id="test", mode="live", step=2, inputs=dict(outputs, io={"ready": True}),
                            args=dict(first_frame=carry, last_frame=last)), self.fail)
        taught_replay.replay(job, self.config, None)
        held = self.config["caddy_grasp"]["released_frame"] - carry + 1
        np.testing.assert_array_equal(self.phases[-4][1][:held, 7:19], np.tile(picked[-1, 7:19], (held, 1)))
        np.testing.assert_array_equal(self.phases[-4][1][0], picked[-1])
        (_, lower), (_, opening), (_, retreat) = self.phases[-3:]
        np.testing.assert_array_equal(lower[:, 7:19], np.tile(picked[-1, 7:19], (len(lower), 1)))
        delta = self.solver.forward(lower[-1])[0, :3, 3] - self.solver.forward(lower[0])[0, :3, 3]
        np.testing.assert_allclose(delta, [0., 0., -.010], atol=.0003)
        np.testing.assert_array_equal(opening[:, :7], np.tile(lower[-1, :7], (len(opening), 1)))
        np.testing.assert_allclose(opening[-1], retreat[0], atol=1e-12)
        np.testing.assert_array_equal(self.phases[-1][1][-1], self.commands[last])

    def test_caddy_guard_warns_without_blocking_publish_when_palm_drifts(self):
        from time import monotonic, monotonic_ns
        from kata.commands import CommandStream
        from kata.robot_io import caddy_closure_guard

        arm = self.commands[2246].copy()
        target = self.solver.forward(arm)[0, :3, 3]
        targets = [target + [0, 0, .0101], target + [0, 0, .0151]]
        guard = caddy_closure_guard(dict(targets_xyz_m=targets, tolerance_m=.015), [0., .02])
        adapter = Mock()
        adapter.publish_action.return_value = {"published": True}
        stream = CommandStream(adapter, self.config["execution"], check_tracking=False)
        adapter.latest_joint_state.return_value = dict(joint_positions=arm, joint_state_received_monotonic_ns=monotonic_ns())
        stream.send(arm, monotonic(), measured_guard=guard)

        closing = arm.copy()
        closing[8] += .01
        with self.assertLogs(level="WARNING"):
            stream.send(closing, monotonic(), measured_guard=lambda q: guard(q, .02))
        self.assertEqual(adapter.publish_action.call_count, 2)

    def test_caddy_approach_reports_horizontal_and_excess_height_errors(self):
        rule = taught.caddy_reference(self.config)
        for offset in ([.008, 0., .008], [0., 0., -.025]):
            with self.subTest(offset=offset):
                self.phases.clear()

                def shifted_arm(q):
                    if len(self.phases) > 1:  # Inject the error only at the approach checkpoint.
                        return q
                    pose = self.solver.forward(q)[0]
                    pose[:3, 3] += offset
                    return self.solver.solve(pose, q, q, 0)[0]

                self.measure = shifted_arm
                with patch.object(self, "anchor", side_effect=self.caddy_observation):
                    result = self.run_section(rule["approach_frame"], rule["carry_frame"])
                check = result["caddy_checks"][0]
                self.assertFalse(check["corrected"])
                self.assertTrue(check["warning"])
                self.assertTrue(check["stationary"])

    def test_caddy_does_not_feed_residual_back_into_lift_or_lid_height(self):
        rule = taught.caddy_reference(self.config)
        self.shift = np.array([-.03, .01, -.02])
        def sagging_arm(q):
            pose = self.solver.forward(q)[0]
            pose[2, 3] -= .018
            return self.solver.solve(pose, q, q, 0)[0]
        self.measure = sagging_arm
        with patch.object(self, "anchor", side_effect=self.caddy_observation):
            result = self.run_section(rule["approach_frame"], rule["carry_frame"])
        approach, grip = result["caddy_checks"]
        for check in (approach, grip):
            self.assertEqual(check["position_tolerance_m"], .010)
            self.assertTrue(check["stationary"])
            self.assertFalse(check["corrected"])
        self.assertTrue(approach["warning"])
        self.assertEqual(result["outputs"]["fixed_caddy"]["xyz_m"][2], rule["lid_xyz_m"][2])
        self.assertAlmostEqual(result["outputs"]["caddy_lift_offset_m"][2], 0., delta=.001)
        np.testing.assert_array_equal(self.phases[-2][1][-1], self.phases[-1][1][0])

    def test_search_withdraws_from_the_table_then_spreads_with_fingers_and_palm_angles_held(self):
        self.enterContext(patch.object(startup_search, "step_dir", return_value=Path(self.tmp.name)))
        self.enterContext(patch.object(startup_search, "RemoteMotion", return_value=self.motion))
        self.enterContext(patch.object(startup_search, "fresh_feedback", side_effect=self.feedback))
        q = self.commands[0]
        fingers = np.r_[7:19, 26:38]
        ask = Mock()
        for view, offset in enumerate(startup_search.STARTUP_SEARCH_OFFSETS_M, 1):
            self.motion.feedback_sample.return_value = q, self.clock
            job = SkillJob(dict(mode="live", args=dict(view=view)), ask)
            result = startup_search.clear_startup_view(job, self.config, None)
            label, path = self.phases[-1]
            self.assertEqual(label, f"startup-view-{view}")
            np.testing.assert_array_equal(path[0], q)
            np.testing.assert_array_equal(path[:, fingers], np.tile(q[fingers], (len(path),1)))
            poses = np.stack([self.solver.forward(row) for row in path])
            expected = np.tile(offset, (2,1))
            expected[0,1] *= -1
            np.testing.assert_allclose(poses[-1,:,:3,3] - poses[0,:,:3,3], expected, atol=.002)
            self.assertTrue(np.all(poses[:,:,:3,3][:,:,2] >= poses[0,:,2,3] - .002))
            np.testing.assert_allclose(poses[:,:,:3,:3], np.repeat(poses[:1,:,:3,:3], len(path), axis=0), atol=.035)
            self.assertGreaterEqual(result["observed_ns"] - result["sent_ns"], 200_000_000)
            q = path[-1]
        ask.assert_called_once_with("open-motion")
        self.motion.feedback_sample.return_value = self.commands[0], self.clock
        self.measure = lambda q: self.commands[0]
        with self.assertLogs(level="WARNING"):
            startup_search.clear_startup_view(SkillJob(dict(mode="live", args=dict(view=1)), ask), self.config, None)

    def test_pour_rim_is_reproducible_from_original_rgbd(self):
        from rosbags.rosbag2 import Reader
        from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
        from kata.camera_topics import RGBD
        from kata.operator_observation import camera_mount
        from kata.utensil_depth import kensui_on_rim_plane, kensui_pour_rim
        root = Path("/kata")
        folder = root / "assets/recordings" / self.source["session"]
        if not folder.is_dir():
            self.skipTest("Original RGB-D recording not mounted")
        session = json.loads((folder / "manifest.json").read_text())
        cal = session["cameras"]["d435"]["calibration"]
        recorded = json.loads((taught.bundle_root({"reference": self.source}) / "pour.json").read_text())
        sensor = json.loads((root / "library/cup-grasp-d435.json").read_text())
        mount = camera_mount(sensor, root / "assets/reference")
        codec = Ros2CdrCodec()
        rgb, depth = RGBD["d435"]
        for row in recorded["observations"]:
            part, = [p for p in session["segments"] if p["sha256"] == row["mcap_sha256"]]
            stamp = row["depth_stamp_ns"]
            with Reader(folder / part["name"]) as reader:
                channels = [c for c in reader.connections if c.topic in (rgb, depth)]
                pair = {}
                for ch, t, data in reader.messages(channels, start=stamp-120_000_000, stop=stamp+120_000_000):
                    msg = codec.typestore.deserialize_cdr(data, ch.msgtype)
                    header = msg.header.stamp
                    if header.sec*10**9+header.nanosec == row["capture_ns"] and (ch.topic == rgb or t == stamp):
                        pair[ch.topic] = msg
            d = pair[depth]
            frame = dict(width=d.width, height=d.height, depth_stride=d.step, depth_z16=d.data,
                         color=pair[rgb].data, calibration=cal, depth_scale=cal["depth_scale"])
            measured, _ = kensui_pour_rim(frame, mount, sensor["planning"], self.config["kensui_grasp"]["d435"])
            np.testing.assert_allclose(measured, row["rim_xyz_m"], atol=.0001)
            # Qwen's archived box includes the body and is clipped at the left image edge.
            region = dict(session_id="teaching", image_size_px=[1280,720], box_px=[0,360,233,594])
            z = taught.kensui_pour_reference(self.config, self.source)[2]
            projected, _ = kensui_on_rim_plane(dict(frame, session_id="teaching"), region, mount,
                                               sensor["planning"], self.config["kensui_grasp"]["d435"], z)
            self.assertLess(np.linalg.norm(projected[:2]-measured[:2]), .007)
            self.assertEqual(projected[2], z)

    def test_grasp_moves_with_the_kensui_and_returns_to_the_recorded_putdown(self):
        source = self.config["recorded_sections"][1]
        rule = self.config["kensui_grasp"]
        first, observe, carry, last = [rule[k] for k in ("first_frame", "observe_frame", "carry_frame", "last_frame")]
        reference = taught.kensui_pour_reference(self.config, source, pickup=True)
        shift = np.array([.008, -.009, .035])
        initial = dict(target="kensui", landmark="rim_center", frame=self.config["ee_frame"], camera="d435",
                       source="fixed_depth", run_id="test", side="left", session_id="camera",
                       selection="initial", xyz_m=reference.tolist(), monotonic_ns=1, sequence=1)

        def observe_rim(skill, **args):
            self.assertEqual(skill, "observe-grasp-kensui")
            self.assertEqual(args, dict(after_ns=self.clock, initial_tool=initial, scene_recheck=True))
            return dict(initial, selection="redetected", xyz_m=(reference + shift).tolist(), sequence=2,
                        monotonic_ns=self.clock+1)

        with patch.object(self, "anchor", side_effect=observe_rim):
            result = self.run_section(first, carry, inputs=dict(initial_tools={"kensui":initial}))
        picked = result["kensui_pick"]
        np.testing.assert_allclose(picked["observed_rim"]["xyz_m"], reference + shift)
        np.testing.assert_allclose(picked["used_rim_xyz_m"], reference + [.008, -.009, 0.])
        approach, grip = [rows for phase, rows in self.phases if phase == "kensui_grasp"]
        np.testing.assert_array_equal(approach[-1], grip[0])
        grip_rows = np.vstack((approach, grip[1:]))
        measured, _, knots = taught.recorded_playback(source, self.commands, observe, carry)
        closure = knots[rule["preclosure_frame"]-observe]
        for i in (closure, -1):
            expected = self.solver.forward(measured[i])[1][:3, 3] + [.008, -.009, 0.]
            np.testing.assert_allclose(self.solver.forward(grip_rows[i])[1][:3, 3], expected, atol=.001)
        arm = taught_replay.ARM_INDICES[1]
        np.testing.assert_array_equal(np.delete(grip_rows, arm, axis=1), np.delete(measured, arm, axis=1))
        inputs = dict(io={"ready": True}, initial_tools={}, **result["outputs"])
        second = SkillJob(dict(run_id="test", mode="live", step=2, inputs=inputs,
                               args=dict(first_frame=carry, last_frame=last)), self.fail)
        taught_replay.replay(second, self.config, None)
        placed = dict(self.phases)["kensui_return"]
        recorded, _, knots = taught.recorded_playback(source, self.commands, carry, last)
        np.testing.assert_array_equal(placed[0], grip_rows[-1])
        at_table = knots[source["kensui_pick"]["set_down_frame"]-carry]
        np.testing.assert_array_equal(placed[at_table:], recorded[at_table:])

    def test_left_ee_relative_to_moved_rim_at_every_tilt_sample(self):
        rule = self.source["kensui_pour"]
        first, tilt, upright, last = (rule[k] for k in ("first_frame", "tilt_frame", "upright_frame", "last_frame"))
        # The separately observed waste-bowl position from the original ceremony is over 10 cm away.
        rim = taught.kensui_pour_reference(self.config, self.source)
        self.shift = np.asarray(self.config["kensui_grasp"]["taught_rim_xyz_m"]) - rim
        with patch.dict(rule), patch.dict(self.config):
            del self.config["recorded_height_targets"]  # Retain earlier snapshots' measured Z.
            del rule["forearm_rotation_scale"]  # Previously saved v2.2 profiles replay the recorded orientation.
            rule.pop("extra_clearance_m")
            result = self.run_section(first, last)
        self.assertEqual([s for s,_ in self.phases], ["taught_reference", "kensui_pour_approach", "kensui_pour"])
        result = result["kensui_pour"]
        np.testing.assert_allclose(result["shift_m"], self.shift)
        self.assertLessEqual(result["before_tilt"]["position_error_m"], .012)
        reference, _, knots = taught.recorded_playback(self.source, self.commands, tilt, last)
        played = self.phases[-1][1]
        np.testing.assert_array_equal(self.phases[-2][1][-1], played[0])
        np.testing.assert_array_equal(played[-1], self.commands[last])
        fixed = np.setdiff1d(np.arange(38), taught_replay.ARM_INDICES[1])
        np.testing.assert_array_equal(played[:, fixed], reference[:, fixed])
        end = knots[upright-tilt]+1
        actual = np.stack([self.solver.forward(q)[1] for q in played[:end]])
        taught_ee = np.stack([self.solver.forward(q)[1] for q in reference[:end]])
        errors = np.linalg.norm(actual[:, :3, 3]-taught_ee[:, :3, 3]-self.shift, axis=1)
        angles = Rotation.from_matrix(actual[:, :3, :3] @ taught_ee[:, :3, :3].transpose(0, 2, 1)).magnitude()
        self.assertLessEqual(errors.max(), self.config["ik"]["position_tolerance_m"])
        self.assertLessEqual(angles.max(), self.config["ik"]["rotation_tolerance_rad"])

    def test_v22_increases_left_forearm_excursion_and_cup_tilt_about_the_same_palm_path(self):
        rule = self.source["kensui_pour"]
        first, tilt, upright, last = (rule[k] for k in ("first_frame", "tilt_frame", "upright_frame", "last_frame"))
        recording, _, knots = taught.recorded_playback(self.source, self.commands, tilt, last)
        rejoin = knots[upright-tilt]
        recorded_xyz = np.stack([self.solver.forward(q)[1, :3, 3] for q in recording[:rejoin+1]])
        joint = KAINA_COMMAND_NAMES.index("left_forearm")
        fixed = np.setdiff1d(np.arange(38), taught_replay.ARM_INDICES[1])
        rim = taught.kensui_pour_reference(self.config, self.source)
        for shift in (np.zeros(3), np.asarray(self.config["kensui_grasp"]["taught_rim_xyz_m"]) - rim):
            with self.subTest(shift=shift):
                self.shift = shift
                with patch.dict(rule, forearm_rotation_scale=1.):
                    self.phases.clear()
                    self.run_section(first, last)
                    approach, original = (q for _, q in self.phases[-2:])
                self.phases.clear()
                report = self.run_section(first, last)["kensui_pour"]["left_forearm"]
                played = self.phases[-1][1]
                np.testing.assert_array_equal(self.phases[-2][1], approach)
                np.testing.assert_array_equal(played[0], original[0])
                np.testing.assert_array_equal(played[rejoin:], original[rejoin:])
                np.testing.assert_array_equal(played[:, fixed], original[:, fixed])

                before = original[:rejoin+1]
                after = played[:rejoin+1]
                excursion = before[:, joint] - before[0, joint]
                peak = np.argmax(np.abs(excursion))
                self.assertAlmostEqual(report["original_excursion_rad"], excursion[peak])
                self.assertAlmostEqual(report["commanded_excursion_rad"], 1.2 * excursion[peak])
                np.testing.assert_allclose(after[:peak+1, joint] - after[0, joint], 1.2 * excursion[:peak+1])

                old_palm = np.stack([self.solver.forward(q)[1] for q in before])
                new_palm = np.stack([self.solver.forward(q)[1] for q in after])
                target_xyz = recorded_xyz + [shift[0], shift[1], 0.]
                self.assertLess(np.linalg.norm(new_palm[:, :3, 3]-target_xyz, axis=1).max(), .0021)
                error = np.linalg.norm(new_palm[:, :3, 3] - old_palm[:, :3, 3], axis=1)
                self.assertLessEqual(error.max(), 1e-5)
                # A level cup at tilt onset follows the new palm orientation while held.
                cup_up = old_palm[0, :3, :3].T @ [0., 0., 1.]
                old_tilt = np.arccos(np.clip(old_palm[:, 2, :3] @ cup_up, -1, 1)).max()
                new_tilt = np.arccos(np.clip(new_palm[:, 2, :3] @ cup_up, -1, 1)).max()
                self.assertAlmostEqual(new_tilt / old_tilt, 1.2, delta=.03)

    def test_distant_kensui_warns_and_replans_before_tilting(self):
        self.shift = np.array([-.151, 0., 0.])
        with self.assertLogs(level="WARNING") as log:
            result = self.run_section(990, 1160)["kensui_pour"]
        self.assertTrue(any("所作07" in line and "位置差" in line for line in log.output))
        np.testing.assert_allclose(result["shift_m"][:2], self.shift[:2])

    def test_pour_requires_current_rim_before_tilting(self):
        self.stale = True
        with self.assertRaises(ObservationUnavailable):
            self.run_section(990, 1160)
        self.assertEqual([s for s,_ in self.phases], ["taught_reference"])

    def test_pour_reobserves_after_qwen_without_replaying_the_approach(self):
        requests = []
        anchor = self.anchor
        def reply(skill, **args):
            requests.append(skill)
            if skill == "assess-task-readiness":
                self.assertEqual(args["recheck_id"], "K01")
                self.assertEqual([s for s,_ in self.phases], ["taught_reference"])
                self.clock += 10**9
                self.stale = False
                return dict(decision="can_continue")
            return anchor(skill, **args)

        self.stale = True
        with patch.object(self, "anchor", reply), patch("kata.trajectory.recovery.monotonic_ns", lambda: self.clock):
            self.run_section(990, 1160)
        self.assertEqual(requests, ["observe-grasp-kensui", "assess-task-readiness", "observe-grasp-kensui"])
        self.assertEqual([s for s,_ in self.phases], ["taught_reference", "kensui_pour_approach", "kensui_pour"])

    def test_pour_warns_on_remaining_18mm_miss_before_tilting(self):
        target = self.palms[1069, 1].copy()
        def under_load(command):
            pose = self.solver.forward(command)[1]
            pose[:3, 3] = target[:3, 3] + .52*(pose[:3, 3]-target[:3, 3]) - [.013, .013, .033]
            return self.solver.solve(pose, command, command, 1, position_tolerance_m=.0001)[0]
        self.measure = under_load
        result = self.run_section(990, 1160)["kensui_pour"]
        checks = json.loads((Path(self.tmp.name)/"kensui-alignment.json").read_text())["attempts"]
        self.assertEqual(len(checks), 1)
        self.assertGreater(checks[0]["position_error_m"], .012)
        self.assertTrue(result["before_tilt"]["warning"])
        self.assertEqual(result["before_tilt"]["corrections"], 0)
        self.assertEqual(result["extra_clearance_m"], 0.)
        np.testing.assert_allclose(result["before_tilt"]["target_xyz_m"], target[:3, 3])
        self.assertEqual([p for p,_ in self.phases][-2:], ["kensui_pour_approach", "kensui_pour"])

    def test_pour_compensates_measured_load_in_both_directions_before_the_tilt(self):
        rule = self.source["kensui_pour"]
        for direction in (-1., 1.):
            def height(motion, config, solver, *, settle):
                self.assertTrue(settle)
                z = solver.forward(np.array(motion.last_receipt["command"]))[1, 2, 3]
                return z - direction*.036, motion.last_receipt["sent_ns"] + 1

            def loaded(command):
                pose = self.solver.forward(command)[1]
                pose[:3, 3] -= [.012, .018, direction*.043]
                return self.solver.solve(pose, command, command, 1, position_tolerance_m=.0001)[0]

            self.measure = loaded
            with self.subTest(direction=direction), patch.object(kensui_pour, "height_sample", side_effect=height):
                result = self.run_section(990, 1160)["kensui_pour"]
                self.assertAlmostEqual(result["approach_height"]["correction_m"], direction*.025)
                check = result["before_tilt"]
                self.assertAlmostEqual(check["target_xyz_m"][2], self.palms[rule["tilt_frame"], 1, 2, 3])
                self.assertTrue(check["converged"])
                self.assertGreater(check["position_error_m"], .012)
                self.assertTrue(check["warning"])

    def test_pour_continues_when_alignment_is_stationary(self):
        pose = self.palms[1069, 1].copy()
        pose[2, 3] -= .023
        row = self.commands[1069]
        stuck, _ = self.solver.solve(pose, row, row, 1, position_tolerance_m=.0001)
        self.measure = lambda command: stuck
        with self.assertLogs(level="WARNING"):
            self.run_section(990, 1160)
        self.assertEqual([p for p,_ in self.phases], ["taught_reference", "kensui_pour_approach", "kensui_pour"])
        checks = json.loads((Path(self.tmp.name)/"kensui-alignment.json").read_text())["attempts"]
        self.assertEqual(len(checks), 1)
        self.assertTrue(checks[-1]["warning"])
        self.assertTrue(checks[-1]["stationary"])

    def test_right_cup_moves_closer_on_approach_including_replay(self):
        handoff = grasp_window(taught.grasp_profile(self.config, "live"), "right-cup")
        goal = np.asarray(handoff["grasp_xyz_m"])
        def bowl(skill, target):
            self.assertEqual((skill, target), ("observe-grasp-bowl", "right-cup"))
            return dict(source="fixed_depth", target="bowl", landmark="bowl_center", side="right",
                        xyz_m=handoff["reference_bowl_xyz_m"], run_id="test", frame=self.config["ee_frame"],
                        monotonic_ns=self.clock+1)
        for args,last in ((dict(measured_grasp="right-cup"), handoff["start_frame"]), (dict(reference_only=True), 150)):
            with self.subTest(args=args), patch.object(self, "anchor", bowl), patch.dict(self.source, right_cup_wrist_yaw=None):
                self.run_section(0, last, **args)
                played = self.phases[-1][1]
                original, _, knots = taught.recorded_playback(self.source, self.commands, 0, last)
                np.testing.assert_array_equal(played[0], original[0])
                for f in (8, 22, handoff["start_frame"]):
                    before, after = (np.linalg.norm(self.solver.forward(p[knots[f]])[0,:3,3]-goal)
                                     for p in (original,played))
                    self.assertAlmostEqual(before-after, .015, delta=.002)
                fixed = np.setdiff1d(np.arange(38), taught_replay.ARM_INDICES[0])
                np.testing.assert_array_equal(played[:,fixed], original[:,fixed])
                if last >= handoff["grasp_frame"]:
                    contact = knots[handoff["grasp_frame"]]
                    np.testing.assert_array_equal(played[contact:], original[contact:])

    def test_right_cup_lands_at_the_original_xy_with_ten_degrees_more_wrist_bend(self):
        spec = grasp_window(taught.grasp_profile(self.config, "live"), "right-cup")
        self.assertNotIn("right_cup_descent", self.source)
        center = np.asarray(spec["reference_bowl_xyz_m"]) + [.029, -.024, .001]
        shot = dict(target="bowl", landmark="bowl_center", source="fixed_depth", side="right",
                    run_id="test", frame=self.config["ee_frame"], xyz_m=center.tolist())
        def bowl(skill, **args):
            return dict(shot, monotonic_ns=self.clock+1)

        for args, last in ((dict(measured_grasp="right-cup"), spec["start_frame"]), (dict(reference_only=True), 150),
                           (dict(measured_grasp="right-cup", ik_grasp="right-cup"), 150)):
            with self.subTest(args=args), patch.object(self, "anchor", bowl), patch.object(taught_replay, "wait_for_grasp", return_value=(self.commands[0], 1)):
                def run():
                    self.phases.clear()
                    result = self.run_section(0, last, inputs=dict(initial_tools={}), **args)
                    path = np.concatenate([rows if i == 0 else rows[1:] for i, (_,rows) in enumerate(self.phases)])
                    return path, result
                with patch.dict(self.source, right_cup_wrist_yaw=None):
                    original, _ = run()
                    with patch.dict(self.source, right_cup_descent=dict(landing_frame=40, advance_m=.03)):
                        retired, _ = run()
                updated, report = run()
                self.assertEqual(report["wrist_yaw"]["reference"], "recorded_joint")
                recorded, _, knots = taught.recorded_playback(self.source, self.commands, 0, last)
                poses = np.stack([self.solver.forward(row)[0] for row in updated])
                previous = np.stack([self.solver.forward(row)[0] for row in original])
                np.testing.assert_allclose(poses[:,:3,3], previous[:,:3,3], atol=.00031)
                landing = knots[40]
                near = self.solver.forward(retired[landing])[0,:2,3]
                self.assertAlmostEqual(np.linalg.norm(poses[landing,:2,3]-center[:2])-np.linalg.norm(near-center[:2]), .030, delta=.0005)
                lo, hi = knots[[12, min(116,last)]]
                yaw = KAINA_COMMAND_NAMES.index("right_wrist_yaw")
                np.testing.assert_allclose(np.rad2deg(updated[lo:hi+1,yaw]-recorded[lo:hi+1,yaw]), 10., atol=1e-10)
                np.testing.assert_allclose(np.delete(original, yaw, axis=1), np.delete(updated, yaw, axis=1), atol=1e-12, rtol=0.)
                np.testing.assert_array_equal(original[0], updated[0])
                if last >= 135:
                    np.testing.assert_allclose(original[knots[135]:], updated[knots[135]:], rtol=0., atol=1e-12)

    def test_right_cup_closure_joins_the_sent_yaw_without_adding_the_bend_twice(self):
        spec = grasp_window(taught.grasp_profile(self.config, "live"), "right-cup")
        first, last = spec["grasp_frame"], 150
        yaw = KAINA_COMMAND_NAMES.index("right_wrist_yaw")
        reference, _, knots = taught.recorded_playback(self.source, self.commands, first, last)
        for sent_offset in (10., 7.):
            with self.subTest(sent_offset=sent_offset):
                start = self.commands[first].copy()
                start[yaw] += np.deg2rad(sent_offset)
                inputs = dict(io={"ready": True}, last_motion_receipt=dict(frame=first, sent_ns=self.clock, command=start.tolist()))
                job = SkillJob(dict(mode="live", run_id="test", step=1, inputs=inputs,
                                    args=dict(first_frame=first, last_frame=last, measured_grasp="right-cup")), self.fail)
                taught_replay.replay(job, self.config, None)
                _, played = self.phases[-1]
                np.testing.assert_array_equal(played[0], start)
                hold = slice(knots[self.config["rejoin_frames"]], knots[116-first]+1)
                np.testing.assert_allclose(np.rad2deg(played[hold,yaw]-reference[hold,yaw]), 10., atol=1e-10)

    def test_archived_wrist_level_rule_can_level_a_vertical_axis(self):
        from kata.trajectory import cup_wrist
        rule = dict(recorded_table_plane=dict(normal=[.028,.005,1.], plane_offset=.4357),
                    hand_bounds_m=[[-.195,-.042,-.053],[.016,.088,.066]], table_clearance_m=.005)
        normal, offset, source = cup_wrist.table_plane(rule, {})
        self.assertEqual(source, "teaching")
        palm = np.eye(4)
        palm[:3, :3] = Rotation.align_vectors([normal], [[0.,0.,1.]])[0].as_matrix()
        palm[:3, 3] = [.3, -.25, -.35]
        goal = cup_wrist.level_pose(palm, normal, offset, rule)
        self.assertAlmostEqual(goal[:3,2] @ normal, 0., places=8)
        np.testing.assert_array_equal(goal[:3,3], palm[:3,3])

    def test_kettle_replay_ik_and_dp_entry_use_camera_xy_and_teaching_z(self):
        spec = grasp_window(taught.grasp_profile(self.config, "live"), "kettle")
        center = np.array(spec["reference_object_xyz_m"])
        begin, contact, end = [spec[k] for k in ("approach_frame", "grasp_frame", "recorded_until_frame")]
        initial = dict(target="kettle", side="left", landmark="body_center", source="fixed_depth", camera="d435",
                       frame=self.config["ee_frame"], run_id="test", session_id="camera", sequence=1, monotonic_ns=1,
                       xyz_m=(center + [-.009, .006, -.038]).tolist(), selection="initial")
        for mode, last, selected, offset in (
                ("replay", end, "initial_fallback", [-.009, .006, -.038]),
                ("ik", end, "redetected", [.013, -.012, .041]),
                ("ai", spec["start_frame"], "redetected", [.008, -.010, -.027])):
            def observe(skill, *, target, after_ns, initial_tool, scene_recheck):
                self.assertEqual((skill, target, initial_tool, scene_recheck),
                                 ("observe-grasp-kettle", "kettle", initial, True))
                fresh = dict(session_id="camera", monotonic_ns=after_ns+1, sequence=2)
                if selected == "initial_fallback":
                    return dict(initial, selection=selected, recheck=fresh)
                return dict(initial, **fresh, selection=selected, xyz_m=(center + offset).tolist())
            args = {"replay":dict(reference_only=True), "ik":dict(ik_grasp="kettle"), "ai":{}}[mode]
            with (self.subTest(mode=mode), patch.object(self, "anchor", observe),
                  patch.object(taught_replay.preview, "kettle_grasp"),
                  patch("kata.trajectory.kettle_return.fresh_feedback", side_effect=self.feedback)):
                self.phases.clear()
                result = self.run_section(begin, last, measured_grasp="kettle", inputs=dict(initial_tools={"kettle":initial}), **args)
                fixed = result["outputs"]["fixed_kettle"]
                np.testing.assert_allclose(fixed["measured_xyz_m"], center + offset)
                expected_shift = np.array([*offset[:2], 0.])
                np.testing.assert_allclose(fixed["xyz_m"], center + expected_shift)
                self.assertEqual((fixed["selection"], fixed["height_source"]), (selected, "teaching"))
                # Check the actual command at wrist-DP entry or finger closure.
                frame = min(contact, last)
                original, _, knots = taught.recorded_playback(self.source, self.commands, begin, frame)
                actual_xyz = self.solver.forward(self.phases[0][1][knots[-1]])[1, :3, 3]
                expected_xyz = self.solver.forward(original[-1])[1, :3, 3] + expected_shift
                np.testing.assert_allclose(actual_xyz, expected_xyz, atol=self.config["ik"]["position_tolerance_m"])
        np.testing.assert_allclose(initial["xyz_m"], center + [-.009, .006, -.038])

    def test_kettle_height_feedback_follows_load_across_pour_and_returns_to_seat(self):
        heights = {}
        def sample(motion, config, solver, *, settle=False):
            z = solver.forward(np.asarray(motion.last_receipt["command"]))[1, 2, 3]
            load = .060*np.clip((z-self.palms[530,1,2,3])/.07, 0, 1)
            return float(z-load), self.clock+1
        with patch.object(kettle_carry, "height_sample", side_effect=sample):
            lift = self.run_section(530, 630)
            carry = lift["outputs"]["kettle_carry_height"]
            self.assertGreater(carry["bias_m"], .045)
            for item in lift["kettle_carry_height"]["observations"]:
                heights[item.get("phase", item.get("frame"))] = item
            tip = heights["before_pour"]
            self.assertLessEqual(abs(tip["target_z_m"]-tip["measured_z_m"]), .010)
            self.assertEqual(lift["kettle_carry_height"]["extra_clearance_m"], 0.)
            self.assertAlmostEqual(tip["target_z_m"], self.palms[590,1,2,3])
            for frame, observation in heights.items():
                if isinstance(frame, int):
                    self.assertAlmostEqual(observation["target_z_m"], self.palms[frame,1,2,3])
            previous = self.phases[-1][1][-1].copy()
            receipt = lift["outputs"]["last_motion_receipt"]
            job = SkillJob(dict(run_id="test", mode="live", step=2, inputs=dict(io={"ready":True},
                           last_motion_receipt=receipt, kettle_carry_height=carry),
                           args=dict(first_frame=630,last_frame=780)), self.anchor)
            self.phases.clear()
            placed = taught_replay.replay(job, self.config, None)
            np.testing.assert_array_equal(self.phases[0][1][0], previous)
            np.testing.assert_array_equal(self.phases[-2][1][-1], self.phases[-1][1][0])
            expected, _, _ = taught.recorded_playback(self.source, self.commands, 708, 780)
            np.testing.assert_array_equal(self.phases[-1][1], expected)
            self.assertEqual(placed["last_frame"],780)

    def test_v23_places_kettle_at_measured_pickup_before_release(self):
        self.config = self.catalog.profile_config("sadocompletev2.3", "sadocomplete")
        arm = kettle_carry.LEFT_ARM
        pickup = self.commands[530].copy()
        pickup[arm[0]] += .04
        with patch("kata.trajectory.kettle_return.fresh_feedback",
                          side_effect=lambda motion, settings, **kw: iter([(pickup, self.clock+1)])
                          if not self.phases else self.feedback(motion, settings, **kw)):
            lift = self.run_section(530, 630)
        carry = lift["outputs"]["kettle_carry_height"]
        np.testing.assert_array_equal(carry["pickup_arm_rad"], pickup[arm])
        job = SkillJob(dict(run_id="test", mode="live", step=2, inputs=dict(io={"ready":True},
                       last_motion_receipt=lift["outputs"]["last_motion_receipt"], kettle_carry_height=carry),
                       args=dict(first_frame=630, last_frame=780)), self.anchor)
        target = self.solver.forward(pickup)[1].copy()
        target[0, 3] += .020
        target[:3, :3] = target[:3, :3] @ Rotation.from_euler("z", 8, degrees=True).as_matrix()
        actual, *_ = self.solver.solve(target, pickup, pickup, 1, position_tolerance_m=.0005)
        def seated_feedback(motion, settings):
            for _, stamp in self.feedback(motion, settings):
                yield actual, stamp
        with patch("kata.trajectory.kettle_return.fresh_feedback", side_effect=seated_feedback):
            placed = taught_replay.replay(job, self.config, None)
        np.testing.assert_array_equal(self.phases[-2][1][-1, arm], pickup[arm])
        np.testing.assert_array_equal(self.phases[-1][1][0, arm], pickup[arm])
        self.assertAlmostEqual(placed["kettle_carry_height"]["pickup_position_error_m"], .020, delta=.001)

    def test_kettle_reports_low_stationary_height_before_tipping(self):
        def sample(motion, config, solver, *, settle=False):
            z = solver.forward(np.asarray(motion.last_receipt["command"]))[1, 2, 3]
            if settle:
                z = self.palms[590, 1, 2, 3] - .035
            return z, self.clock + 1
        with patch.object(kettle_carry, "height_sample", side_effect=sample):
            with self.assertLogs(level="WARNING"):
                result = self.run_section(530, 630)
        checks = result["kettle_carry_height"]["observations"]
        before, = [row for row in checks if row.get("phase") == "before_pour"]
        self.assertTrue(before["warning"])
        self.assertGreater(before["target_z_m"]-before["measured_z_m"], .010)
        self.assertGreater(max(check.get("frame", 0) for check in checks), 590)
        self.assertNotIn("kettle_height_align", [s for s,_ in self.phases])

    def test_pour_uses_new_rim_and_only_accepts_a_verified_start_as_fallback(self):
        rim = taught.kensui_pour_reference(self.config, self.source)
        first = dict(target="kensui", landmark="rim_center", side="left", source="fixed_depth", camera="d435",
                     run_id="test", frame=self.config["ee_frame"], session_id="camera", sequence=1, monotonic_ns=50,
                     selection="initial", xyz_m=(rim + [.007, 0., -.035]).tolist())
        for selection in ("redetected", "initial_fallback", "changed"):
            def reply(skill, *, after_ns=None, purpose=None, initial_kensui=None, **kwargs):
                if skill == "assess-task-readiness":
                    self.assertEqual(kwargs["recheck_id"], "K01")
                    return dict(decision="human_check")
                self.assertEqual((skill, purpose, initial_kensui), ("observe-grasp-kensui", "pour", first))
                latest = dict(session_id="camera", monotonic_ns=after_ns+1, sequence=20)
                if selection == "redetected":
                    return dict(first, **latest, selection=selection, xyz_m=(rim + [0., .009, .042]).tolist())
                shot = dict(first, selection="initial_fallback", recheck=latest)
                if selection == "changed":
                    shot["xyz_m"] = rim.tolist()
                return shot
            with self.subTest(selection=selection), patch.object(self, "anchor", reply):
                self.phases.clear()
                if selection == "changed":
                    with self.assertRaises(ObservationUnavailable):
                        self.run_section(990, 1160, inputs=dict(initial_kensui=first))
                    self.assertEqual([s for s,_ in self.phases], ["taught_reference"])
                else:
                    result = self.run_section(990, 1160, inputs=dict(initial_kensui=first))["kensui_pour"]
                    self.assertEqual(result["used_rim_xyz_m"][2], rim[2])
                    self.assertNotEqual(result["observed_rim"]["xyz_m"][2], rim[2])
                    expected = [0., .009, 0.] if selection == "redetected" else [.007, 0., 0.]
                    np.testing.assert_allclose(result["shift_m"], expected)
                    self.assertEqual(result["observed_rim"]["selection"], selection)

    def test_index_opens_while_other_joints_hold_and_thumb_waits_for_feedback(self):
        index = [KAINA_COMMAND_NAMES.index("right_index_"+j) for j in ("mp", "pip")]
        for stuck in (False, True):
            with self.subTest(stuck=stuck):
                self.stuck = stuck
                self.phases.clear()
                self.motion.last_receipt = dict(command=self.commands[1550].tolist(), sent_ns=self.clock)
                check = bowl_placement.ordered_chakin_release(self.motion, self.config, self.commands, self.times)
                self.assertEqual([s for s,_ in self.phases], ["chakin_index_open", "chakin_thumb_open"])
                index_path, thumb_path = (rows for _,rows in self.phases)
                other = np.setdiff1d(np.arange(38), index)
                np.testing.assert_array_equal(index_path[:, other], np.tile(self.commands[1550, other], (len(index_path),1)))
                np.testing.assert_allclose(thumb_path[:, index], np.tile(self.commands[1580, index], (len(thumb_path),1)))
                np.testing.assert_allclose(check["index_measured_rad"], self.commands[1550 if stuck else 1580, index])
                np.testing.assert_array_equal(index_path[-1], thumb_path[0])
                thumb = KAINA_COMMAND_NAMES.index("right_thumb_mpa")
                self.assertGreater(abs(thumb_path[-1, thumb]-thumb_path[0, thumb]), 1.)

    def test_whisk_handoff_checks_absolute_ee_against_the_observed_object(self):
        spec = grasp_window(taught.grasp_profile(self.config, "live"), "chasen")
        self.assertEqual((spec["closure_position_tolerance_m"], spec["tracking_tolerance_m"],
                          spec["reference_grasp_tolerance_m"]), (.010, .010, .010))
        self.shift = np.array([.010, -.0294, -.0006])
        result = self.run_section(1600, 1840, measured_grasp="chasen")
        check = result["grasp_check"]
        np.testing.assert_allclose(check["target_xyz_m"], spec["grasp_xyz_m"]+self.shift)
        self.assertLessEqual(check["position_error_m"], .010)
        self.assertGreaterEqual(check["dwell_ns"], 200_000_000)
        sent = self.phases[0][1][-1]
        def displaced(angle):
            q = sent.copy()
            q[KAINA_COMMAND_NAMES.index("right_shoulder_pitch")] += angle
            return q
        def error(angle):
            return np.linalg.norm(self.solver.forward(displaced(angle))[0, :3, 3]-check["target_xyz_m"])
        args = dict(measured_grasp="chasen", inputs=dict(fixed_chasen=result["outputs"]["fixed_chasen"]))
        for distance in (.0074, .0099, .0101):
            with self.subTest(distance=distance):
                measured = displaced(brentq(lambda angle: error(angle)-distance, 0., .1))
                self.measure = lambda q: measured
                self.phases.clear()
                accepted = self.run_section(1767, 1840, **args)["grasp_check"]
                self.assertAlmostEqual(accepted["position_error_m"], distance)
                self.assertEqual(accepted["warning"], distance > .010)
                self.assertGreaterEqual(accepted["dwell_ns"], 200_000_000)
                self.assertIn("taught_reference", [s for s,_ in self.phases])
        previous = self.catalog.profile_config("sadocompletev2.1", "sadocomplete")
        self.assertEqual(taught.grasp_profile(previous, "live")["grasps"]["chasen"]["tracking_tolerance_m"], .03)
