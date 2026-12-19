from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from kata import modules, taught
from kata.detection import GraspNotConverged, NoTarget, ObservationUnavailable, RunSignal
from kata.skill_dialog import SkillJob
from kata.trajectory import bowl_placement, taught_replay
from kata.trajectory.cup_fingers import RIGHT_FINGERS


class ChasenPlaybackCase(unittest.TestCase):
    legacy = False

    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        if cls.legacy:
            source = json.loads(Path("/kata/library/references/sadocomplete-chasen-placement.json").read_bytes())
            cls.measured_arm = np.asarray(source["right_arm_rad"])
            cls.config["chasen_placement"] = dict(
                first_frame=1840, last_frame=2120, bowl_observe_frame=1950, whisk_observe_frame=2050, release_frame=2080,
                measured_path_sha256="6525c7699834923cc1623f96c2b8dc43346b15ced84c5ebc39c658b2b9a50119",
                reference_bowl_opening_xyz_m=source["bowl_opening_xyz_m"], max_shift_m=.15, rim_margin_m=.006,
                minimum_rim_clearance_m=.026, palm_rim_clearance_m=.095, ee_position_tolerance_m=.012,
                ee_rotation_tolerance_rad=.105, max_ee_correction_m=.045, max_ee_correction_rad=.24,
                reference_approach=dict(frame=2050, ee_from_bowl_m=[-.095520773, -.096972286, .136731208],
                                        ee_quaternion_xyzw=[-.331140532, .242357360, .806825833, -.425018744]))
            cls.landmarks = None
        else:
            cls.landmarks = taught.whisk_placement_landmarks(cls.config)
        trajectory = taught.trajectory(cls.config)
        cls.commands, cls.times = trajectory["commands"], trajectory["time_s"]
        cls.solver = bowl_placement.TablePinocchioIK(np.eye(4), cls.config["ik"])
        cls.palms = np.stack([cls.solver.forward(q) for q in cls.commands])

    def taught_feedback(self, stage, sent):
        if not self.legacy:
            return sent.copy()
        rule = self.config["chasen_placement"]
        entry = rule["whisk_observe_frame"]
        frame = entry if stage == "chasen_present" else rule["release_frame"]
        q = sent.copy()
        q[:7] += self.measured_arm[frame - entry] - self.commands[frame, :7]
        return q

    def replay(self, center, *, stale_whisk=False, trace=None, measure=None, bristle_end=1, carry_slip=None,
               rim=True, measured_opening=None, bounds_available=True, bowl_half_width_m=.056):
        rule = self.config["chasen_placement"]
        first, last = rule["first_frame"], rule["last_frame"]
        uid = str(uuid4())
        identity = dict(camera="d435", frame=self.config["ee_frame"], run_id=uid, session_id="d435-session")
        clock = 1_000_000_000
        sent = self.commands[first]
        measured = sent
        whisk_in_palm = None
        self.calls = []
        self.segment_times = {}
        stage = ""
        bowl_opening = np.r_[center[:2], center[2] + .024]
        ref_bowl = self.landmarks["bowl"]["xyz_m"] if self.landmarks else rule["reference_bowl_opening_xyz_m"]
        shift = bowl_opening - ref_bowl

        def ask(skill, **kwargs):
            nonlocal clock, sent, stage, whisk_in_palm
            clock += 20_000_000
            if skill == "observe-grasp-bowl":
                self.assertEqual(kwargs, {"target": "left-cup", "allow_contents": True})
                self.calls.append((skill, None))
                extent = np.array([bowl_half_width_m, .063, .024])
                bounds = np.asarray(center) + np.stack([-extent, extent])
                if trace:
                    bounds = np.asarray(trace["bowl_bounds_m"])
                quality = {"handover_cup": {"bounds": bounds.tolist()}} if bounds_available else {}
                if self.landmarks and rim:
                    quality["opening"] = measured_opening or dict(xyz_m=bowl_opening.tolist(), radius_m=self.landmarks["bowl"]["radius_m"])
                return dict(identity, source="fixed_depth", side="left", target="bowl", landmark="bowl_center",
                            xyz_m=center, sequence=1, monotonic_ns=clock,
                            quality=quality)
            if skill == "observe-grasp-utensil":
                self.assertEqual(kwargs["target"], "chasen")
                self.assertIn(stage, ("chasen_present", "chasen_above_bowl", "chasen_ee_align"))
                self.calls.append((skill, None))
                # D435 frame 2050, including the signed axis towards the wider end.
                xyz = np.array([.21476068, -.00684015, -.25003583]) + shift
                axis = np.array([.74638998, .60255635, -.28253823])
                length = .0872
                if self.landmarks:
                    shot = self.landmarks["approach"]
                    xyz = np.array(shot["center_xyz_m"]) + shift
                    axis = np.array(shot["axis_xyz"])
                    length = shot["visible_length_m"]
                if trace:
                    xyz, axis = np.array(trace["whisk_xyz_m"]), np.array(trace["whisk_axis"])
                    length = trace["whisk_visible_length_m"]
                axis *= bristle_end or 1
                palm = self.solver.forward(measured)[0]
                if whisk_in_palm is None:
                    whisk_in_palm = (palm[:3, :3].T @ (xyz - palm[:3, 3]), palm[:3, :3].T @ axis)
                    if carry_slip is not None:
                        xyz -= carry_slip
                else:
                    offset, direction = whisk_in_palm
                    xyz = palm[:3, 3] + palm[:3, :3] @ offset
                    axis = palm[:3, :3] @ direction
                    if self.landmarks:
                        shot = self.landmarks["release"]
                        xyz = np.array(shot["center_xyz_m"]) + shift
                        axis = np.array(shot["axis_xyz"]) * (bristle_end or 1)
                        length = shot["visible_length_m"]
                quality = dict(axis_xyz=axis.tolist(), visible_length_m=length)
                if bristle_end:
                    quality["bristle_tip_xyz_m"] = (xyz + .5 * length * axis).tolist()
                return dict(identity, source="held_rgbd", side="right", target="chasen", landmark="whisk_body",
                            xyz_m=xyz.tolist(), sequence=2, monotonic_ns=clock if not stale_whisk else 1,
                            quality=quality)
            self.assertEqual(skill, "play-motion")
            stage = kwargs["label"]
            rows = np.asarray(kwargs["commands"])
            self.segment_times[stage] = np.array(kwargs["times"])
            self.calls.append((stage, rows))
            sent = rows[-1]
            return dict(command=sent.tolist(), done=True, sent_ns=clock)

        def feedback(motion, _):
            nonlocal clock, measured
            for _ in range(20):
                clock += 20_000_000
                measured = (measure or self.taught_feedback)(stage, sent)
                yield measured, clock

        inputs = dict(io={"ready": True}, last_motion_receipt=dict(frame=first, sent_ns=clock, command=sent.tolist()))
        job = SkillJob(dict(run_id=uid, step=1, mode="live", args=dict(first_frame=first, last_frame=last), inputs=inputs),
                       ask)
        with (TemporaryDirectory() as directory, patch.object(modules, "RUNS", Path(directory)),
              patch.object(modules, "MODE", "live"),
              patch.object(taught_replay, "load", return_value=({}, self.commands, self.times, self.palms)),
              patch.object(bowl_placement, "fresh_feedback", side_effect=feedback)):
            modules.step_dir(job).mkdir(parents=True)
            self.report = None
            try:
                return taught_replay.replay(job, self.config, RunSignal())
            finally:
                path = modules.step_dir(job) / "chasen-placement.json"
                if path.exists():
                    self.report = json.loads(path.read_bytes())


class PlasticChasenPlacementTest(ChasenPlaybackCase):
    def use_higher_grip(self):
        # Synthetic successful placement. Keep the measured arm, whisk axis and bowl
        # unchanged and hold the whisk 5 mm higher relative to the same palm.
        self.landmarks = deepcopy(self.landmarks)
        for phase in ("approach", "release"):
            for point in ("center_xyz_m", "bristle_tip_xyz_m"):
                self.landmarks[phase][point][2] += .005
        self.enterContext(patch.object(taught, "whisk_placement_landmarks", return_value=self.landmarks))

    def assert_stops_at_rim(self, center, **options):
        self.assertEqual(self.config["chasen_placement"]["minimum_rim_clearance_m"], .003)
        with self.assertRaisesRegex(GraspNotConverged, "茶筅と茶碗の縁のすき間"):
            self.replay(center, **options)
        stages = dict(self.calls)
        self.assertIn("chasen_present", stages)
        self.assertNotIn("chasen_above_bowl", stages)
        self.assertNotIn("chasen_release_in_bowl", stages)

    def test_unmodified_tyasencatch_grip_fails_rim_clearance_with_current_pitch(self):
        from kata.tasks import TaskCatalog
        center = (np.asarray(self.landmarks["bowl"]["xyz_m"]) - [0, 0, .024]).tolist()
        self.assert_stops_at_rim(center)
        config = TaskCatalog(Path("/kata/library")).profile_config("sadocompletev2.2", "sadocomplete")
        with patch.object(self, "config", config):
            self.assert_stops_at_rim(config["chasen_placement"]["reference_bowl_center"]["xyz_m"], rim=False)
            self.assertNotIn("observe-grasp-utensil", dict(self.calls))

    def test_v22_checks_rim_clearance_with_original_rgbd_at_the_occluded_release(self):
        from rosbags.rosbag2 import Reader
        from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
        from kata.camera_topics import RGBD
        from kata.operator_observation import camera_mount
        from kata.scene import capture_cup
        from kata.tasks import TaskCatalog
        from kata.utensil_depth import whisk_bowl_rim
        root = Path("/kata")
        config = TaskCatalog(root/"library").profile_config("sadocompletev2.2", "sadocomplete")
        rule = config["chasen_placement"]
        recording = taught.bundle({"reference":rule["reference"]})
        bag = root/"runs"/recording["source_file"]
        if not bag.is_file():
            self.skipTest("Original tyasencatch RGB-D recording not mounted")
        sensor = json.loads((root/"library/cup-grasp-d435.json").read_bytes())
        mount = camera_mount(sensor, Path("/reference"))
        rgb, depth = RGBD["d435"]
        metadata = "/kaina/camera/frame_metadata"
        codec = Ros2CdrCodec()
        with Reader(bag.parent) as reader:
            channels = [ch for ch in reader.connections if ch.topic in (rgb, depth, metadata)]
            for landmark in ("bowl", "release"):
                stamp = self.landmarks[landmark]["stamp_ns"]
                batch = [(ch.topic, t, codec.typestore.deserialize_cdr(raw, ch.msgtype))
                         for ch, t, raw in reader.messages(channels, start=stamp-50_000_000, stop=stamp+50_000_000)]
                color = next(m for topic, t, m in batch if topic == rgb and t == stamp)
                d = next(m for topic, _, m in batch if topic == depth and m.header.stamp == color.header.stamp)
                meta = next(data for topic, _, m in batch if topic == metadata and (data := json.loads(m.data))["camera"] == "d435")
                frame = dict(width=d.width, height=d.height, depth_stride=d.step, depth_z16=d.data, color=color.data,
                             calibration=meta["calibration"], depth_scale=meta["depth_scale"], monotonic_ns=1)
                camera = Mock()
                camera.d435_scene.return_value = frame
                with patch("kata.qwen_detection.search_box") as qwen:
                    _, (poses, quality) = capture_cup(dict(sensor, detection_attempts=3), camera, mount, RunSignal(), 0,
                                                      handover=True, allow_contents=True, qwen=True,
                                                      measure_rim=taught.needs_bowl_rim(config))
                camera.d435_scene.assert_called_once()
                qwen.assert_not_called()
                center = poses["handover_cup"][:3, 3]
                if landmark == "bowl":
                    # The current depth fit and the saved teaching anchor are distinct.
                    np.testing.assert_allclose(center, [.281461281, .049009689, -.392720448], atol=1e-8)
                    np.testing.assert_allclose(rule["reference_bowl_center"]["xyz_m"],
                                               [.281248854, .049046893, -.393110180], atol=1e-8)
                else:
                    with self.assertRaises(NoTarget):
                        whisk_bowl_rim(frame, mount, sensor["planning"], quality["handover_cup"])
                    with patch.object(self, "config", config):
                        self.assert_stops_at_rim(center.tolist(), rim=False)

    def load_chasenput(self, task="sadocompletev3"):
        from kata.tasks import TaskCatalog
        self.config = TaskCatalog(Path("/kata/library")).profile_config(task, "sadocomplete")
        self.landmarks = taught.whisk_placement_landmarks(self.config)
        data = taught.trajectory(self.config)
        self.commands, self.times = data["commands"].copy(), data["time_s"]
        self.palms = np.stack([self.solver.forward(q) for q in self.commands])

    def test_v31_release_requires_still_feedback_even_when_wrist_pitch_passes_the_command(self):
        self.load_chasenput("sadocompletev3.1")
        rule = self.config["chasen_placement"]
        center = rule["reference_bowl_center"]["xyz_m"]
        pitch = bowl_placement.KAINA_COMMAND_NAMES.index("right_wrist_pitch")

        def measure(stage, sent):
            q = sent.copy()
            if stage == "chasen_above_bowl":
                q[pitch] += next(offsets)
            return q

        # Passing through the command is insufficient while the wrist keeps moving.
        offsets = iter(np.linspace(-.14, .14, 20))
        with self.assertRaisesRegex(ObservationUnavailable, "右掌の静止"):
            self.replay(center, measure=measure)
        self.assertNotIn("chasen_release_in_bowl", dict(self.calls))

        offsets = iter([.30] * 20)
        check = self.replay(center, measure=measure)["chasen_placement"]["release_check"]
        self.assertGreater(check["ee_rotation_error_rad"], rule["ee_rotation_tolerance_rad"])
        self.assertGreaterEqual(check["dwell_ns"], 300_000_000)
        self.assertTrue(check["stable"] and check["warning"] and check["ready"])
        self.assertNotIn("chasen_ee_align", dict(self.calls))
        self.assertIn("chasen_release_in_bowl", dict(self.calls))

    def test_v31_confirmed_bowl_offset_warns_and_replans_without_clipping(self):
        self.load_chasenput("sadocompletev3.1")
        center = [.48962120742208937, .035230763405561416, -.4026859814137268]
        with self.assertLogs(level="WARNING") as log:
            result = self.replay(center)["chasen_placement"]
        self.assertTrue(any("所作12" in line and "位置差 228.48 mm" in line for line in log.output))
        reference = self.config["chasen_placement"]["reference_bowl_center"]["xyz_m"]
        np.testing.assert_allclose(result["bowl_shift_m"], np.subtract(center, reference))
        self.assertTrue(result["release_check"]["ready"])
        self.assertIn("chasen_release_in_bowl", dict(self.calls))

    def test_only_whisk_transport_is_half_speed(self):
        self.load_chasenput()
        center = self.config["chasen_placement"]["reference_bowl_center"]["xyz_m"]
        with patch.dict(self.config["reference_travel_pacing"], speed_overrides=[]):
            self.replay(center)
            old = self.segment_times
        self.replay(center)
        for phase in ("chasen_carry", "chasen_present", "chasen_above_bowl", "chasen_release_in_bowl", "chasen_retreat"):
            factor = 2 if phase in ("chasen_carry", "chasen_present", "chasen_above_bowl") else 1
            np.testing.assert_allclose(self.segment_times[phase], old[phase]*factor, atol=1e-9)

    def test_chasenput_height_and_delayed_roll(self):
        self.load_chasenput()
        ref = self.config["chasen_placement"]["reference"]
        adjusted = taught.asset({"reference": ref}, "trajectory.npz")["commands"]
        with np.load("/kata/library/references/chasenput-8-raised10-delay300/trajectory.npz") as prior:
            baseline = prior["commands"]
        np.testing.assert_allclose(adjusted[780:1161, 5] - baseline[780:1161, 5], np.deg2rad(10.), atol=1e-6)
        parent = taught.bundle({"reference": ref})["derived_from"]
        original = taught.asset({"reference": dict(ref, library_bundle=parent["library_bundle"],
                                                   bundle_sha256=parent["bundle_sha256"])}, "trajectory.npz")["commands"]
        mpa = bowl_placement.KAINA_COMMAND_NAMES.index("right_thumb_mpa")
        expected = original.copy()
        expected[1100:, mpa] = original[1100, mpa]
        np.testing.assert_array_equal(adjusted[:, 7:], expected[:, 7:])
        np.testing.assert_allclose(adjusted[600:616, 4], original[600, 4])
        np.testing.assert_allclose(adjusted[615:831, 4], original[600:816, 4])
        np.testing.assert_allclose(adjusted[946:, 4], original[946:, 4])
        for i in (495, 540, 600, 780, 946, 1160, 1240):
            delta = self.solver.forward(adjusted[i])[0,:3,3]-self.solver.forward(original[i])[0,:3,3]
            np.testing.assert_allclose(delta, [0, 0, .010], atol=.0001)

    def test_chasenput_continuity_and_recorded_opening(self):
        from kata.trajectory.catchreal_fingers import finger_commands
        self.load_chasenput()
        rule = self.config["chasen_placement"]
        self.assertNotIn("motion_edit", rule)
        ref = rule["reference"]
        self.assertEqual((ref["session"], ref["episode"]), ("chasenput", 8))
        recorded = taught.asset({"reference": ref}, "trajectory.npz")["commands"]
        closed = self.commands[1793].copy()
        closed[7:19] = finger_commands(self.config["chasen_dp3"]["closure"]["finger_recording"])[-1]
        lift, clock, indices = taught_replay.measured_whisk_lift(
            taught.whisk_lift_reference(self.config), self.commands, closed)
        np.testing.assert_allclose(lift[0], closed)
        np.testing.assert_allclose(lift[-1,:7], recorded[540,:7])
        self.assertAlmostEqual(clock[-1], 1.5)
        self.assertEqual(len(indices), 48)
        self.commands[1840] = lift[-1]
        self.replay(rule["reference_bowl_center"]["xyz_m"])
        stages = dict(self.calls)
        previous = lift[-1]
        for label in ("chasen_carry", "chasen_present", "chasen_above_bowl",
                      "chasen_release_in_bowl", "chasen_retreat"):
            rows = stages[label]
            np.testing.assert_allclose(rows[0], previous, atol=1e-8)
            self.assertTrue(np.all(np.diff(self.segment_times[label]) > 0))
            if label in ("chasen_carry", "chasen_present", "chasen_above_bowl"):
                np.testing.assert_allclose(rows[:,7:19]-closed[7:19], 0., atol=1e-8)
            previous = rows[-1]
        np.testing.assert_allclose(stages["chasen_release_in_bowl"][-1,:19], recorded[1160,:19], atol=1e-8)
        pull = stages["chasen_retreat"][:76]
        mpa = bowl_placement.KAINA_COMMAND_NAMES.index("right_thumb_mpa")
        np.testing.assert_allclose(stages["chasen_retreat"][:250, mpa], recorded[1100, mpa], atol=1e-8)
        poses = np.stack([self.solver.forward(q)[0] for q in pull])
        np.testing.assert_allclose(poses[-1,:3,3]-poses[0,:3,3], [-.05,0.,0.], atol=.0002)
        np.testing.assert_allclose(poses[:,1:3,3]-poses[0,1:3,3], 0., atol=.0002)
        self.assertLess(Rotation.from_matrix(poses[:,:3,:3] @ poses[0,:3,:3].T).magnitude().max(), .003)
        np.testing.assert_allclose(pull[:,7:]-pull[0,7:], 0., atol=1e-8)
        np.testing.assert_allclose(previous, self.commands[2120])
        self.assertEqual(self.report["teaching"]["source_release_frame"], 946)

    def test_v23_releases_from_measured_palm_pose_alone(self):
        from kata.tasks import TaskCatalog
        config = TaskCatalog(Path("/kata/library")).profile_config("sadocompletev2.3", "sadocomplete")
        rule = config["chasen_placement"]
        rule.update(minimum_rim_clearance_m=1., palm_rim_clearance_m=1.)
        with patch.object(self, "config", config):
            result = self.replay(rule["reference_bowl_center"]["xyz_m"], stale_whisk=True, bristle_end=0)
        check = result["chasen_placement"]["release_check"]
        self.assertTrue(check["ready"])
        self.assertGreaterEqual(check["dwell_ns"], 200_000_000)
        self.assertIn("chasen_release_in_bowl", [name for name, _ in self.calls])

    def test_v22_places_from_the_bowl_center_and_taught_release(self):
        from kata.tasks import TaskCatalog
        self.use_higher_grip()
        config = TaskCatalog(Path("/kata/library")).profile_config("sadocompletev2.2", "sadocomplete")
        rule = config["chasen_placement"]
        bag = taught.asset({"reference": rule["reference"]}, "trajectory.npz")
        frame = dict(rule["reference"]["frame_pairs"])[rule["release_frame"]]
        palm = self.solver.forward(bag["commands"][frame])[0]
        recorded_center = np.asarray(rule["reference_bowl_center"]["xyz_m"])
        np.testing.assert_allclose(palm[:3, 3] - recorded_center, [-.152111490, -.071265040, .085436681], atol=1e-8)
        # First case: body center from step 17 of run 60fe5345, which later stopped on the rim in step 19.
        cases = [([.228480764, .008593448, -.401071787], None),
                 ([.234462909, -.027801066, -.399714795], dict(xyz_m=[0., 0., 0.], radius_m=.001))]
        for center, incidental_rim in cases:
            with self.subTest(center=center), patch.object(self, "config", config):
                result = self.replay(center, bounds_available=False, rim=bool(incidental_rim),
                                     measured_opening=incidental_rim, stale_whisk=True, bristle_end=0)
                names = [name for name, _ in self.calls]
                self.assertIn("observe-grasp-bowl", names)
                self.assertNotIn("observe-grasp-utensil", names)
                self.assertIn("chasen_release_in_bowl", names)
                self.assertIn("chasen_retreat", names)
                report = result["chasen_placement"]
                self.assertTrue(report["release_check"]["ready"])
                self.assertEqual(report["held_whisk"]["source"], "teaching")
                self.assertEqual(report["held_whisk"]["landmark_ns"], self.landmarks["release"]["stamp_ns"])
                anchor = report["placement_anchor"]
                self.assertEqual(anchor["landmark"], "bowl_center")
                self.assertEqual(anchor["radius_source"], "teaching")
                np.testing.assert_allclose(anchor["target_ee_from_center_m"], palm[:3, 3] - recorded_center, atol=1e-8)
                np.testing.assert_allclose(report["target_ee_xyz_m"], center + (palm[:3, 3] - recorded_center), atol=1e-8)

    def test_right_palm_follows_plastic_teaching_and_fingers_open_at_its_release(self):
        self.use_higher_grip()
        rule = self.config["chasen_placement"]
        bag = taught.asset({"reference": rule["reference"]}, "trajectory.npz")
        recorded = self.solver.forward(bag["commands"][830])[0]
        anchor = np.array(self.landmarks["bowl"]["xyz_m"])
        for shift in (np.zeros(3), np.array([-.031, -.056, -.017])):
            center = (anchor + shift - [0, 0, .024]).tolist()
            with self.subTest(shift=shift):
                result = self.replay(center)["chasen_placement"]
                np.testing.assert_allclose(result["target_ee_xyz_m"], recorded[:3, 3] + shift, atol=1e-9)
                np.testing.assert_allclose(result["target_ee_from_bowl_m"], [-.141382510, -.063289094, .052368274], atol=1e-8)
                self.assertEqual(result["teaching"]["source_release_frame"], 830)
                self.assertEqual(result["teaching"]["session"], "tyasencatch")
                self.assertTrue(result["release_check"]["ready"])
                self.assertGreater(result["release_check"]["observed_ns"], result["release_whisk"]["monotonic_ns"])
                rows = dict(self.calls)
                for phase in ("chasen_carry", "chasen_present", "chasen_above_bowl"):
                    fingers = rows[phase][:, RIGHT_FINGERS]
                    np.testing.assert_array_equal(fingers, np.broadcast_to(rows["chasen_carry"][0, RIGHT_FINGERS], fingers.shape))
                np.testing.assert_array_equal(rows["chasen_release_in_bowl"][-1, RIGHT_FINGERS],
                                              bag["commands"][915, RIGHT_FINGERS])
                np.testing.assert_array_equal(rows["chasen_retreat"][0], rows["chasen_release_in_bowl"][-1])
                retreat_frame = 2070
                np.testing.assert_array_equal(rows["chasen_retreat"][retreat_frame-rule["opened_frame"], :19],
                                              self.commands[retreat_frame, :19])
                self.assertAlmostEqual(self.times[rule["release_frame"]] - self.times[rule["bowl_observe_frame"]], 4.9)

    def test_inverted_whisk_or_unmeasured_rim_keeps_the_grip(self):
        self.use_higher_grip()
        center = (np.array(self.landmarks["bowl"]["xyz_m"]) - [0, 0, .024]).tolist()
        for options, error in ((dict(bristle_end=-1), GraspNotConverged), (dict(rim=False), ObservationUnavailable)):
            with self.subTest(options=options), self.assertRaises(error):
                self.replay(center, **options)
            self.assertNotIn("chasen_release_in_bowl", dict(self.calls))


class LegacyChasenPlacementTest(ChasenPlaybackCase):
    legacy = True

    def test_measured_bristles_extend_past_the_112_mm_bowl_opening(self):
        for center in ([.277, -.013, -.404], [.293, .026, -.402]):
            with self.subTest(center=center):
                with self.assertRaisesRegex(GraspNotConverged, "開口内の水平余裕"):
                    self.replay(center, bowl_half_width_m=.056)
                check = self.report["release_check"]
                self.assertTrue(check["stable"])
                self.assertLess(check["opening_margin_m"], 0.)
                self.assertIn("release_whisk", self.report)
                self.assertNotIn("chasen_release_in_bowl", dict(self.calls))

    def test_releases_over_the_measured_bowl_with_the_arm_held_through_opening(self):
        rule = self.config["chasen_placement"]
        for center in ([.277, -.013, -.404], [.293, .026, -.402]):
            with self.subTest(center=center):
                result = self.replay(center, bowl_half_width_m=.060)
                self.assertEqual([name for name, _ in self.calls], [
                    "chasen_carry", "observe-grasp-bowl", "chasen_present", "observe-grasp-utensil",
                    "chasen_above_bowl", "chasen_release_in_bowl", "chasen_retreat",
                ])
                segments = dict(self.calls)
                fingers = segments["chasen_carry"][0, RIGHT_FINGERS]
                for name in ("chasen_carry", "chasen_present", "chasen_above_bowl"):
                    rows = segments[name]
                    np.testing.assert_array_equal(rows[:, RIGHT_FINGERS], np.tile(fingers, (len(rows), 1)))
                opening = segments["chasen_release_in_bowl"]
                np.testing.assert_array_equal(opening[0], segments["chasen_above_bowl"][-1])
                np.testing.assert_array_equal(opening[:, :7], np.tile(opening[0, :7], (len(opening), 1)))
                np.testing.assert_array_equal(opening[-1, RIGHT_FINGERS], self.commands[result["last_frame"], RIGHT_FINGERS])
                np.testing.assert_array_equal(segments["chasen_retreat"][-1], self.commands[result["last_frame"]])
                report = result["chasen_placement"]
                check = report["release_check"]
                np.testing.assert_allclose(self.solver.forward(segments["chasen_present"][-1])[0, :3, 3],
                                           self.palms[rule["whisk_observe_frame"], 0, :3, 3] + report["bowl_shift_m"],
                                           atol=.002)
                self.assertEqual(report["reference_approach"], rule["reference_approach"])
                self.assertTrue(check["ready"])
                self.assertGreaterEqual(check["dwell_ns"], 200_000_000)
                self.assert_taught_goal(report)
                self.assertLessEqual(check["ee_position_error_m"], rule["ee_position_tolerance_m"])
                self.assertLessEqual(check["ee_rotation_error_rad"], rule["ee_rotation_tolerance_rad"])
                self.assertGreaterEqual(check["opening_margin_m"], 0.)
                self.assertTrue(check["bristles_down"])
                self.assertLess(check["horizontal_error_m"], report["estimated_opening_radius_m"])

    def assert_taught_goal(self, report):
        # Independent FK of the frame 2080 joint feedback relative to the frame 1950 D435 rim.
        expected = [-.105129777, -.113670537, .129530455]
        np.testing.assert_allclose(report["target_ee_from_bowl_m"], expected, atol=1e-8, rtol=0.)
        np.testing.assert_allclose(report["reference_release"]["ee_from_bowl_m"], expected, atol=1e-8, rtol=0.)
        rotation = Rotation.from_quat([-.313670926, .219020426, .841879014, -.380631487])
        target = Rotation.from_quat(report["target_ee_quaternion_xyzw"])
        self.assertLess((target.inv() * rotation).magnitude(), 1e-8)

    def test_stale_whisk_or_missing_bristle_end_holds_the_grip(self):
        for options in (dict(stale_whisk=True), dict(bristle_end=None)):
            with self.subTest(options=options), self.assertRaises(ObservationUnavailable):
                self.replay([.277, -.013, -.404], **options)
            self.assertEqual(self.calls[-1][0], "observe-grasp-utensil")

    def test_logged_offset_warns_on_pose_error_and_holds_for_bristles_outside_the_opening(self):
        trace = json.loads((Path(__file__).parent / "fixtures/chasen-placement-offset-step4.json").read_bytes())

        def frozen_recorded_feedback(stage, sent):
            q = sent.copy()
            q[:7] = trace["right_arm"][stage]["measured_rad"]
            return q

        with self.assertRaisesRegex(GraspNotConverged, "開口内の水平余裕"):
            self.replay(trace["bowl_xyz_m"], trace=trace, measure=frozen_recorded_feedback)
        self.assert_taught_goal(self.report)
        check = self.report["release_check"]
        self.assertAlmostEqual(np.linalg.norm(check["ee_from_bowl_m"][:2]), .059433, places=5)
        self.assertGreater(check["ee_position_error_m"], .08)
        self.assertTrue(check["stable"])
        self.assertTrue(check["warning"])
        self.assertTrue(check["bristles_down"])
        self.assertAlmostEqual(check["opening_margin_m"], -.030030, places=5)
        self.assertEqual(self.calls[-1][0], "observe-grasp-utensil")
        self.assertNotIn("chasen_release_in_bowl", dict(self.calls))

    def test_translates_every_frame_and_preserves_the_measured_approach_side(self):
        rule = self.config["chasen_placement"]
        first, last = rule["whisk_observe_frame"], rule["release_frame"]
        reference = bowl_placement._measured_whisk_path(self.config, self.commands, self.solver)
        self.assertEqual(len(reference), 31)
        np.testing.assert_allclose(rule["reference_approach"]["ee_from_bowl_m"], reference[0, :3, 3], atol=1e-8)
        rotation = Rotation.from_quat(rule["reference_approach"]["ee_quaternion_xyzw"])
        self.assertLess((rotation.inv() * Rotation.from_matrix(reference[0, :3, :3])).magnitude(), 1e-8)
        self.assertGreater(np.linalg.norm(reference[0, :3, 3] - reference[-1, :3, 3]), .019)
        for center in ([.277, -.013, -.404], [.293, .026, -.402]):
            with self.subTest(center=center):
                report = self.replay(center, bowl_half_width_m=.060)["chasen_placement"]
                segments = dict(self.calls)
                rows = segments["chasen_above_bowl"]
                np.testing.assert_array_equal(segments["chasen_present"][-1], rows[0])
                opening = np.r_[center[:2], center[2] + .024]
                for idx, (row, recorded, measured) in enumerate(zip(
                        rows, self.commands[first:last+1], self.measured_arm, strict=True)):
                    pose = self.solver.forward(row)[0]
                    sent_ref = self.palms[first+idx, 0]
                    self.assertLessEqual(np.linalg.norm(pose[:3, 3] - sent_ref[:3, 3] - report["bowl_shift_m"]),
                                         self.config["ik"]["position_tolerance_m"])
                    self.assertLessEqual(Rotation.from_matrix(pose[:3, :3].T @ sent_ref[:3, :3]).magnitude(),
                                         self.config["ik"]["rotation_tolerance_rad"])
                    loaded = row.copy()
                    loaded[:7] += measured - recorded[:7]
                    actual = self.solver.forward(loaded)[0]
                    self.assertLessEqual(np.linalg.norm(actual[:3, 3] - opening - reference[idx, :3, 3]),
                                         rule["ee_position_tolerance_m"])
                    self.assertLessEqual(Rotation.from_matrix(actual[:3, :3].T @ reference[idx, :3, :3]).magnitude(),
                                         rule["ee_rotation_tolerance_rad"])

    def test_logged_grips_cannot_move_the_palm_to_center_or_trigger_release(self):
        fixture_dir = Path(__file__).parent / "fixtures"
        for name in ("chasen-placement-step4.json", "chasen-placement-offset-step4.json"):
            trace = json.loads((fixture_dir / name).read_bytes())

            def measure(stage, sent):
                sample = trace["right_arm"].get(stage, trace["right_arm"]["chasen_above_bowl"])
                q = sent.copy()
                q[:7] += np.asarray(sample["measured_rad"]) - sample["command_rad"]
                if name == "chasen-placement-step4.json" and stage != "chasen_present":
                    # Both original out-of-range wrist commands stopped at about -28 degrees.
                    q[6] = max(sent[6], sample["measured_rad"][6])
                return q

            first_approach = None
            # The old depth reports recorded an unsigned axis. Check both possible bristle ends.
            for sign in (-1, 1):
                with self.subTest(name=name, sign=sign):
                    with self.assertRaisesRegex(GraspNotConverged, "開口内の水平余裕"):
                        self.replay(trace["bowl_xyz_m"], measure=measure, trace=trace, bristle_end=sign)
                    self.assert_taught_goal(self.report)
                    check = self.report["release_check"]
                    self.assertLessEqual(check["ee_position_error_m"], self.config["chasen_placement"]["ee_position_tolerance_m"])
                    self.assertLess(check["opening_margin_m"], 0.)
                    self.assertFalse(check["ready"])
                    segments = dict(self.calls)
                    self.assertNotIn("chasen_release_in_bowl", segments)
                    self.assertIn("release_whisk", self.report)
                    rows = segments["chasen_above_bowl"]
                    if first_approach is not None:
                        np.testing.assert_array_equal(rows, first_approach)
                    first_approach = rows
                    lo, hi = self.report["wrist_yaw_command_range_rad"]
                    for stage, rows in self.calls:
                        if stage in ("chasen_present", "chasen_above_bowl", "chasen_ee_align"):
                            self.assertGreaterEqual(rows[:, 6].min(), lo - 1e-9)
                            self.assertLessEqual(rows[:, 6].max(), hi + 1e-9)
                            np.testing.assert_array_equal(rows[:, RIGHT_FINGERS],
                                                          np.tile(segments["chasen_carry"][0, RIGHT_FINGERS], (len(rows), 1)))

    def test_partial_tracking_warns_without_correcting_a_stationary_safe_release(self):
        initial = None

        def measure(stage, sent):
            nonlocal initial
            if stage == "chasen_present":
                return self.taught_feedback(stage, sent)
            if initial is None:
                initial = sent.copy()
            q = self.taught_feedback(stage, initial + .5 * (sent - initial))
            q[0] -= .085
            return q

        report = self.replay([.277, -.013, -.404], measure=measure)["chasen_placement"]
        check = report["release_check"]
        self.assertTrue(check["stable"])
        self.assertTrue(check["ready"])
        self.assertTrue(check["warning"])
        self.assertNotIn("ee_corrections", report)
        self.assertNotIn("chasen_ee_align", dict(self.calls))

    def test_a_new_depth_sample_can_confirm_the_bristles_without_moving_the_palm(self):
        result = self.replay([.277, -.013, -.404], bowl_half_width_m=.060, carry_slip=[.034, 0., 0.])["chasen_placement"]
        self.assert_taught_goal(result)
        self.assertLess(result["before_release_observation"]["opening_margin_m"], 0.)
        self.assertTrue(result["release_check"]["ready"])
        self.assertGreater(result["release_check"]["observed_ns"], result["release_whisk"]["monotonic_ns"])
        np.testing.assert_array_equal(result["before_release_observation"]["ee_from_bowl_m"],
                                      result["release_check"]["ee_from_bowl_m"])
        self.assertEqual([name for name, _ in self.calls][-4:],
                         ["chasen_above_bowl", "observe-grasp-utensil", "chasen_release_in_bowl", "chasen_retreat"])

    def test_unresponsive_alignment_leaves_the_fingers_closed(self):
        stopped = None

        def measure(stage, sent):
            nonlocal stopped
            if stage == "chasen_above_bowl":
                stopped = self.taught_feedback(stage, sent)
                stopped[0] += .07
            return self.taught_feedback(stage, sent) if stopped is None else stopped

        with self.assertRaises(GraspNotConverged):
            self.replay([.277, -.013, -.404], measure=measure)
        names = [name for name, _ in self.calls]
        self.assertEqual(names.count("chasen_ee_align"), 1)
        self.assertNotIn("chasen_release_in_bowl", names)
