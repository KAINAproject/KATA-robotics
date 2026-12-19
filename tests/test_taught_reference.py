import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kata import taught
from kata.detection import ObservationUnavailable
from kata.grasp_geometry import bowl_kinematics, grasp_windows
from kata.skill_dialog import SkillJob
from kata.tasks import TaskCatalog
from kata.trajectory import reference_ik, taught_replay


class TaughtReferenceTest(unittest.TestCase):
    def test_saved_kettle_reference_splices_only_the_left_arm(self):
        catalog = TaskCatalog(Path("/kata/library"))
        config = json.loads(catalog.profiles["sadocomplete"].read_bytes())
        pin = {
            "library_bundle": "tea-ceremony-long-horizon-fetch-kettle",
            "session": "20261210T133857Z-2d4ca058_tea_ceremony_long_horizon_fetch_kettle",
            "episode": 0,
            "fps": 50,
            "bundle_sha256": "cef2bf5bde36f65f38ca48fa9b5c153b7f798fd3acc0c9230b23441d30ef325d",
            "frame_pairs": [
                [330, 0], [360, 60], [419, 141], [510, 425], [520, 460], [530, 500],
                [580, 610], [610, 715], [630, 825], [700, 905], [755, 1015], [770, 1055], [780, 1100],
            ],
            "blend_in_frames": 25,
            "blend_out_frames": 10,
        }
        base = taught.trajectory(config)
        config["grasps"]["kettle"]["arm_reference"] = pin
        self.assertNotIn(pin["library_bundle"], catalog.tasks)
        recording = taught.asset({"reference": pin}, "trajectory.npz")
        effective = taught.trajectory(config)
        commands = effective["commands"]
        np.testing.assert_array_equal(effective["time_s"], base["time_s"])
        self.assertEqual(commands.shape, (2673, 38))
        arm = taught_replay.ARM_INDICES[1]
        np.testing.assert_array_equal(np.delete(commands, arm, axis=1), np.delete(base["commands"], arm, axis=1))
        np.testing.assert_array_equal(commands[:331], base["commands"][:331])
        np.testing.assert_array_equal(commands[780:], base["commands"][780:])
        source_frames = dict(pin["frame_pairs"])
        for ceremony in (419, 520, 610, 700, 755, 770):
            source = source_frames[ceremony]
            np.testing.assert_array_equal(commands[ceremony, arm], recording["commands"][source, arm])
            self.assertGreater(np.max(np.abs(commands[ceremony, arm] - base["commands"][ceremony, arm])), .1)
        legacy = dict(config, grasps={})
        np.testing.assert_array_equal(taught.trajectory(legacy)["commands"], base["commands"])

    def test_kettle_plan_uses_the_ceremony_left_arm_through_release(self):
        from tempfile import TemporaryDirectory
        cfg = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        recording = taught.asset(cfg, "trajectory.npz")["commands"]
        arm = taught_replay.ARM_INDICES[1]
        for mode in ("live", "recorded"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp, patch.object(taught_replay, "step_dir", return_value=Path(tmp)):
                taught_replay.prepare(dict(mode=mode, step=1), cfg)
                with np.load(Path(tmp) / "plan/trajectory.npz") as plan:
                    np.testing.assert_array_equal(plan["commands"][:, arm], recording[:, arm])

    def test_caddy_plan_holds_right_thumb_mpf_open_through_release(self):
        from tempfile import TemporaryDirectory
        config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        recording = taught.asset(config, "trajectory.npz")
        joint = recording["names"].tolist().index("right_thumb_mpf")
        native = recording["commands"]
        for mode in ("live", "recorded"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp, patch.object(
                    taught_replay, "step_dir", return_value=Path(tmp)):
                job = dict(mode=mode, step=1)
                taught_replay.prepare(job, config)
                _, commands, _, _ = taught_replay.load(job, config)
                thumb = commands[:, joint]
                np.testing.assert_array_equal(thumb[2120:2416], 0.0)
                self.assertTrue(np.all(np.diff(thumb[2415:2421]) > 0))
                # The whisk handoff blends the final measured thumb into the caddy's open thumb.
                whisk = config["chasen_placement"]["reference"]
                bag = taught.asset({"reference": whisk}, "trajectory.npz")["commands"]
                frames = np.arange(2100, 2120)
                ticks = np.interp(frames, *np.asarray(whisk["frame_pairs"]).T)
                weight = np.minimum(1., (2120 - frames) / whisk["blend_out_frames"])
                expected = (weight**2 * (3 - 2*weight)) * np.interp(ticks, np.arange(len(bag)), bag[:, joint])
                np.testing.assert_allclose(thumb[2100:2120], expected)
                np.testing.assert_array_equal(thumb[2420:], native[2420:, joint])
                np.testing.assert_array_equal(np.delete(commands[2120:], joint, axis=1),
                                              np.delete(native[2120:], joint, axis=1))

    def test_v31_grasp_entries_match_replayed_palms_with_current_wrist_pitch(self):
        catalog = TaskCatalog(Path("/kata/library"))
        config = catalog.profile_config("sadocompletev3.1", "sadocomplete")
        self.assertEqual(bowl_kinematics()["wrist_pitch_signs"], {"right": -1, "left": 1})
        self.assertNotIn("trajectory_prefix", config)
        commands = taught.trajectory(config)["commands"]
        solver = taught_replay.TablePinocchioIK(np.eye(4), config["ik"])
        windows = grasp_windows(taught.grasp_profile(config, "live"), taught.ROOT)
        self.assertEqual({name: spec["start_frame"] for name, spec in windows.items()},
                         {"right-cup": 67, "kettle": 411, "left-cup": 867, "chakin": 1369, "chasen": 1674})
        for name, spec in windows.items():
            with self.subTest(name=name):
                hand = ("right", "left").index(spec["side"])
                rows = commands[spec["approach_frame"]:spec["start_frame"] + 1]
                if "measured_reference" in spec:
                    self.assertIsNone(spec.get("alternate_grasp"))
                    grasp = solver.forward(commands[spec["grasp_frame"]])[hand, :3, 3]
                    np.testing.assert_allclose(grasp, spec["grasp_xyz_m"], atol=1e-8, rtol=0)
                palms = np.stack([solver.forward(q)[hand, :3, 3] for q in rows])
                distances = np.linalg.norm(palms - spec["grasp_xyz_m"], axis=1)
                self.assertTrue(np.all(distances[:-1] > spec["entry_radius_m"]))
                self.assertLessEqual(distances[-1], spec["entry_radius_m"])

    def test_complete_episode_and_skills(self):
        library = Path("/kata/library")
        config = json.loads((library / "profiles/sadocomplete.json").read_text())
        info = taught.bundle(config)
        self.assertEqual((info["session"], info["episode"], len(info["parts"])), ("sadoCompletev0.1", 6, 5))
        self.assertLess(max(info["max_gap_ns"].values()), 100_000_000)
        data = taught.asset(config, "trajectory.npz")
        self.assertEqual(data["commands"].shape, (2673,38))
        self.assertEqual(float(data["time_s"][-1]), 267.2)
        catalog = TaskCatalog(library)
        task = catalog.tasks["sadocomplete"]
        self.assertIn("teaching_events", task)
        self.assertNotIn("steps", task)
        with self.assertRaisesRegex(ValueError, "Qwen"):
            catalog.steps("sadocomplete", "start")
        self.assertEqual({k:s["side"] for k,s in config["grasps"].items()},
                         {"right-cup":"right","kettle":"left","left-cup":"left","chakin":"right","chasen":"right"})
        for spec in grasp_windows(config,taught.ROOT).values():
            data = taught.arrays(spec["wrist_path"],spec["wrist_sha256"])
            stamps = data["stamps"]
            self.assertEqual(data["joints"].shape, (len(stamps),38))
            self.assertTrue(np.all(np.diff(stamps)>0))
            self.assertEqual(data["offsets"][-1],len(data["jpegs"]))
            for frame in (spec["start_frame"],spec["grasp_frame"],spec["recorded_until_frame"]):
                tick = info["origin_ns"] + frame * (10**9//info["fps"])
                self.assertLessEqual(np.abs(stamps-tick).min(),50_000_000)
        # Prior runs use the wrist windows and detector contract saved in their profile.
        from kata.observations import recorded_cup_history
        old = dict(config, grasps={k:dict(s,start_frame=s["recorded_from_frame"]) for k,s in config["grasps"].items()})
        for name in ("right-cup","left-cup"):
            first = old["grasps"][name]["start_frame"]
            pair = recorded_cup_history(old, name, first, 0)
            fresh = recorded_cup_history(old, name, first, pair[-1].monotonic_ns+1)
            self.assertGreater(fresh[-1].monotonic_ns, pair[-1].monotonic_ns)
            self.assertTrue(75_000_000 <= pair[1].monotonic_ns-pair[0].monotonic_ns <= 125_000_000)
            self.assertEqual(pair[1].joints.shape,(38,))
        self.assertEqual(catalog.steps("sadocomplete", "home")[0]["profile"], "sadocomplete")

    def test_reference_rejoins_the_command_actually_sent_by_dp(self):
        commands = np.zeros((12,38))
        commands[:,1] = np.arange(12)*.02
        times = np.arange(12)*.1
        last = commands[4].copy()
        last[0] = .3
        config = dict(grasps={"kettle":{"start_frame":2,"end_frame":4}}, rejoin_frames=3)
        job = dict(args={"after":"kettle"}, inputs={"last_motion_receipt":{"frame":4,"command":last.tolist()}})
        motion = Mock()
        with patch.object(taught_replay, "load", return_value=(None,commands,times,None)), \
             patch.object(taught_replay.RemoteMotion, "for_skill", return_value=motion), \
             patch.object(taught_replay, "boundary_result"):
            taught_replay.replay(job, config, None)
            _, played, stamps = motion.segment.call_args.args
            np.testing.assert_array_equal(played[0], last)
            np.testing.assert_array_equal(played[3:], commands[7:])
            np.testing.assert_array_equal(stamps, times[4:])
            self.assertTrue(np.all(np.diff(played[:4,0]) < 0))
            job["inputs"]["last_motion_receipt"]["frame"] = 3
            with self.assertRaisesRegex(ValueError, "handoff frames"):
                taught_replay.replay(job, config, None)
            job["args"] = {}
            with self.assertRaisesRegex(ValueError, "DP interval"):
                taught_replay.replay(job, config, None)
            self.assertEqual(motion.segment.call_count, 1)

    def test_live_left_cup_opens_mpa_on_approach_and_rejoins_the_carry_angle(self):
        config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        recording = taught.asset(config, "trajectory.npz")
        joint = recording["names"].tolist().index("left_thumb_mpa")
        windows = grasp_windows(config, taught.ROOT)
        grasp = windows["left-cup"]
        approach, contact = grasp["approach_frame"], grasp["end_frame"]
        blend = config["rejoin_frames"]
        planned = taught_replay.cup_thumb_mpa(recording["commands"], config, windows)
        rule = config["cup_pick"]["live_thumb_mpa"]["left"]
        opened = rule.pop("approach_angle_rad")
        held = rule["angle_rad"]
        previous = taught_replay.cup_thumb_mpa(recording["commands"], config, windows)

        self.assertLess(opened, held)
        self.assertLessEqual(approach + blend, grasp["start_frame"])
        thumb = planned[:, joint]
        self.assertTrue(np.all(np.diff(thumb[approach:approach+blend+1]) < 0))
        np.testing.assert_array_equal(thumb[approach+blend:contact+1], opened)
        self.assertTrue(np.all(np.diff(thumb[contact:contact+blend+1]) > 0))
        np.testing.assert_array_equal(thumb[contact+blend:rule["release_frame"]+1], held)
        np.testing.assert_array_equal(planned[:approach+1], previous[:approach+1])
        np.testing.assert_array_equal(planned[contact+blend:], previous[contact+blend:])
        np.testing.assert_array_equal(np.delete(planned, joint, axis=1), np.delete(previous, joint, axis=1))

    def test_live_right_grasp_replays_cup_fingers_after_both_thumb_joints_stop(self):
        from tempfile import TemporaryDirectory
        from uuid import uuid4
        from kata import modules
        from kata.detection import RunSignal
        from kata.trajectory.cup_fingers import RIGHT_FINGERS

        config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        donor = reference_ik.load_reference(reference_ik.load_config(Path("/kata/library/profiles/sadocupyakan-v2.json")))
        pick = donor.phases[0]
        goal = donor.joints[pick.hold_until]
        names = taught.asset(config, "trajectory.npz")["names"].tolist()
        cm, mpa, mpf = [names.index("right_thumb_" + j) for j in ("cm", "mpa", "mpf")]
        uid = str(uuid4())
        req = dict(run_id=uid, mode="live", step=5, args=dict(first_frame=110, last_frame=150), inputs=dict(plan=1))
        calls = []
        readings = []
        def ask(skill, **args):
            if skill == "read-joints":
                calls.append(("feedback", None))
                return dict(stamp=len(calls)*20_000_000, joints=readings.pop(0).tolist())
            self.assertEqual(skill, "play-motion")
            rows = np.asarray(args["commands"])
            calls.append((args["label"], rows))
            return dict(done=True, command=rows[-1].tolist(), sent_ns=len(calls))
        job = SkillJob(req, ask)
        with (TemporaryDirectory() as tmp, patch.object(modules, "RUNS", Path(tmp)),
              patch.object(modules, "MODE", "live")):
            plan_job = dict(req, step=1)
            modules.step_dir(plan_job).mkdir(parents=True)
            modules.step_dir(job).mkdir()
            taught_replay.prepare(plan_job, config)
            report, commands, _, _ = taught_replay.load(job, config)
            source = report["right_cup_grasp"]
            self.assertEqual(source["frame"], 110)
            self.assertEqual(source["source_frames"], [pick.commit, pick.hold_until])
            np.testing.assert_array_equal(source["fingers"], donor.joints[pick.commit:pick.hold_until+1, RIGHT_FINGERS])
            start = commands[77].copy()
            start[0] += .02  # The DP command can differ from the teaching arm.
            req["inputs"].update(last_motion_receipt=dict(frame=110, command=start.tolist(), sent_ns=1),
                                 io=dict(ready=True))
            mpf_only = start.copy()
            mpf_only[mpf] = goal[mpf]
            mpf_only[cm] = goal[cm] - np.deg2rad(6)
            readings.extend([mpf_only] + [goal]*16)
            with patch("kata.trajectory.kettle_return.monotonic_ns", lambda: len(calls)*20_000_000):
                result = taught_replay.replay(job, config, RunSignal())
            self.assertEqual([label for label, _ in calls],
                             ["right_thumb_mpf_close"] + ["feedback"]*17 + ["right_cup_fingers_close", "taught_reference"])
            flex, grip, carry = [rows for name, rows in calls if name != "feedback"]
            np.testing.assert_array_equal(flex[0], start)
            np.testing.assert_allclose(flex[:, mpa], np.full(len(flex), start[mpa]))
            np.testing.assert_array_equal(flex[-1, [mpf, cm]], goal[[mpf, cm]])
            index = [names.index("right_index_" + joint) for joint in ("mp", "pip")]
            for joint in index:
                progress = (flex[:, joint] - start[joint]) / (goal[joint] - start[joint])
                thumb_progress = (flex[:, mpf] - start[mpf]) / (goal[mpf] - start[mpf])
                np.testing.assert_allclose(progress, thumb_progress)
            np.testing.assert_array_equal(grip[:, index], np.tile(goal[index], (len(grip), 1)))
            np.testing.assert_array_equal(grip[0], flex[-1])
            np.testing.assert_array_equal(grip[-1, RIGHT_FINGERS], goal[RIGHT_FINGERS])
            np.testing.assert_array_equal(np.delete(grip, RIGHT_FINGERS, axis=1),
                                          np.tile(np.delete(start, RIGHT_FINGERS), (len(grip), 1)))
            np.testing.assert_array_equal(carry[0], grip[-1])
            self.assertGreater(np.min(carry[:, mpa]), np.deg2rad(89.))
            self.assertEqual(result["last_frame"], 150)

            calls.clear()
            config["execution"]["settle_seconds"] = 0.
            with self.assertRaisesRegex(ObservationUnavailable, "MPF・CMの静止"):
                taught_replay.replay(job, config, RunSignal())
            self.assertEqual([label for label, _ in calls], ["right_thumb_mpf_close"])

    def test_live_left_cup_waits_for_thumb_before_closing_and_releasing_other_fingers(self):
        from tempfile import TemporaryDirectory
        from uuid import uuid4
        from kata import modules
        from kata.detection import RunSignal
        from policies.reference_replay.pick_place_phases import FINGER_JOINTS

        config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        recording = taught.trajectory(config)
        windows = grasp_windows(config, taught.ROOT)
        commands = taught_replay.live_thumb_commands(recording["commands"], config, windows)
        thumb = taught_replay.LEFT_THUMB
        mpa = thumb[taught_replay.LEFT_THUMB_MPA]
        other = [i for i in FINGER_JOINTS if i >= 26 and i not in thumb]
        unaffected = [i for i in range(38) if i not in thumb]
        rule = config["cup_pick"]["left_thumb_first"]
        grasp = windows["left-cup"]
        for closing, first, begin, end, last in (
                (True, grasp["grasp_frame"], grasp["grasp_frame"], grasp["recorded_until_frame"], 990),
                (False, 1160, rule["release_start_frame"], rule["released_frame"], 1330)):
            with self.subTest(closing=closing), TemporaryDirectory() as tmp:
                calls, readings = [], []
                sent = None

                def ask(skill, **args):
                    nonlocal sent
                    if skill == "read-joints":
                        calls.append(("feedback", None))
                        return dict(stamp=readings.pop(0), joints=sent[-1].tolist())
                    self.assertEqual(skill, "play-motion")
                    sent = np.asarray(args["commands"])
                    calls.append((args["label"], sent))
                    stamp = len(calls)*20_000_000
                    if args["label"].startswith("left_cup_thumb_"):
                        readings.extend(stamp + i*20_000_000 for i in range(17))
                    return dict(done=True, command=sent[-1].tolist(), sent_ns=stamp)

                job = SkillJob(dict(run_id=str(uuid4()), mode="live", step=1,
                                    args=dict(first_frame=first, last_frame=last),
                                    inputs=dict(io=dict(ready=True), last_motion_receipt=dict(
                                        frame=first, sent_ns=1, command=commands[first].tolist()))), ask)
                with (patch.object(modules, "RUNS", Path(tmp)), patch.object(modules, "MODE", "live"),
                      patch("kata.trajectory.kettle_return.monotonic_ns", lambda: (len(calls)-1)*20_000_000),
                      patch.object(taught_replay, "load", return_value=({}, commands, recording["time_s"], None))):
                    modules.step_dir(job).mkdir(parents=True)
                    result = taught_replay.replay(job, config, RunSignal())
                action = "close" if closing else "open"
                expected = ([] if closing else ["taught_reference"]) + [
                    "left_cup_thumb_" + action,
                ] + ["feedback"]*17 + ["taught_reference"]
                self.assertEqual([label for label, _ in calls], expected)
                staged, remaining = calls[-19][1], calls[-1][1]
                np.testing.assert_array_equal(staged[:, unaffected],
                                              np.tile(commands[begin, unaffected], (len(staged), 1)))
                np.testing.assert_array_equal(remaining[0], staged[-1])
                np.testing.assert_array_equal(remaining[-1, other], commands[last, other])
                self.assertGreater(np.max(abs(remaining[-1, other] - remaining[0, other])), .25)
                np.testing.assert_allclose(staged[-1, thumb if closing else [i for i in thumb if i != mpa]],
                                           commands[end, thumb if closing else [i for i in thumb if i != mpa]])
                if not closing:
                    opened = config["cup_pick"]["live_thumb_mpa"]["left"]["approach_angle_rad"]
                    self.assertAlmostEqual(staged[-1, mpa], opened)
                    np.testing.assert_array_equal(remaining[:, mpa], np.full(len(remaining), opened))
                self.assertEqual(result["outputs"]["last_motion_receipt"]["frame"], last)

    def test_live_ik_keeps_kettle_fingers_open_until_post_approach_feedback(self):
        from policies.reference_replay.pick_place_phases import FINGER_JOINTS
        from kata.trajectory import kettle_return

        config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        spec = grasp_windows(config, taught.ROOT)["kettle"]
        first, contact, last = spec["approach_frame"], spec["grasp_frame"], spec["recorded_until_frame"]+1
        fingers = FINGER_JOINTS.reshape(2, -1)[1]
        preclose = spec["preclosure_frame"]-first
        section = np.zeros((last-first+1, 38))
        section[preclose+1:, fingers] = .5
        times = np.arange(last+1)/config["reference"]["fps"]
        job = dict(mode="live", args={"ik_grasp":"kettle"})
        motion = Mock(job=job)

        def send(label, commands, times, *, first_frame):
            motion.last_receipt = dict(command=commands[-1], sent_ns=1)

        def palm(joints):
            frames = np.tile(np.eye(4), (2, 1, 1))
            frames[1, 0, 3] = joints[0]
            return frames

        def feedback(joints):
            return [(joints, i*20_000_000+2) for i in range(18)]

        motion.segment.side_effect = send
        far = section[0].copy()
        far[0] = .1
        with (patch.object(taught_replay, "TablePinocchioIK", return_value=Mock(forward=palm)),
              patch.object(kettle_return, "fresh_feedback", return_value=feedback(far)) as fresh):
            with self.assertLogs(level="WARNING"):
                taught_replay.play_ik_grasp(job, config, motion, section.copy(), times, first, last, None)
            approach, closing = motion.segment.call_args_list
            np.testing.assert_array_equal(approach.args[1][preclose:, fingers], 0.)
            np.testing.assert_array_equal(closing.args[1][-1, fingers], .5)
            self.assertEqual(motion.hold_grip_ns, 300_000_002)
            motion.hold_grip_ns = None
            motion.reset_mock()
            fresh.return_value = feedback(section[0])
            taught_replay.play_ik_grasp(job, config, motion, section, times, first, last, None)
        approach, closing = motion.segment.call_args_list
        self.assertEqual((approach.kwargs["first_frame"], closing.kwargs["first_frame"]), (first, contact))
        np.testing.assert_array_equal(approach.args[1][-1], closing.args[1][0])
        np.testing.assert_array_equal(closing.args[1][-1, fingers], .5)

    def test_live_approach_measures_depth_before_motion_and_returns_its_receipt(self):
        config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        commands = np.zeros((78, 38))
        times = np.arange(78) / 10
        receipt = dict(frame=0, command=commands[0].tolist(), sent_ns=1)
        bowl = dict(source="fixed_depth", side="right", run_id="run", frame=config["ee_frame"], monotonic_ns=2)
        events = []
        def observe(skill, *, target):
            events.append((skill, target))
            return bowl
        job = SkillJob(dict(mode="live", run_id="run", inputs={"last_motion_receipt":receipt},
                            args=dict(first_frame=0, last_frame=77, observe_bowl="right-cup")), observe)
        motion = Mock()
        motion.segment.side_effect = lambda *a, **kw: events.append(("motion", kw["first_frame"]))
        with (patch.object(taught_replay, "load", return_value=(None, commands, times, None)),
              patch.object(taught_replay.RemoteMotion, "for_skill", return_value=motion),
              patch.object(taught_replay, "boundary_result", side_effect=lambda *a: dict(outputs={}))):
            result = taught_replay.replay(job, config, None)
            self.assertEqual(events, [("observe-grasp-bowl", "right-cup"), ("motion", 0)])
            self.assertEqual(result["outputs"]["fixed_bowl"], bowl)
            bowl["monotonic_ns"] = receipt["sent_ns"]
            with self.assertRaises(ObservationUnavailable):
                taught_replay.replay(job, config, None)
            self.assertEqual(motion.segment.call_count, 1)
            job["mode"] = "recorded"
            events.clear()
            self.assertNotIn("fixed_bowl", taught_replay.replay(job, config, None)["outputs"])
            self.assertEqual(events, [("motion", 0)])

    def test_live_kettle_translates_only_left_arm_and_closes_at_sent_endpoint(self):
        cfg = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        spec = grasp_windows(taught.grasp_profile(cfg,"live"),taught.ROOT)["kettle"]
        ik = taught_replay.TablePinocchioIK(np.eye(4),cfg["ik"])
        q = taught.trajectory(cfg)["commands"]
        xyz = np.array(spec["reference_object_xyz_m"])
        delta = np.array([-.025,-.087,-.003])
        shot = dict(target="kettle",landmark="body_center",source="fixed_depth",camera="d435",frame=cfg["ee_frame"],side="left",
                    run_id="trial",xyz_m=(xyz+delta).tolist(),session_id="depth",sequence=4,monotonic_ns=20)
        ask = Mock(return_value=shot)
        job = SkillJob(dict(mode="live",run_id="trial",args={},inputs={"last_motion_receipt":{"sent_ns":10}}),ask)
        publish = self.enterContext(patch.object(taught_replay.preview, "kettle_grasp"))
        def section(a,b,start):
            palms = np.stack([ik.forward(row) for row in q[a:b+1]])
            out, changes = taught_replay.object_section(job,cfg,q[a:b+1],palms,a,b,start)
            np.testing.assert_array_equal(np.delete(out,taught_replay.ARM_INDICES[1],axis=1),
                                          np.delete(q[a:b+1],taught_replay.ARM_INDICES[1],axis=1))
            return out, palms, changes
        first, entry = spec["approach_frame"], spec["start_frame"]
        out, nominal, receipt = section(first,entry,q[first])
        self.assertEqual(receipt, {"fixed_kettle":shot})
        publish.assert_called_once_with(job, shot)

        self.assertEqual(ask.call_count,1)
        np.testing.assert_array_equal(out[0],q[330])
        actual = np.stack([ik.forward(row)[1,:3,3] for row in out[8:]])
        self.assertLessEqual(np.max(np.linalg.norm(actual-nominal[8:,1,:3,3]-delta,axis=1)),.002)
        target = np.array(spec["grasp_xyz_m"]) + delta
        np.testing.assert_allclose(actual[-1], ik.forward(q[entry])[1, :3, 3] + delta, atol=.002)
        self.assertLessEqual(np.linalg.norm(actual[-1] - target), spec["entry_radius_m"] + cfg["ik"]["position_tolerance_m"])
        # The DP can end somewhere else within its measured 30 mm tolerance.
        job["inputs"].update(receipt,last_motion_receipt={"sent_ns":30})
        goal = ik.forward(q[520])[1].copy()
        goal[:3,3] = target + [.008, 0, 0]
        dp, _ = ik.solve(goal, q[520], out[-1], 1)
        closing, nominal, lift = section(520,530,dp)
        offset = ik.forward(dp)[1,:3,3] - nominal[0,1,:3,3]
        np.testing.assert_allclose(lift["kettle_lift_offset_m"],offset)
        self.assertLessEqual(np.linalg.norm(ik.forward(closing[-1])[1,:3,3]-nominal[-1,1,:3,3]-offset),.002)
        job["inputs"].update(lift)
        carry, _, _ = section(530,542,closing[-1])
        np.testing.assert_array_equal(carry[8:],q[538:543])
        self.assertEqual(ask.call_count,1)
        job["inputs"]["fixed_kettle"] = dict(shot,target="left-cup")
        with self.assertRaises(ObservationUnavailable):
            section(520,530,dp)
        ask.return_value = dict(shot,monotonic_ns=10)
        with self.assertRaises(ObservationUnavailable):
            section(first,entry,q[first])
        publish.assert_called_once_with(job, shot)

    def test_right_utensils_translate_their_own_approach_and_close_from_sent_joints(self):
        from kata.grasp_geometry import DEPTH_LANDMARKS
        cfg = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        specs = grasp_windows(taught.grasp_profile(cfg, "live"), taught.ROOT)
        q = taught.asset(cfg, "trajectory.npz")["commands"]
        ik = taught_replay.TablePinocchioIK(np.eye(4), cfg["ik"])
        for name in ("chakin", "chasen"):
            with self.subTest(name=name):
                spec = specs[name]
                first, entry, rejoin = [spec[key] for key in ("approach_frame","start_frame","end_frame")]
                carry = spec["recorded_until_frame"] + 1 + cfg["rejoin_frames"]
                delta = np.array([-.004, .006, .003])
                shot = dict(target=name,landmark=DEPTH_LANDMARKS[name],source="fixed_depth",camera="d435",
                            frame=cfg["ee_frame"],side="right",run_id="test",session_id="one",sequence=1,
                            xyz_m=(spec["reference_object_xyz_m"]+delta).tolist(),monotonic_ns=20)
                ask = Mock(return_value=shot)
                job = SkillJob(dict(mode="live",run_id="test",args={},inputs={"last_motion_receipt":{"sent_ns":10}}),ask)
                def section(a,b,seed):
                    nominal = q[a:b+1]
                    palms = np.stack([ik.forward(row) for row in nominal])
                    actual, result = taught_replay.object_section(job,cfg,nominal,palms,a,b,seed)
                    other = np.delete(np.arange(38),taught_replay.ARM_INDICES[0])
                    np.testing.assert_array_equal(actual[:,other],nominal[:,other])
                    return actual,result
                path, receipt = section(first,entry,q[first])
                np.testing.assert_allclose(ik.forward(path[-1])[0,:3,3],ik.forward(q[entry])[0,:3,3]+delta,atol=.002)
                job["inputs"].update(receipt,last_motion_receipt={"sent_ns":30})
                goal = ik.forward(q[rejoin])[0].copy()
                goal[:3,3] += delta + [.003,0,0]
                sent,_ = ik.solve(goal, q[rejoin],path[-1],0)
                closure,lift = section(rejoin,carry,sent)
                np.testing.assert_array_equal(closure[-1],q[carry])
                np.testing.assert_allclose(lift[name+"_lift_offset_m"],ik.forward(sent)[0,:3,3]-ik.forward(q[rejoin])[0,:3,3])
                np.testing.assert_allclose(ik.forward(closure[0])[0,:3,3],ik.forward(sent)[0,:3,3],atol=.002)
                ask.assert_called_once_with("observe-grasp-utensil",target=name)
                job["inputs"]["fixed_"+name] = dict(shot,target="kettle")
                with self.assertRaises(ObservationUnavailable):
                    section(rejoin,rejoin+3,sent)
                alt = spec["alternate_grasp"]
                shot["xyz_m"] = alt["object_xyz_m"]
                job["inputs"] = {"last_motion_receipt":{"sent_ns":10}}
                shifted, receipt = section(first,entry,q[first])
                from scipy.spatial.transform import Rotation
                turn = Rotation.from_quat(alt["rotation_from_reference_xyzw"])
                expected = ik.forward(q[entry])[0].copy()
                expected[:3,3] += np.array(alt["grasp_xyz_m"])-spec["grasp_xyz_m"]
                expected[:3,:3] = turn.as_matrix() @ expected[:3,:3]
                reached = ik.forward(shifted[-1])[0]
                self.assertLessEqual(np.linalg.norm(reached[:3,3]-expected[:3,3]),cfg["ik"]["position_tolerance_m"])
                self.assertLessEqual(Rotation.from_matrix(reached[:3,:3].T @ expected[:3,:3]).magnitude(), cfg["ik"]["rotation_tolerance_rad"])
                job["inputs"].update(receipt,last_motion_receipt={"sent_ns":30})
                goal = ik.forward(q[rejoin])[0].copy()
                goal[:3,3] = alt["grasp_xyz_m"]
                goal[:3,:3] = turn.as_matrix() @ goal[:3,:3]
                sent,_ = ik.solve(goal,q[rejoin],shifted[-1],0)
                closure,lift = section(rejoin,carry,sent)
                np.testing.assert_array_equal(closure[-1],q[carry])
                self.assertIn(name+"_lift_rotation_xyzw",lift)
                actual = ik.forward(closure[0])[0]
                self.assertLessEqual(np.linalg.norm(actual[:3,3]-goal[:3,3]),cfg["ik"]["position_tolerance_m"]*2)
                self.assertLessEqual(Rotation.from_matrix(actual[:3,:3].T @ goal[:3,:3]).magnitude(),cfg["ik"]["rotation_tolerance_rad"]*2)

    def test_live_chasen_replans_unreachable_approach_before_dp(self):
        from scipy.spatial.transform import Rotation
        from policies.reference_replay.pinocchio_ik import IKError

        config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        spec = grasp_windows(taught.grasp_profile(config, "live"), taught.ROOT)["chasen"]
        first, last = spec["approach_frame"], spec["start_frame"]
        commands = taught.trajectory(config)["commands"][first:last+1]
        ik = taught_replay.TablePinocchioIK(np.eye(4), config["ik"])
        palms = np.stack([ik.forward(q) for q in commands])
        # Depth landmarks from the repeated live failures, including the 6.37 mm stop.
        for xyz in ([.5321830719709397, .016094110906124115, -.36773706138134],
                    [.5292566835880279, .017368489503860475, -.363758060336113],
                    [.515757367014885, -.007336858659982681, -.36357891499996187],
                    [.47704872608184823, -.05567029871046543, -.36288411736488346]):
            with self.subTest(xyz=xyz):
                shot = dict(target="chasen", landmark="whisk_upper_center", source="fixed_depth", camera="d435",
                            frame=config["ee_frame"], side="right", run_id="trial", session_id="one", sequence=1,
                            monotonic_ns=20, xyz_m=xyz)
                observe = Mock(return_value=shot)
                job = SkillJob(dict(mode="live", run_id="trial", args={"observe_utensil": "chasen"},
                                    inputs={"last_motion_receipt": {"sent_ns": 10}}), observe)
                offset = taught.object_offset(config, "chasen", spec, shot, "trial")
                alternate = taught.alternate_grasp(spec, xyz)
                turn = Rotation.from_quat(alternate["rotation_from_reference_xyzw"]) if alternate else None
                with self.assertRaises(IKError):
                    taught_replay.retarget_grasp_section(commands, palms, first, commands[0], spec, offset,
                                                         config["rejoin_frames"], ik, turn)
                path, outputs = taught_replay.object_section(job, config, commands, palms, first, last, commands[0])
                observe.assert_called_once_with("observe-grasp-utensil", target="chasen")
                self.assertEqual(outputs["fixed_chasen"], shot)
                np.testing.assert_array_equal(path[0], commands[0])
                np.testing.assert_array_equal(path[:, 7:], commands[:, 7:])
                reached = ik.forward(path[-1])[0]
                self.assertLessEqual(np.linalg.norm(reached[:3, 3] - (spec["grasp_xyz_m"] + offset)),
                                     spec["entry_radius_m"])
                self.assertGreater(reached[2, 3], palms[-1, 0, 2, 3] + offset[2])
                expected_rotation = palms[-1, 0, :3, :3]
                if turn is not None:
                    expected_rotation = turn.as_matrix() @ expected_rotation
                angle = Rotation.from_matrix(reached[:3, :3] @ expected_rotation.T).magnitude()
                self.assertLessEqual(angle, config["ik"]["rotation_tolerance_rad"])

    def test_kettle_excerpt_contains_only_the_annotated_grasp(self):
        library = Path("/kata/library")
        catalog = TaskCatalog(library)
        task = "sadocomplete-kettle-pick"
        recipe, profiles = catalog.planning_inputs(task)
        self.assertEqual(profiles, {"sadocomplete"})
        self.assertEqual([s["skill"] for s in recipe], [
            "plan-taught-reference", "reference-home-v1", "replay-taught-section",
            "grasp-kettle-dp", "replay-taught-section",
        ])
        self.assertEqual(recipe[1]["args"], {"phase":"start", "first_frame":330})
        self.assertEqual(catalog.steps(task, "home")[0]["args"], {"first_frame":330})
        config = json.loads(catalog.profiles["sadocomplete"].read_bytes())
        data = taught.asset(config, "trajectory.npz")
        commands, times = data["commands"], data["time_s"]
        motion = Mock()
        with (patch.object(taught_replay, "load", return_value=(None, commands, times, None)),
              patch.object(taught_replay.RemoteMotion, "for_skill", return_value=motion),
              patch.object(taught_replay, "boundary_result")):
            for step, first, last in ((recipe[2], 330, 425), (recipe[4], 520, 530)):
                receipt = dict(frame=first, command=commands[first].tolist())
                taught_replay.replay(dict(args=step["args"], inputs={"last_motion_receipt":receipt}), config, None)
                _, actual, stamps = motion.segment.call_args.args
                np.testing.assert_array_equal(actual, commands[first:last+1])
                np.testing.assert_array_equal(stamps, times[first:last+1])
                self.assertEqual(motion.segment.call_args.kwargs["first_frame"], first)

    def test_manual_home_for_excerpt_matches_the_live_plan_at_its_first_frame(self):
        library = Path("/kata/library")
        catalog = TaskCatalog(library)
        home = catalog.steps("sadocomplete-kettle-pick", "home")[0]
        config = json.loads(catalog.profiles[home["profile"]].read_bytes())
        commands = taught.asset(config, "trajectory.npz")["commands"]
        expected = taught_replay.cup_thumb_mpa(commands, config, grasp_windows(config, taught.ROOT))[330]
        job = SkillJob(dict(args=home["args"], mode="live"), Mock(return_value={"ready":True}))
        with (patch.object(reference_ik, "RemoteMotion") as remote, patch.object(reference_ik, "step_dir"),
              patch.object(reference_ik, "fresh_feedback", return_value=[(expected, i*20_000_000) for i in range(1, 18)]),
              patch.object(reference_ik, "write")):
            motion = remote.return_value
            motion.feedback.return_value = commands[0]
            motion.last_receipt = dict(sent_ns=123, command=expected.tolist())
            result = reference_ik.home(job, config, commands, None)
            job.ask.assert_called_once_with("open-motion", seed=expected.tolist())
            label, path, _ = motion.segment.call_args.args
            self.assertEqual(label, "home-manual")
            np.testing.assert_allclose(path[[0,-1]], [commands[0], expected], atol=1e-12)
            self.assertEqual(result["outputs"]["last_motion_receipt"], dict(frame=330, **motion.last_receipt))

    def test_nonadjacent_section_interpolates_from_last_sent_command_to_new_start(self):
        config = json.loads(Path("/kata/library/profiles/sadocomplete.json").read_bytes())
        commands = taught.asset(config, "trajectory.npz")["commands"]
        start, target = commands[530], commands[780]
        job = SkillJob(dict(args=dict(phase="section", first_frame=780), mode="recorded",
                            inputs=dict(last_motion_receipt=dict(frame=530, command=start.tolist()))), Mock())
        with (patch.object(taught_replay, "load", return_value=({"planned_at_ns":0}, commands, None, None)),
              patch.object(reference_ik, "RemoteMotion") as remote, patch.object(reference_ik, "step_dir"),
              patch.object(reference_ik, "write")):
            motion = remote.return_value
            motion.feedback.return_value = start + .01
            motion.last_receipt = dict(sent_ns=123, command=target.tolist())
            result = reference_ik.home(job, config, commands, None)
            label, path, stamps = motion.segment.call_args.args
            self.assertEqual(label, "home-section")
            np.testing.assert_allclose(path[[0, -1]], [start, target], atol=1e-12)
            self.assertGreaterEqual(stamps[-1], config["execution"]["home_min_seconds"])
            self.assertEqual(result["outputs"]["last_motion_receipt"], dict(frame=780, **motion.last_receipt))
