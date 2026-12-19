import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from kata import modules, taught
from kata.detection import TargetNotDetected
from kata.grasp_geometry import grasp_window, grasp_windows
from kata.motion_report import report_for
from kata.skill_dialog import SkillJob
from kata.task_plan import configured_teaching, teaching_choices, teaching_plan
from kata.tasks import TaskCatalog, TaskRunner, select_teaching_steps
from kata.trajectory import kettle_return, reference_ik, taught_replay


class CeremonyVariantTest(unittest.TestCase):
    def setUp(self):
        self.catalog = TaskCatalog(Path("/kata/library"))
        self.base = self.catalog.profile_config("sadocomplete", "sadocomplete")
        self.config = self.catalog.profile_config("sadocompletev1.0", "sadocomplete")

    def plan(self, task_id, config, mode, overrides=None):
        task = dict(self.catalog.tasks[task_id], refinement_mode=mode, action_refinement_modes=overrides or {})
        source = self.catalog.verified_annotation(task)
        choices = teaching_choices(source, config, self.catalog.skills, taught.ROOT)
        decision, ik = configured_teaching(task, source, choices, self.catalog.skills)
        actions, steps = teaching_plan(task, source, choices, decision, ik)
        return dict(actions=actions, steps=steps)

    def test_natsume_catch_replaces_only_the_right_hand_during_action_13(self):
        old_id, new_id = "sadocompletev2.2", "sadocompletev2.3"
        old, new = (self.catalog.profile_config(task, "sadocomplete") for task in (old_id, new_id))
        for mode in ("replay", "ai", "ik"):
            self.assertEqual(self.plan(old_id, old, mode), self.plan(new_id, new, mode))
        before, after = taught.trajectory(old), taught.trajectory(new)
        rule = taught.caddy_reference(new)
        self.assertEqual((rule["session"], rule["episode"]), ("NatsumeCatch", 1))
        first, carry = rule["approach_frame"], rule["carry_frame"]
        outside = np.r_[0:first+1, carry:len(after["commands"])]
        np.testing.assert_array_equal(before["commands"][outside], after["commands"][outside])
        np.testing.assert_array_equal(before["commands"][:, 19:], after["commands"][:, 19:])
        for interval in (slice(None, first+1), slice(carry, None)):
            np.testing.assert_allclose(np.diff(before["time_s"][interval]), np.diff(after["time_s"][interval]), atol=1e-12)
        self.assertAlmostEqual(after["time_s"][carry] - after["time_s"][first], 10.5)

    def test_v22_measures_all_selected_tools_and_destinations_before_home(self):
        task = "sadocompletev2.2"
        config = self.catalog.profile_config(task, "sadocomplete")
        options = self.catalog.action_options[task]
        for mode in ("ai", "replay", "ik"):
            plan = self.plan(task, config, mode)
            for ids, targets in (([7], ["left-cup", "kensui"]), ([4], ["kettle", "left-cup"]),
                                 ([10], ["chakin", "left-cup"]), ([12], ["left-cup"]),
                                 ([11, 12], ["chasen", "left-cup"]),
                                 ([13, 14, 15], ["caddy", "kensui"]), ([13, 14], ["caddy"]),
                                 ([15], ["kensui"]), ([1, 6, 8], ["right-cup"]),
                                 (list(range(1, 17)), ["right-cup", "kettle", "kensui", "chakin", "chasen", "caddy"])):
                with self.subTest(mode=mode, ids=ids):
                    steps = select_teaching_steps(plan, options, ids, return_home=True)["steps"]
                    skills = [s["skill"] for s in steps]
                    self.assertEqual(skills[:3], ["observe-initial-tools", "plan-taught-reference", "reference-home-v1"])
                    self.assertEqual(steps[0]["args"]["targets"], targets)
                    expected_kensui = ("pour" if 7 in ids else "grasp") if "kensui" in targets else None
                    self.assertEqual(steps[0]["args"].get("kensui_purpose"), expected_kensui)
                    self.assertEqual(steps[0]["args"]["allow_bowl_contents"], ids in ([12], [11, 12]))
                    self.assertEqual(steps[-1]["args"], {"phase": "return"})

    def test_only_v22_right_bowl_requires_stable_final_predictions(self):
        for task in ("sadocomplete", "sadocompletev2.1", "sadocompletev2.2"):
            config = self.catalog.profile_config(task, "sadocomplete")
            for mode in ("live", "recorded"):
                with self.subTest(task=task, mode=mode):
                    selected = taught.grasp_profile(config, mode)
                    rules = {name: spec["prediction_stability"] for name, spec in selected["grasps"].items()
                             if "prediction_stability" in spec}
                    expected = {"right-cup": {"samples": 3, "max_spread_m": .010}} if task == "sadocompletev2.2" else {}
                    self.assertEqual(rules, expected)

    def test_recognition_failure_keeps_its_selected_tools_and_independent_motion_errors(self):
        task = "sadocompletev2.2"
        config = self.catalog.profile_config(task, "sadocomplete")
        plan = dict(self.plan(task, config, "ai"), task=task, schema="kata-task-plan-v1", model="test", input_sha256="test")
        directory = Path(self.enterContext(TemporaryDirectory()))
        cause = "棗の蓋の深度を確定できません"
        recognition = Mock(spec=[], side_effect=TargetNotDetected("棗", 3, message=cause))

        def inspect(dest, mode, step, checks, inputs):
            self.assertTrue(inputs["initial_observation_failed"])
            self.assertEqual(inputs["selected_tool_targets"], ["caddy", "kensui"])
            self.assertEqual({i for s in checks for i in s["action_ids"]}, {13, 15})
            return report_for([dict(step=s["step"], label=s["label"], action_ids=s["action_ids"], pending=[],
                                    issues=[dict(text="建水が補正範囲外")] if s["action_ids"] == [15] else []) for s in checks])

        runner = TaskRunner(self.catalog.library, directory, "recorded", recognition, planner=lambda *args: plan, preflight=inspect)
        self.addCleanup(runner.close)
        runner.start(task, "start", str(uuid4()), action_ids=[13, 15], refinement_mode="ai")
        if worker := runner.worker:
            worker.join(5)
        run = runner.status()["run"]
        self.assertEqual((run["state"], run["skill"], run["message"]), ("error", "observe-initial-tools", cause))
        self.assertEqual(run["error"]["code"], "target_not_detected")
        self.assertEqual(run["selected_tool_targets"], ["caddy", "kensui"])
        self.assertIn("建水が補正範囲外", run["preflight"]["message"])
        recognition.assert_called_once()
        self.assertEqual(recognition.call_args.args[0]["args"]["targets"], ["caddy", "kensui"])

    def test_preserves_ai_plan_placement_and_later_commands(self):
        self.assertEqual({k:v for k,v in self.config.items() if k != "trajectory_prefix"}, self.base)
        options = self.catalog.action_options
        self.assertEqual(options["sadocompletev1.0"], options["sadocomplete"])

        self.assertEqual(self.plan("sadocompletev1.0", self.config, "ai"), self.plan("sadocomplete", self.base, "ai"))
        for mode in ("recorded", "live"):
            with self.subTest(mode=mode), TemporaryDirectory() as base, TemporaryDirectory() as variant:
                for path, config in ((base, self.base), (variant, self.config)):
                    with patch.object(taught_replay, "step_dir", return_value=Path(path)):
                        taught_replay.prepare(dict(mode=mode, step=1), config)
                with (np.load(Path(base) / "plan/trajectory.npz") as original,
                      np.load(Path(variant) / "plan/trajectory.npz") as new):
                    a, b = original["commands"], new["commands"]
                    np.testing.assert_array_equal(new["time_s"], original["time_s"])
                    np.testing.assert_array_equal(b[299:331], a[299:331])
                    np.testing.assert_array_equal(b[1247:1284], a[1247:1284])
                    np.testing.assert_array_equal(b[1330:], a[1330:])
                    if mode == "live":
                        for config, commands in ((self.base, a), (self.config, b)):
                            grasp = grasp_window(config, "kettle", taught.ROOT)
                            first, last = grasp["preclosure_frame"], config["kettle_return"]["last_frame"]
                            thumb = taught_replay.LEFT_THUMB
                            native = taught.trajectory(config)["commands"]
                            np.testing.assert_array_equal(commands[first:last+1, thumb],
                                                          np.tile(native[first, thumb], (last-first+1, 1)))
                            other_fingers = np.setdiff1d(kettle_return.LEFT_FINGERS, thumb)
                            np.testing.assert_array_equal(commands[first:last+1, other_fingers],
                                                          native[first:last+1, other_fingers])
                    for action in options["sadocompletev1.0"][:8]:
                        span = action["reference"]
                        section = slice(span["start_frame"], span["stop_frame"])
                        self.assertGreater(np.max(np.abs(a[section]-b[section])), .05, action["name"])

    def test_recorded_whisk_in_full_and_selected_plans(self):
        task_id = "sadocompletev1.1"
        config = self.catalog.profile_config(task_id, "sadocomplete")
        options = self.catalog.action_options[task_id]
        self.assertEqual(options, self.catalog.action_options["sadocompletev1.0"])
        previous = self.catalog.refinement_actions["sadocompletev1.0"]
        self.assertEqual(self.catalog.refinement_actions[task_id], {i:s for i,s in previous.items() if i != 11})
        for mode in ("ai", "ik"):
            parent = self.plan("sadocompletev1.0", self.config, mode)
            plan = self.plan(task_id, config, mode)
            self.assertEqual([s for s in plan["steps"] if 11 not in s["action_ids"]],
                             [s for s in parent["steps"] if 11 not in s["action_ids"]])
            selected = select_teaching_steps(plan, options, [11])
            self.assertEqual([s["skill"] for s in selected["steps"]],
                             ["plan-taught-reference", "reference-home-v1", "replay-taught-section"])
            self.assertEqual(selected["steps"][1]["args"], dict(phase="start", first_frame=1600))
            self.assertEqual(selected["steps"][2]["args"], dict(first_frame=1600, last_frame=1840))

    def test_whisk_pick_replays_measured_arm_and_fingers(self):
        config = self.catalog.profile_config("sadocompletev1.1", "sadocomplete")
        source = config["recorded_grasp"]
        recorded = taught.asset({"reference": source}, "trajectory.npz")["commands"]
        parent = taught.trajectory(self.config)
        variant = taught.trajectory(config)
        commands = variant["commands"]
        np.testing.assert_array_equal(variant["time_s"], parent["time_s"])
        np.testing.assert_array_equal(commands[:1601], parent["commands"][:1601])
        np.testing.assert_array_equal(commands[1840, :19], recorded[465, :19])
        end_entry = 1840 + config["chasen_placement"]["reference"]["blend_in_frames"]
        np.testing.assert_array_equal(commands[end_entry:], parent["commands"][end_entry:])
        np.testing.assert_array_equal(commands[:, 19:], parent["commands"][:, 19:])
        # 6.6–9.2 s of the capture covers closure and the initial lift at native speed.
        np.testing.assert_array_equal(commands[1767:1794, :19], recorded[330:461:5, :19])

        for mode in ("recorded", "live"):
            with (self.subTest(mode=mode), TemporaryDirectory() as tmp,
                  patch.object(modules, "RUNS", Path(tmp)), patch.object(modules, "MODE", mode)):
                job = dict(mode=mode, run_id=str(uuid4()), step=1)
                modules.step_dir(job).mkdir(parents=True)
                taught_replay.prepare(job, config)
                job.update(step=2, args=dict(first_frame=1600, last_frame=1840),
                           inputs=dict(plan=1, last_motion_receipt=dict(frame=1600, command=commands[1600].tolist())))
                modules.step_dir(job).mkdir()
                with self.assertRaisesRegex(ValueError, "another recording"):
                    taught_replay.load(job, self.config)
                motion = Mock(last_receipt=dict(sent_ns=42, command=commands[1840].tolist()))
                with patch.object(taught_replay.RemoteMotion, "for_skill", return_value=motion):
                    result = taught_replay.replay(job, config, motion.stop)
                motion.segment.assert_called_once()
                label, rows, times = motion.segment.call_args.args
                self.assertEqual(label, "taught_reference")
                np.testing.assert_array_equal(rows, commands[1600:1841])
                np.testing.assert_array_equal(times, parent["time_s"][1600:1841])
                self.assertEqual(result["outputs"]["last_motion_receipt"]["frame"], 1840)

    def test_december_modes_and_return_home_for_any_selection(self):
        for task_id in ("sadocompletev2.0", "sadocompletev2.1"):
            config = self.catalog.profile_config(task_id, "sadocomplete")
            options = self.catalog.action_options[task_id]
            policies = self.catalog.refinement_actions[task_id]
            self.assertEqual(list(policies), [1, 3, 6, 9, 11])
            self.assertEqual(self.catalog.refinement_modes[task_id], ("replay", "ai", "ik"))
            self.assertEqual(options, self.catalog.action_options["sadocompletev1.1"])
            for mode, overrides in (("replay", {}), ("ai", {}), ("ik", {}), ("replay", {"3":"ai", "6":"ik"})):
                with self.subTest(task=task_id, mode=mode, overrides=overrides):
                    plan = self.plan(task_id, config, mode, overrides)
                    for i, policy in policies.items():
                        own = [s for s in plan["steps"] if i in s["action_ids"]]
                        expected = overrides.get(str(i), mode)
                        self.assertEqual(any(s["skill"] == policy for s in own), expected == "ai")
                        self.assertEqual(any("ik_grasp" in s["args"] for s in own), expected == "ik")
                        self.assertEqual(any(s["args"].get("reference_only") for s in own), expected == "replay")
                        if i == 3:
                            self.assertEqual(own[0]["args"]["observe_kettle"], "kettle")
                        if i in (1, 3, 6, 11) and expected != "replay":
                            self.assertIn("measured_grasp", own[0]["args"])
                    for ids in ([6], [3, 6], [15, 16], list(range(1,17))):
                        selected = select_teaching_steps(plan, options, ids, return_home=True)["steps"]
                        self.assertEqual(selected[-1]["args"], {"phase":"return"})
                        self.assertEqual(sum(s["args"].get("phase") == "return" for s in selected), 1)
                        self.assertEqual([s["args"]["first_frame"] for s in selected
                                          if s["args"].get("phase") == "section"], [780] if ids == [3, 6] else [])

    def test_december_sections_preserve_handoffs_and_replay_native_samples(self):
        versions = ("sadocompletev1.1", "sadocompletev2.0", "sadocompletev2.1")
        configs = [self.catalog.profile_config(v, "sadocomplete") for v in versions]
        opening, ending = configs[2]["recorded_sections"]
        self.assertEqual(configs[1]["recorded_sections"], [opening])
        for mode in ("recorded", "live"):
            with (self.subTest(mode=mode), TemporaryDirectory() as tmp,
                  patch.object(modules, "RUNS", Path(tmp)), patch.object(modules, "MODE", mode)):
                plans = []
                for config in configs:
                    job = dict(mode=mode, run_id=str(uuid4()), step=1)
                    modules.step_dir(job).mkdir(parents=True)
                    taught_replay.prepare(job, config)
                    job.update(step=2, inputs=dict(plan=1))
                    modules.step_dir(job).mkdir()
                    plans.append(taught_replay.load(job, config))
                (_, old, old_times, _), (_, middle, middle_times, _), (report, latest, times, _) = plans
                self.assertEqual(report["recorded_sections"], [opening, ending])
                self.assertNotIn("right_cup_grasp", report)
                np.testing.assert_array_equal(middle[[0, 1330]], old[[0, 1330]])
                np.testing.assert_array_equal(middle[1330:], old[1330:])
                np.testing.assert_allclose(np.diff(middle_times[1330:]), np.diff(old_times[1330:]), atol=1e-11)
                np.testing.assert_array_equal(latest[:2421], middle[:2421])
                np.testing.assert_array_equal(latest[2630:], middle[2630:])
                np.testing.assert_array_equal(latest[:, :19], middle[:, :19])
                self.assertAlmostEqual(times[1330]-times[0], 133.68)
                self.assertAlmostEqual(times[2630]-times[2420], 16.8)
                with self.assertRaisesRegex(ValueError, "another recording"):
                    taught_replay.load(job, configs[1])

                # Every 50 Hz sample through the pour, discard, cup release and kensui placement.
                for source, first, last, joints in [(opening, 530, 630, slice(None)),
                                                    (opening, 780, 990, slice(None)),
                                                    (opening, 990, 1160, slice(None)),
                                                    (opening, 1160, 1330, slice(None)),
                                                    (ending, 2580, 2630, slice(19, 38))]:
                    job["args"] = dict(first_frame=first, last_frame=last)
                    job["inputs"]["last_motion_receipt"] = dict(frame=first, command=latest[first].tolist(), sent_ns=40)
                    motion = Mock(last_receipt=dict(sent_ns=42, command=latest[last].tolist()))
                    motion.feedback_sample.return_value = (latest[first], 41)
                    with (patch.object(taught_replay.RemoteMotion, "for_skill", return_value=motion),
                          patch.object(kettle_return, "fresh_feedback", return_value=[
                              (latest[first], 42+i*20_000_000) for i in range(1,19)])):
                        result = taught_replay.replay(job, configs[2], None)
                    motion.segment.assert_called_once()
                    _, path, stamps = motion.segment.call_args.args
                    indices = motion.segment.call_args.kwargs["preview_indices"]
                    np.testing.assert_array_equal(path[indices], latest[first:last+1])
                    np.testing.assert_allclose(stamps[indices], times[first:last+1]-times[first], atol=1e-11)
                    pairs = dict(source["frame_pairs"])
                    end_blend = source["frame_pairs"][-1][0] - source["blend_out_frames"]
                    final_tick = int(np.interp(min(last, end_blend), *np.asarray(source["frame_pairs"]).T))
                    ticks = np.arange(pairs[first], final_tick+1)
                    expected = taught.asset({"reference":source}, "trajectory.npz")["commands"][ticks, joints]
                    indices = np.searchsorted(stamps, (ticks - ticks[0]) / source["fps"])
                    if source is opening:
                        thumb = taught_replay.KAINA_COMMAND_NAMES.index("left_thumb_mpa")
                        rule = source["left_cup_thumb_open"]
                        # Check the full-rate signal, including the samples between ceremony frames.
                        frames = np.interp(ticks, *np.asarray(source["frame_pairs"]).T[::-1])
                        weight = np.clip(np.minimum((frames-rule["from_frame"])/(rule["open_frame"]-rule["from_frame"]),
                                                   (rule["rejoin_frame"]-frames)/(rule["rejoin_frame"]-rule["release_frame"])), 0, 1)
                        weight = weight**2 * (3-2*weight)
                        expected[:, thumb] += weight * (rule["angle_rad"] - expected[:, thumb])
                    np.testing.assert_allclose(path[indices, joints], expected, atol=1e-7)
                    self.assertEqual(result["outputs"]["last_motion_receipt"]["frame"], last)

                # Manual positioning for a selected cup placement opens the same pose as the run plan.
                home_job = SkillJob(dict(mode=mode, args=dict(first_frame=1160)), Mock(return_value={"ready": True}))
                with (patch.object(reference_ik, "RemoteMotion") as remote, patch.object(reference_ik, "step_dir"),
                      patch.object(reference_ik, "fresh_feedback", return_value=[(latest[1160], i*20_000_000) for i in range(1, 18)]),
                      patch.object(reference_ik, "write")):
                    motion = remote.return_value
                    motion.feedback.return_value = old[0]
                    motion.last_receipt = dict(sent_ns=42, command=latest[1160].tolist())
                    reference_ik.home(home_job, configs[2], taught.base_trajectory(configs[2])["commands"], None)
                    home_job.ask.assert_called_once_with("open-motion", seed=latest[1160].tolist())

    def test_kettle_depth_retargets_the_shifted_approach_once(self):
        live = taught.grasp_profile(self.config, "live")
        spec = grasp_window(live, "kettle", taught.ROOT)
        first, last = spec["approach_frame"], spec["start_frame"]
        commands = taught.trajectory(self.config)["commands"]
        section = commands[first:last+1]
        solver = taught_replay.TablePinocchioIK(np.eye(4), live["ik"])
        palms = np.stack([solver.forward(q) for q in section])
        nominal = np.asarray(spec["reference_object_xyz_m"]) + taught.nominal_kettle_offset(live)
        shift = np.array([.008, .005, -.003])
        shot = dict(target="kettle", landmark="body_center", source="fixed_depth", camera="d435", side="left",
                    frame=live["ee_frame"], run_id="test", session_id="d435", sequence=1,
                    monotonic_ns=2, xyz_m=(nominal+shift).tolist())
        job = SkillJob(dict(mode="live", run_id="test", inputs={"last_motion_receipt": {"sent_ns": 1}}),
                       lambda *args, **kwargs: shot)
        with patch.object(taught_replay.preview, "kettle_grasp"):
            fitted, outputs = taught_replay.object_section(job, self.config, section, palms, first, last, section[0])
        self.assertEqual(outputs, {"fixed_kettle": shot})
        np.testing.assert_array_equal(fitted[0], section[0])
        actual = solver.forward(fitted[-1])[1, :3, 3]
        self.assertLessEqual(np.linalg.norm(actual - palms[-1, 1, :3, 3] - shift), live["ik"]["position_tolerance_m"])

        _, _, center, _ = kettle_return.pickup_reference(dict(inputs={}, mode="recorded"), self.config, commands)
        np.testing.assert_array_equal(center, nominal)

    def test_caddy_closes_at_recorded_palm_relative_to_current_lid(self):
        config = self.catalog.profile_config("sadocompletev2.1", "sadocomplete")
        rule = taught.caddy_reference(config)
        first, contact, last = (rule[k] for k in ("approach_frame", "grasp_frame", "carry_frame"))
        data = taught.trajectory(config)
        commands = taught_replay.caddy_thumb_mpf(data["commands"], config)
        solver = taught_replay.TablePinocchioIK(np.eye(4), config["ik"])
        palms = np.stack([solver.forward(q) for q in commands])
        delta = np.array([-.0614, -.0416, .0022])
        lid = np.asarray(rule["lid_xyz_m"]) + delta
        target = np.asarray(rule["measured_palm_xyz_m"]) + delta
        shot = dict(target="caddy", landmark="lid_center", source="fixed_depth", camera="d435", side="right",
                    frame=config["ee_frame"], run_id="test", session_id="depth", sequence=3, monotonic_ns=11,
                    xyz_m=lid.tolist())
        job = SkillJob(dict(mode="live", run_id="test", inputs={"last_motion_receipt":{"sent_ns":10}}),
                       Mock(return_value=shot))
        motion = Mock()
        def play(label, rows, times, *, first_frame=None):
            motion.last_receipt = dict(command=rows[-1].tolist(), sent_ns=42)
        motion.segment.side_effect = play
        reference = commands[contact]
        goal = palms[contact, 0].copy()
        goal[:3, 3] = target
        feedback, _ = solver.solve(goal, reference, reference, 0)
        samples = [(feedback, 20_000_000*i) for i in range(1, 17)]
        with (TemporaryDirectory() as tmp, patch.object(taught_replay, "step_dir", return_value=Path(tmp)),
              patch("kata.trajectory.bowl_placement.fresh_feedback", return_value=iter(samples)),
              patch.object(taught_replay, "boundary_result", return_value={"outputs":{}})):
            result = taught_replay.play_caddy(job, config, rule, motion, commands, data["time_s"], palms,
                                               first, last, commands[first])
        job.ask.assert_called_once_with("observe-grasp-caddy", after_ns=10)
        np.testing.assert_allclose(result["outputs"]["caddy_grasp_target_m"], target)
        approach, closure = [call.args[1] for call in motion.segment.call_args_list]
        self.assertEqual(len(approach), contact-first+1)
        np.testing.assert_array_equal(closure[0], approach[-1])
        np.testing.assert_array_equal(closure[:, 7:], commands[contact:last+1, 7:])
        np.testing.assert_allclose(solver.forward(approach[-1])[0,:3,3], palms[contact,0,:3,3]+delta, atol=.002)

    def test_measured_policy_bias_binds_inference_to_its_own_recording(self):
        config = self.catalog.profile_config("sadocompletev2.0", "sadocomplete")
        live = taught.grasp_profile(config, "live")
        recorded = taught.grasp_profile(config, "recorded")
        original = json.loads(Path("/kata/library/references/sadocomplete-grasp-predictions.json").read_bytes())
        bowls = taught.bowl_policy(live["live_bowl_policy_sha256"])
        for name in ("right-cup", "kettle", "left-cup", "chasen"):
            is_bowl = name.endswith("-cup")
            if is_bowl:
                self.assertEqual(live["grasps"][name]["checkpoint_sha256"], bowls["checkpoint"]["checkpoint_sha256"])
                self.assertNotEqual(live["grasps"][name]["checkpoint_sha256"], recorded["grasps"][name]["checkpoint_sha256"])
            else:
                self.assertEqual(live["grasps"][name], recorded["grasps"][name])
            for profile, table in ((live, bowls["teaching_predictions"] if is_bowl else original), (recorded, original)):
                spec = grasp_window(profile, name)
                path = taught.grasp_prediction_reference(profile, name, spec)
                for sample in table["grasps"][name]["samples"]:
                    predicted = np.array(sample["predicted_xyz_m"])
                    np.testing.assert_allclose(predicted + taught.grasp_prediction_bias(path, sample["palm_xyz_m"]),
                                               spec["grasp_xyz_m"], atol=1e-7)
                with self.assertRaisesRegex(ValueError, "different policy"):
                    taught.grasp_prediction_reference(profile, name, dict(spec, checkpoint_sha256="other"))

    def test_kettle_descent_and_fingers_follow_teaching_after_confirming_the_seat(self):
        data = taught.trajectory(self.config)
        windows = grasp_windows(self.config, taught.ROOT)
        commands = taught_replay.live_thumb_commands(data["commands"], self.config, windows)
        times = data["time_s"]
        settings = self.config["kettle_return"]
        first, last = settings["first_frame"], settings["last_frame"]
        arm, fingers = kettle_return.LEFT_ARM, kettle_return.LEFT_FINGERS
        pickup, _, center, _ = kettle_return.pickup_reference(dict(inputs={}, mode="recorded"), self.config, commands)
        pickup = pickup.copy()
        pickup[0] += .04
        identity = dict(run_id="test", frame=self.config["ee_frame"], session_id="depth", sequence=1)
        inputs = dict(last_motion_receipt=dict(frame=first, command=commands[first].tolist(), sent_ns=3),
                      fixed_kettle=dict(identity, target="kettle", landmark="body_center", source="fixed_depth",
                                        side="left", camera="d435", xyz_m=center.tolist(), monotonic_ns=1),
                      kettle_pickup=dict(identity, sent_arm_rad=pickup.tolist(), measured_arm_rad=pickup.tolist(),
                                         observed_ns=2))
        job = dict(mode="live", run_id="test", args=dict(first_frame=first, last_frame=last), inputs=inputs)
        _, info = taught.prefix_manifest(self.config)
        reference = info["kettle_return_reference"]
        _, begin, seat, released, end, _ = reference["frames"]
        source_path = Path("/app/deployments/anchorreplay_sadocupyakan_v2/reference.json")
        source = np.asarray(json.loads(taught.checked(source_path, info["source_bundle_sha256"]).read_bytes())["commands_rad"])
        np.testing.assert_array_equal(commands[begin:seat+1, arm], source[259:304, arm])
        np.testing.assert_array_equal(commands[released:end+1, arm], source[303:326, arm])
        motion = Mock()
        with (patch.object(taught_replay, "load", return_value=({}, commands, times, None)),
              patch.object(taught_replay, "boundary_result", return_value={}),
              patch.object(taught_replay.RemoteMotion, "for_skill", return_value=motion),
              patch.object(kettle_return, "placement_trajectory", side_effect=AssertionError("unexpected placement planning")),
              patch.object(kettle_return, "measured_placement") as measured):
            measured.return_value = dict(ready=False, correctable=False, error=.025, tilt=0.)
            with self.assertRaisesRegex(RuntimeError, "静止"):
                taught_replay.replay(job, self.config, motion.stop)
            self.assertEqual([s.args[0] for s in motion.segment.call_args_list], ["kettle_return_lower"])

            motion.reset_mock()
            measured.return_value.update(ready=True, error=0., xyz=center, stamp=4)
            result = taught_replay.replay(job, self.config, motion.stop)
            self.assertEqual(result["kettle_return"]["source"], "teaching_reference")
            lower, release = [call.args for call in motion.segment.call_args_list]
            self.assertEqual((lower[0], release[0]), ("kettle_return_lower", "kettle_return_release"))

        np.testing.assert_array_equal(lower[1][-1, arm], commands[seat, arm])
        np.testing.assert_array_equal(lower[1][:, fingers], np.tile(commands[first, fingers], (len(lower[1]), 1)))
        np.testing.assert_array_equal(release[1][0], lower[1][-1])
        np.testing.assert_array_equal(release[1][-1], commands[last])
        rows = commands[first:last+1]
        nominal_times, seated, opened = kettle_return.reference_placement_timing(rows, first, reference)
        opened -= seated
        scale = self.config["trajectory_prefix"]["kettle_return_arm_speed_scale"]
        taught_release_times = nominal_times[seated:] - nominal_times[seated]
        np.testing.assert_array_equal(lower[1], rows[:seated+1])
        np.testing.assert_array_equal(release[1], rows[seated:])
        np.testing.assert_allclose(lower[2], nominal_times[:seated+1] / scale)
        np.testing.assert_allclose(release[2][:opened+1], taught_release_times[:opened+1])
        np.testing.assert_allclose(release[2][opened:] - release[2][opened],
                                   (taught_release_times[opened:] - taught_release_times[opened]) / scale)

        halfway = np.argmin(abs(release[2] - taught_release_times[opened] / 2))
        index_mp = taught_replay.KAINA_COMMAND_NAMES.index("left_index_mp")
        start, middle = release[1][[0, halfway], index_mp]
        self.assertGreater(start - middle, np.deg2rad(20))
        thumb = taught_replay.LEFT_THUMB
        np.testing.assert_array_equal(release[1][:, thumb], np.tile(commands[first, thumb], (len(release[1]), 1)))
        np.testing.assert_array_equal(release[1][:opened+1, arm], np.tile(commands[seat, arm], (opened+1, 1)))
