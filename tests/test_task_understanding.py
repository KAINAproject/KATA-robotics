import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from kata import qwen_teaching, task_understanding
from kata.motion_report import report_for
from kata.task_plan import configured_teaching, recipe_plan, teaching_choices, teaching_plan
from kata.tasks import Conflict, TaskCatalog, TaskRunner, select_teaching_steps

LIBRARY = Path("/kata/library") if Path("/kata/library").is_dir() else Path(__file__).resolve().parents[1]/"library"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data))


class QwenPlanTest(unittest.TestCase):
    def setUp(self):
        self.task = read(LIBRARY/"tasks/sadocomplete.json")
        self.source = read(LIBRARY/"annotations"/self.task["teaching_events"]["verified"]["file"])
        self.profile = read(LIBRARY/"profiles/sadocomplete.json")
        self.bundle = Path("/sadocomplete") if Path("/sadocomplete").is_dir() else LIBRARY.parent/"assets/sadocomplete"
        self.choices = teaching_choices(self.source, self.profile, read(LIBRARY/"skills.json"), self.bundle)
        self.decision = {"actions":[dict(id=i, name="作業", refinement_skill=c["skill"] if c else None)
                                    for i,c in self.choices.items()]}

    def test_teaching_controls_real_skill_boundaries_and_optional_dp(self):
        self.decision["actions"][2]["refinement_skill"] = None
        actions, steps = teaching_plan(self.task, self.source, self.choices, self.decision)
        self.assertEqual([s["skill"] for s in steps if s["skill"].startswith("grasp-")],
                         ["grasp-right-cup-dp","grasp-left-cup-dp","grasp-chakin-dp","grasp-chasen-dp"])
        names = [a["name"] for a in actions]
        self.assertIn("右手で茶巾を掴む", names)
        discard = names.index("左手で茶碗の水を建水に捨てる")
        self.assertEqual(names[discard-1:discard+2], ["左手で茶碗を掴む", "左手で茶碗の水を建水に捨てる", "左手で茶碗を机の中央に置く"])
        self.assertTrue(any(s["skill"] == "replay-taught-section" and actions[discard]["id"] in s["action_ids"] for s in steps))
        self.assertEqual(actions[2]["name"], "左手でやかんを掴む")
        previous = 0
        for s in steps[2:-1]:
            if s["skill"] == "replay-taught-section":
                first,last = s["args"]["first_frame"],s["args"]["last_frame"]
            else:
                policy = next(c for c in self.choices.values() if c and c["skill"]==s["skill"])
                first,last = policy["entry_frame"],policy["rejoin_frame"]
            self.assertEqual(first,previous)
            self.assertGreater(last,first)
            previous = last
        self.assertEqual(previous,self.source["reference"]["frames"]-1)
        self.assertEqual(steps[-1]["args"], {"phase":"return"})

    def test_only_selected_cup_grasps_measure_depth_before_the_approach(self):
        def observations():
            _, steps = teaching_plan(self.task, self.source, self.choices, self.decision)
            return [(s["args"]["observe_bowl"], s["args"]["first_frame"], s["args"]["last_frame"])
                    for s in steps if "observe_bowl" in s["args"]]

        self.assertEqual(observations(), [("right-cup", 0, 77), ("left-cup", 780, 889)])
        self.decision["actions"][0]["refinement_skill"] = None
        self.assertEqual(observations(), [("left-cup", 780, 889)])

    def test_cloth_and_whisk_checkboxes_each_own_their_depth_and_grasp(self):
        actions, steps = teaching_plan(self.task,self.source,self.choices,self.decision)
        for obj,name,first,entry,end in (("cloth","chakin",1330,1369,1420),("whisk","chasen",1600,1703,1780)):
            action, = [a for a in actions if a["object"]==obj and a["action"]=="grasp"]
            owned = [s for s in steps if action["id"] in s["action_ids"]]
            self.assertEqual([s["skill"] for s in owned],["replay-taught-section",f"grasp-{name}-dp","replay-taught-section"])
            self.assertEqual(owned[0]["args"],dict(first_frame=first,last_frame=entry,observe_utensil=name))
            self.assertEqual(owned[-1]["args"]["first_frame"],end)

    def test_kettle_depth_starts_the_selected_approach_even_without_refinement(self):
        options = TaskCatalog(LIBRARY).action_options["sadocomplete"]
        for skill, end in (("grasp-kettle-dp",425), (None,530)):
            self.decision["actions"][2]["refinement_skill"] = skill
            actions, steps = teaching_plan(self.task, self.source, self.choices, self.decision)
            plan = select_teaching_steps(dict(actions=actions,steps=steps), options, [3])
            shots = [s["args"] for s in plan["steps"] if "observe_kettle" in s.get("args",{})]
            self.assertEqual(shots, [dict(first_frame=330,last_frame=end,observe_kettle="kettle")])
            self.assertEqual(sum(s["skill"] == "grasp-kettle-dp" for s in plan["steps"]), int(skill is not None))
            other = select_teaching_steps(dict(actions=actions,steps=steps), options, [4])
            self.assertFalse(any("observe_kettle" in s.get("args",{}) for s in other["steps"]))

    def test_every_checkbox_matches_its_compiled_motion_and_full_selection_keeps_the_tail(self):
        actions, steps = teaching_plan(self.task, self.source, self.choices, self.decision)
        plan = dict(actions=actions, steps=steps)
        options = TaskCatalog(LIBRARY).action_options["sadocomplete"]
        self.assertEqual([a["name"] for a in options], [a["name"] for a in actions])
        self.assertEqual(len(options), 16)
        self.assertEqual(select_teaching_steps(plan, options, [a["id"] for a in options]), plan)
        for a in actions:
            with self.subTest(action=a["name"]):
                selected = select_teaching_steps(plan, options, [a["id"]])
                owned = [s for s in steps if s["action_ids"] == [a["id"]]]
                self.assertEqual(selected["actions"], [a])
                self.assertEqual(selected["steps"][0], steps[0])
                self.assertEqual(selected["steps"][1]["args"], dict(phase="start", first_frame=a["reference"]["start_frame"]))
                self.assertEqual(selected["steps"][2:], owned)
                self.assertEqual(owned[-1]["args"]["last_frame"], a["reference"]["stop_frame"])

    def test_check_selected_never_dispatches_startup_search_or_playback(self):
        def planner(task, recipe, *args):
            decision, ik = configured_teaching(task, self.source, self.choices, runner.catalog.skills)
            actions, steps = teaching_plan(task, self.source, self.choices, decision, ik)
            steps.insert(0, dict(skill="observe-initial-tools", profile="sadocomplete", args={}, action_ids=[]))
            return dict(task=task["id"], schema="kata-task-plan-v1", model="test", input_sha256="test",
                        actions=actions, steps=steps)

        with TemporaryDirectory() as temp:
            execute, inspect = Mock(), Mock()
            runner = TaskRunner(LIBRARY, Path(temp), "live", execute, planner=planner, preflight=inspect)
            try:
                for issues in ([], [dict(text="未収束")]):
                    rid = str(uuid4())
                    inspect.return_value = report_for([dict(label="所作03", issues=issues, pending=["再確認"])])
                    runner.start("sadocomplete", "check", rid, action_ids=[3], refinement_mode="ai",
                                 action_refinement_modes={"3": "ik"})
                    if worker := runner.worker:
                        worker.join(5)
                    state = read(Path(temp)/rid/"state.json")
                    self.assertEqual(state["state"], "error" if issues else "complete", state["message"])
                    self.assertEqual(state["preflight"], inspect.return_value)
                    checks = inspect.call_args.args[3]
                    self.assertEqual(checks[0]["skill"], "observe-initial-tools")
                    self.assertEqual({i for step in checks for i in step["action_ids"]}, {3})
                    self.assertTrue(any(s["args"].get("ik_grasp") for s in checks))
                    self.assertEqual(execute.mock_calls, [])
            finally:
                runner.close()

    def test_partial_run_preserves_handoffs_selection_order_and_retry_identity(self):
        actions, steps = teaching_plan(self.task, self.source, self.choices, self.decision)
        plan = dict(task="sadocomplete", schema="kata-task-plan-v1", model="test", input_sha256="test",
                    actions=actions, steps=steps)
        calls = []
        def execute(skill, *args):
            calls.append((skill["id"], skill["args"]))
            return {}
        with TemporaryDirectory() as temp:
            runner = TaskRunner(LIBRARY, Path(temp), "recorded", execute, planner=lambda *args: plan)
            rid = str(uuid4())
            try:
                for invalid in ([], [0], [17], [1,1], [True], "1"):
                    with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                        runner.start("sadocomplete", "start", rid, action_ids=invalid)
                with self.assertRaises(ValueError):
                    runner.start("sadocupyakan-v2", "start", rid, action_ids=[1])
                runner.start("sadocomplete", "start", rid, action_ids=[7, 3, 6])
                worker = runner.worker
                if worker:
                    worker.join(5)
                state = runner.status()["run"]
                self.assertEqual(state["state"], "complete", state)
                self.assertEqual(state["selected_action_ids"], [3, 6, 7])
                self.assertEqual(state["reference_start_frame"], 330)
                self.assertEqual(state["understanding"]["action_count"], 3)
                self.assertEqual([args for skill,args in calls if skill == "reference-home-v1"],
                                 [dict(phase="start", first_frame=330), dict(phase="section", first_frame=780)])
                self.assertEqual([skill for skill,_ in calls if skill.startswith("grasp-")],
                                 ["grasp-kettle-dp","grasp-left-cup-dp"])
                self.assertEqual([a["observe_bowl"] for _,a in calls if "observe_bowl" in a], ["left-cup"])
                self.assertEqual(calls[-1][1]["last_frame"], 1160)
                saved = read(Path(temp)/rid/"task-plan.json")
                self.assertEqual([a["id"] for a in saved["actions"]], [3,6,7])
                self.assertEqual([(s["skill"],s["args"]) for s in saved["steps"]], calls)
                self.assertEqual(runner.start("sadocomplete","start",rid, action_ids=[6,7,3]), state)
                with self.assertRaises(Conflict):
                    runner.start("sadocomplete","start",rid, action_ids=[3])
                runner.start("sadocomplete","home",str(uuid4()), action_ids=[9,6])
                worker = runner.worker
                if worker:
                    worker.join(5)
                self.assertEqual(calls[-1], ("reference-home-v1", {"first_frame":780}))
            finally:
                runner.close()

    def test_operator_grasp_modes_apply_to_the_selected_teaching_and_own_the_retry_id(self):
        calls = []

        def planner(task, recipe, *args):
            self.assertEqual(recipe, [])
            decision, ik = configured_teaching(task, self.source, self.choices, catalog.skills)
            actions, steps = teaching_plan(task, self.source, self.choices, decision, ik)
            return dict(task=task["id"], schema="kata-task-plan-v1", model="test", input_sha256="test",
                        actions=actions, steps=steps)

        def execute(skill, *args):
            calls.append((skill["id"], skill["args"]))
            return {}

        with TemporaryDirectory() as temp:
            runner = TaskRunner(LIBRARY, Path(temp), "recorded", execute, planner=planner)
            catalog = runner.catalog
            rid = str(uuid4())
            try:
                task = next(t for t in runner.status()["tasks"] if t["id"] == "sadocomplete")
                self.assertEqual(task["refinement_action_ids"], [1, 3, 6, 9, 11])
                for overrides in ({"2":"ik"}, {"6":"ik"}, {"3":"invalid"}, ["ik"]):
                    with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                        runner.start(task["id"], "start", rid, action_ids=[1, 2, 3],
                                     refinement_mode="ai", action_refinement_modes=overrides)
                runner.start(task["id"], "start", rid, action_ids=[1, 3],
                             refinement_mode="ik", action_refinement_modes={"1":"ai"})
                if worker := runner.worker:
                    worker.join(5)
                run = runner.status()["run"]
                self.assertEqual(run["state"], "complete", run)
                self.assertEqual(run["refinement_mode"], "ik")
                self.assertEqual(run["action_refinement_modes"], {"1":"ai"})
                self.assertEqual([skill for skill, _ in calls if skill.startswith("grasp-")], ["grasp-right-cup-dp"])
                ik, = [args for _, args in calls if "ik_grasp" in args]
                self.assertEqual((ik["ik_grasp"], ik["first_frame"], ik["last_frame"]), ("kettle", 330, 530))
                with self.assertRaises(Conflict):
                    runner.start(task["id"], "start", rid, action_ids=[1, 3], refinement_mode="ik")
                self.assertEqual(runner.start(task["id"], "start", rid, action_ids=[3, 1],
                                              refinement_mode="ik", action_refinement_modes={"1":"ai"}), run)
            finally:
                runner.close()

    def test_registered_tasks_replace_the_refinement_for_ik(self):
        catalog = TaskCatalog(LIBRARY)
        for task_id, removed in (("sadocupyakan-v2", "correct-cup-wrist-dp"),
                                 ("sadocomplete-kettle-pick", "grasp-kettle-dp")):
            with self.subTest(task=task_id):
                ai, _ = catalog.planning_inputs(task_id, "ai")
                ik, _ = catalog.planning_inputs(task_id, "ik")
                self.assertIn(removed, [s["skill"] for s in ai])
                self.assertNotIn(removed, [s["skill"] for s in ik])
        self.assertTrue(all(s["args"]["ik_only"] for s in catalog.steps("sadocupyakan-v2", "start", "ik")
                            if s["skill"] in {"approach-cup-ik", "carry-cup-ik"}))
        self.assertEqual(catalog.steps("sadocomplete-kettle-pick", "start", "ik")[-1]["args"],
                         dict(ik_grasp="kettle", first_frame=330, last_frame=530))

    def test_wrong_refinement_incomplete_or_reordered_plan_is_rejected(self):
        for change in ("wrong_object","missing","order"):
            answer = copy.deepcopy(self.decision)
            rows = answer["actions"]
            if change == "wrong_object":
                rows[2]["refinement_skill"] = "grasp-chakin-dp"
            elif change == "missing":
                rows.pop()
            else:
                rows[0],rows[1] = rows[1],rows[0]
            with self.subTest(change=change), self.assertRaises(ValueError):
                teaching_plan(self.task,self.source,self.choices,answer)

    def test_registered_recipe_keeps_skill_order_and_arguments(self):
        original = read(LIBRARY/"tasks/sadocupyakan-v2.json")["steps"]
        actions,planned = recipe_plan(original, {"actions":[{"through_step":4,"name":"準備"},
                                                            {"through_step":14,"name":"再生"}]})
        self.assertEqual(actions[1]["first_step"],5)
        self.assertEqual([s["action_ids"] for s in planned],[[1]]*4+[[2]]*10)
        self.assertEqual(original,[{k:v for k,v in s.items() if k!="action_ids"} for s in planned])
        with self.assertRaises(ValueError):
            recipe_plan(original,{"actions":[{"through_step":12,"name":"途中"}]})

    def test_failed_or_cancelled_understanding_dispatches_no_skills(self):
        for cancel in (False,True):
            with self.subTest(cancel=cancel), TemporaryDirectory() as temp:
                entered = Event()
                def unavailable(task, recipe, dest, mode, stop):
                    entered.set()
                    if cancel:
                        stop.wait(5)
                        raise InterruptedError()
                    raise ValueError("test model unavailable")
                execute = Mock()
                runner = TaskRunner(LIBRARY, Path(temp), "recorded", execute, planner=unavailable)
                try:
                    rid = str(uuid4())
                    runner.start("sadocomplete","start",rid)
                    self.assertTrue(entered.wait(2))
                    if cancel:
                        runner.cancel(rid)
                    until = time.monotonic()+3
                    while runner.status()["run"]["state"] in ("running","stopping") and time.monotonic()<until:
                        time.sleep(.01)
                    run = runner.status()["run"]
                    self.assertEqual(run["state"],"stopped" if cancel else "error")
                    if not cancel:
                        self.assertEqual(run["error"]["code"],"task_understanding_failed")
                    self.assertEqual(runner.start("sadocomplete","start",rid)["state"],run["state"])
                    execute.assert_not_called()
                    execute.finish.assert_not_called()
                finally:
                    runner.close()

    def test_shipped_teaching_reuses_verified_events_before_gpu_inference(self):
        # Ollama's served model digest is distinct from the local manifest file hash.
        tag = dict(name=self.source["annotator"],
                   digest="2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd")
        with TemporaryDirectory() as temp, patch.object(qwen_teaching, "run_stage") as stage:
            events, metadata = qwen_teaching.resolve_teaching(
                self.task, self.profile, LIBRARY, self.bundle, Path(temp), tag, Event(), allow_inference=False)
        stage.assert_not_called()
        self.assertEqual(metadata["visual_source"], "verified")
        self.assertEqual(events, self.source)

    def test_new_teaching_builds_then_reuses_matching_visual_cache(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            evidence = root/"evidence"
            evidence.mkdir()
            ref = self.source["reference"]
            manifest = dict(ref, sha256={"trajectory.npz":ref["sha256"]})
            write(root/"manifest.json",manifest)
            recording = self.source["recording_manifest_sha256"]
            (evidence/"views").mkdir()
            view = evidence/"views"/"view-00001.jpg"
            view.write_bytes(b"recorded camera view")
            write(evidence/"observations.json",dict(source=ref["session"],episode=ref["episode"],
                  recording_manifest_sha256=recording, image_sha256={},
                  view_sha256={view.name:sha256(view.read_bytes()).hexdigest()}))
            (evidence/"hand-motion.csv").write_text("motion")
            (evidence/"palm-up.csv").write_text("orientation")
            tool = root/"infer"
            tool.write_text("test inference")
            profile = copy.deepcopy(self.profile)
            profile["reference"]["bundle_sha256"] = sha256((root/"manifest.json").read_bytes()).hexdigest()
            task = dict(self.task, teaching_events={"evidence":"evidence"})
            tag = {"name":self.source["annotator"],"digest":"model-v1"}
            def stage(cmd, stop, log):
                if cmd[0] == "-m":
                    write(Path(cmd[5]),self.source)
            with patch.object(qwen_teaching,"INFER",tool), patch.object(qwen_teaching,"run_stage",side_effect=stage) as subprocess:
                def resolve():
                    return qwen_teaching.resolve_teaching(task,profile,LIBRARY,root,root/"cache",tag,Event())[1]
                with self.assertRaisesRegex(RuntimeError, "事前準備"):
                    qwen_teaching.resolve_teaching(task, profile, LIBRARY, root, root/"cache", tag, Event(),
                                                  allow_inference=False)
                subprocess.assert_not_called()
                first = resolve()
                self.assertEqual(first["visual_source"],"inferred")
                self.assertEqual(resolve()["visual_source"],"cache")
                self.assertEqual(subprocess.call_count,3)
                tilt_command = subprocess.call_args_list[1].args[0]
                holds_path = root/"cache"/first["evidence_key"]/"holds/qwen.raw.json"
                self.assertEqual(tilt_command[tilt_command.index("--hold-events")+1], str(holds_path))
                write(evidence/"vessel-positions.json", {"samples":[]})
                with_vessels = resolve()
                self.assertNotEqual(with_vessels["evidence_key"], first["evidence_key"])
                self.assertEqual(resolve()["visual_source"], "cache")
                (evidence/"hand-motion.csv").write_text("different")
                self.assertNotEqual(resolve()["evidence_key"], with_vessels["evidence_key"])
                self.assertEqual(subprocess.call_count,9)
                view.write_bytes(b"changed without updating the recording manifest")
                with self.assertRaisesRegex(ValueError,"Image differs"):
                    resolve()
                self.assertEqual(subprocess.call_count,9)


class SavedPlanTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.runs = self.root/"runs"
        self.runs.mkdir()
        stack.enter_context(patch.object(task_understanding, "LIBRARY", LIBRARY))
        stack.enter_context(patch.object(task_understanding, "MANIFESTS", self.root/"manifests"))
        self.manifest = task_understanding.model_manifest()
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_bytes(b"installed model revision")
        tag = dict(name=task_understanding.MODEL, digest="served-model-digest")
        self.model = stack.enter_context(patch.object(task_understanding, "installed_model", return_value=tag))
        self.task = read(LIBRARY/"tasks/sadocupyakan-v2.json")
        self.profile = read(LIBRARY/"profiles/sadocupyakan-v2.json")
        self.job = dict(task=self.task, recipe=self.task["steps"])
        decision = {"actions":[{"name":"教示の再生", "through_step":len(self.job["recipe"])}]}
        self.answer = decision, dict(thinking_used=True, duration_ns=28_000_000_000)
        self.qwen = stack.enter_context(patch.object(task_understanding, "ask_qwen", return_value=self.answer))

    def new_run(self):
        directory = self.runs/str(uuid4())
        (directory/"profiles").mkdir(parents=True)
        write(directory/"profiles"/(self.task["id"]+".json"), self.profile)
        return directory

    def plan(self, directory, stop=None):
        return task_understanding.TaskUnderstanding().plan(self.job, directory, stop or Event())

    def test_two_runs_share_one_durable_generation_and_preserve_its_origin(self):
        first, second = self.new_run(), self.new_run()
        entered, release = Event(), Event()
        def delayed(*args):
            entered.set()
            self.assertTrue(release.wait(5))
            return self.answer
        self.qwen.side_effect = delayed
        with ThreadPoolExecutor(2) as pool:
            one = pool.submit(self.plan, first)
            self.assertTrue(entered.wait(5))
            call = json.loads((first / "skill-calls.jsonl").read_text())
            self.assertEqual((call["event"], call["service"]), ("call", "qwen-model"))
            self.assertIn(self.task["name"], call["purpose"])
            two = pool.submit(self.plan, second)
            release.set()
            generated, reused = one.result(timeout=5), two.result(timeout=5)
        self.assertEqual(generated["plan_result"]["source"], "generated")
        self.assertEqual(reused["plan_result"]["source"], "reused")
        self.assertEqual(reused["plan_result"]["source_run_id"], first.name)
        self.assertEqual(reused["actions"], generated["actions"])
        self.assertEqual(reused["steps"], generated["steps"])
        self.assertEqual(read(second/"qwen-decision.json")["plan_result"], reused["plan_result"])
        self.assertFalse((second / "skill-calls.jsonl").exists())
        returned = json.loads((first / "skill-calls.jsonl").read_text().splitlines()[1])
        self.assertEqual((returned["id"], returned["event"]), (call["id"], "return"))
        self.model.assert_called_once()
        self.qwen.assert_called_once()
        self.model.side_effect = self.qwen.side_effect = AssertionError("saved plan must work offline")
        self.assertEqual(self.plan(second), reused)
        self.assertEqual(self.plan(self.new_run())["plan_result"]["source_run_id"], first.name)

    def test_modified_inputs_and_damaged_store_generate_new_plans(self):
        first = self.plan(self.new_run())
        self.profile["detection_attempts"] += 1
        new_profile = self.plan(self.new_run())
        self.assertEqual(new_profile["plan_result"]["source"], "reused")
        self.assertEqual(new_profile["plan_result"]["source_run_id"], first["plan_result"]["source_run_id"])
        self.qwen.assert_called_once()
        self.manifest.write_bytes(b"updated model revision")
        new_model = self.plan(self.new_run())
        self.assertEqual(new_model["plan_result"]["source"], "generated")
        keys = {p["plan_result"]["key"] for p in (first, new_profile, new_model)}
        self.assertEqual(len(keys), 3)
        path = self.runs/"plans"/self.task["id"]/(new_model["plan_result"]["key"]+".json")
        damaged = read(path)
        damaged["result"]["plan"]["steps"].pop()
        write(path, damaged)
        self.assertEqual(self.plan(self.new_run())["steps"], new_model["steps"])
        self.assertEqual(self.qwen.call_count, 3)

    def test_preparation_builds_the_cache_without_making_a_run(self):
        prepared = task_understanding.TaskUnderstanding().plan(
            self.job, self.runs/".plan-preparation", Event(), prepared_profiles={self.task["id"]: self.profile})
        self.assertEqual(prepared["plan_result"]["source"], "prepared")
        self.assertIsNone(prepared["plan_result"]["source_run_id"])
        self.assertEqual([path.name for path in self.runs.iterdir()], ["plans"])
        self.qwen.side_effect = AssertionError("prepared plan must be available to the first run")
        first = self.plan(self.new_run())
        self.assertEqual(first["plan_result"]["key"], prepared["plan_result"]["key"])
        self.assertEqual(first["steps"], prepared["steps"])

    def test_live_service_prepares_plans_before_listening(self):
        def warmup(*args, **kwargs):
            prepare.assert_called_once()
            return dict(model=task_understanding.MODEL, done_reason="load")

        def check_serving(service):
            self.assertIsInstance(service, task_understanding.TaskUnderstanding)
            prepare.assert_called_once()

        with patch.object(task_understanding, "MODE", "live"), \
             patch.object(task_understanding.sys, "argv", ["task_understanding.py"]), \
             patch.object(task_understanding.signal, "signal"), \
             patch.object(task_understanding, "request_json", side_effect=warmup) as preload, \
             patch.object(task_understanding, "prepare_registered_plans") as prepare, \
             patch.object(task_understanding, "serve", side_effect=check_serving) as serve:
            task_understanding.main()
        serve.assert_called_once()
        preload.assert_called_once()
        self.assertEqual(preload.call_args.args[2]["keep_alive"], -1)
        self.assertEqual(preload.call_args.kwargs["timeout"], 300)

    def test_prepare_vision_before_short_requests(self):
        catalog = Mock()
        catalog.tasks = {
            "recipe": dict(id="recipe", steps=[]),
            "teaching": dict(id="teaching", teaching_events={"evidence": "new"}),
        }
        catalog.planning_inputs.return_value = ([], [])
        with patch("kata.tasks.TaskCatalog", return_value=catalog), \
             patch.object(task_understanding.TaskUnderstanding, "plan", return_value={"plan_result": {}}) as plan:
            task_understanding.prepare_registered_plans(Event())
        self.assertEqual([call.args[0]["task"]["id"] for call in plan.call_args_list], ["teaching", "recipe"])

    def test_saved_teaching_skips_visual_inference_and_tracks_changed_hand_data(self):
        self.task = read(LIBRARY/"tasks/sadocomplete.json")
        source = read(LIBRARY/"annotations"/self.task["teaching_events"]["verified"]["file"])
        self.task["teaching_events"] = {"evidence":"evidence"}
        self.profile = read(LIBRARY/"profiles/sadocomplete.json")
        self.profile["grasps"] = {}  # This cache fixture requests reference-only actions.
        self.job = dict(task=self.task, recipe=[])
        evidence = self.root/"evidence"
        evidence.mkdir()
        write(evidence/"observations.json", dict(source=source["reference"]["session"], episode=source["reference"]["episode"],
              recording_manifest_sha256=source["recording_manifest_sha256"], view_sha256={}))
        write(self.root/"manifest.json", {"reference":source["reference"]})
        (evidence/"hand-motion.csv").write_text("original")
        (evidence/"palm-up.csv").write_text("original")
        inference_script = self.root/"infer"
        inference_script.write_text("fixture visual interpreter")
        decision = {"actions":[dict(id=a["id"], name=a["object"], refinement_skill=None) for a in source["actions"]]}
        self.qwen.return_value = decision, self.answer[1]
        with patch.object(task_understanding, "BUNDLE", self.root), patch.object(qwen_teaching, "INFER", inference_script), \
                patch.object(task_understanding, "resolve_teaching", return_value=(source, {"visual_source":"inferred"})) as vision:
            first = self.plan(self.new_run())
            self.assertEqual(self.plan(self.new_run())["plan_result"]["source"], "reused")
            vision.assert_called_once()
            self.qwen.assert_called_once()
            (evidence/"hand-motion.csv").write_text("new finger angles")
            updated = self.plan(self.new_run())
            self.assertEqual(updated["plan_result"]["source"], "generated")
            self.assertNotEqual(updated["plan_result"]["key"], first["plan_result"]["key"])
            self.assertEqual((vision.call_count, self.qwen.call_count), (2, 2))

    def test_restore_matching_pre_upgrade_result_without_model_inference(self):
        old = self.new_run()
        original = self.plan(old)
        shared = self.runs/"plans"/self.task["id"]/(original["plan_result"]["key"]+".json")
        shared.unlink()
        original.pop("plan_result")
        receipt = read(old/"qwen-decision.json")
        receipt.pop("plan_result")
        write(old/"task-plan.json", original)
        write(old/"qwen-decision.json", receipt)
        write(old/"state.json", dict(state="complete", task=self.task["id"], run_id=old.name))
        self.qwen.side_effect = AssertionError("completed plan should be imported")
        rebuilt = self.plan(self.new_run())
        use = rebuilt.pop("plan_result")
        self.assertEqual((use["source"],use["source_run_id"]), ("reused",old.name))
        self.assertEqual(rebuilt, original)
        self.assertEqual(read(shared)["result"]["plan"], original)
        self.assertEqual(read(old/"qwen-decision.json"), receipt)

    def test_cancelled_or_invalid_decision_does_not_publish_a_result(self):
        stop = Event()
        def cancelled(*args):
            stop.set()
            return self.answer
        self.qwen.side_effect = cancelled
        with self.assertRaises(InterruptedError):
            self.plan(self.new_run(), stop)
        self.qwen.side_effect = None
        self.qwen.return_value = {"actions":[]}, {}
        with self.assertRaises(ValueError):
            self.plan(self.new_run())
        self.assertEqual(list((self.runs/"plans").glob("*/*.json")), [])
        self.qwen.return_value = self.answer
        self.assertEqual(self.plan(self.new_run())["plan_result"]["source"], "generated")


if __name__ == "__main__":
    unittest.main()
