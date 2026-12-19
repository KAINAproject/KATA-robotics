from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from kata.tasks import TaskRunner, read
from kata.task_plan import configured_teaching, teaching_choices, teaching_plan


class SelectableDP3(TestCase):
    def check_run(self, mode, overrides, expected, name="sadocompletev2.8"):
        with TemporaryDirectory() as tmp, patch("kata.tasks.Thread") as worker:
            runner = TaskRunner(Path("/kata/library"), Path(tmp), "live", None, planner=True)
            ui = next(t for t in runner.status()["tasks"] if t["id"] == name)
            self.assertTrue(ui["selectable_dp3"])
            self.assertEqual(ui["refinement_action_ids"], [1,3,6,9,11,13])
            run = runner.start(name, "start", str(uuid4()), action_ids=[3,9,11,13],
                               refinement_mode=mode, action_refinement_modes=overrides)
            task = worker.call_args.kwargs["args"][0]
            config = read(Path(tmp)/run["run_id"]/"profiles/sadocomplete.json")
            self.assertEqual({k for k in config if k.endswith("_dp3")}, expected)
            cat = runner.catalog
            source = cat.verified_annotation(task)
            choices = teaching_choices(source, config, cat.skills)
            decision, ik = configured_teaching(task, source, choices, cat.skills)
            actions, steps = teaching_plan(task, source, choices, decision, ik)
            runner.planner = lambda *_: dict(schema="kata-task-plan-v1", task=name, model="test",
                                             input_sha256="test", actions=actions, steps=steps)
            steps, _ = runner._accept_plan(task, [], Path(tmp)/run["run_id"])
            for i in (3,9,11,13):
                step = next(s for s in steps if i in s["action_ids"] and s["skill"] == "replay-taught-section")
                if i != 13:
                    self.assertIn("ik_grasp", step["args"])
            self.assertEqual(run["action_refinement_modes"], overrides or {})

    def test_table_xy(self):
        task = "sadocompletev2.8-xy"
        self.check_run("ai", {}, {"kettle_dp3", "chasen_dp3", "chakin_dp3", "caddy_dp3"}, task)
        self.check_run("ik", {}, set(), task)
        self.check_run("ik", {"11":"ai"}, {"chasen_dp3"}, task)

    def test_default(self):
        self.check_run(None, None, {"kettle_dp3","chasen_dp3","chakin_dp3","caddy_dp3"})

    def test_ik(self):
        self.check_run("ik", {}, set())

    def test_mixed(self):
        self.check_run("ai", {"3":"ik","13":"ik"}, {"chakin_dp3","chasen_dp3"})
        self.check_run("ik", {"13":"ai"}, {"caddy_dp3"})
