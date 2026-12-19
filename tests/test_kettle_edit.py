from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from kata.kettle_edit import KettleTrajectoryEditor, SAVE_FILE, StaleKettleEdit, with_saved_edit
from kata.modules import read
from kata.tasks import TaskRunner


LIBRARY = Path("/kata/library")
PROFILE = LIBRARY / "profiles" / "sadocomplete.json"


class KettleEditTest(unittest.TestCase):
    def test_save_previews_first_and_only_new_live_runs_use_the_same_teaching_edit(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        editor = KettleTrajectoryEditor(PROFILE, root)
        preview = self.enterContext(patch("kata.kettle_edit.request_json", return_value={"current": {}, "draft": {}}))
        active = editor.edit()
        settings = dict(seat_offset_mm=[12., -1., 8.], clearance_mm=64.,
                        waypoints=[dict(progress=50, offset_mm=[4., 0., 6.])])
        body = dict(revision=active["revision"], settings=settings)
        editor.edit(body)
        self.assertFalse((root / SAVE_FILE).exists())
        repeated = dict(settings, waypoints=settings["waypoints"] * 2)
        with self.assertRaisesRegex(ValueError, "経由点が複数"):
            editor.edit(dict(body, settings=repeated), save=True)
        self.assertEqual(preview.call_args.args[2]["draft"], settings)
        with self.assertRaisesRegex(ValueError, "30 mm"):
            editor.edit(dict(body, settings=dict(settings, seat_offset_mm=[25., 25., 0.])), save=True)
        self.assertFalse((root / SAVE_FILE).exists())

        saved = editor.edit(body, save=True)
        self.assertEqual(saved["saved"], settings)
        original = read(PROFILE)
        pinned = with_saved_edit(original, root)
        self.assertEqual(pinned["kettle_return"]["seat_offset_m"], [.012, -.001, .008])
        self.assertEqual(pinned["kettle_return"]["clearance_m"], .064)
        self.assertEqual(pinned["kettle_return"]["transfer_waypoints"], [dict(progress=50, offset_m=[.004, 0., .006])])
        self.assertEqual(pinned["grasps"], original["grasps"])
        self.assertEqual(with_saved_edit(dict(original, reference={"episode": -1}), root)["kettle_return"],
                         original["kettle_return"])
        with self.assertRaises(StaleKettleEdit):
            editor.edit(body, save=True)

        for mode, expected in (("live", pinned), ("recorded", original)):
            with self.subTest(mode=mode):
                runner = TaskRunner(LIBRARY, root, mode, lambda *args: {"outputs": {}})
                try:
                    run = runner.start("sadocomplete", "home", str(uuid4()), action_ids=[5])
                    snapshot = read(root / run["run_id"] / "profiles" / "sadocomplete.json")
                    self.assertEqual(snapshot, expected)
                finally:
                    runner.close()
