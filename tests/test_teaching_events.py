import json
import math
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

from kata.hand_events import finger_changes, hold_windows, tilt_changes
from kata.teaching_events import apply_geometry, compile_events, reviewed_liquids


def action(kind, hand, obj, times, **fields):
    start, event, end = times
    return dict(action=kind, hand=hand, object=obj, start_s=start, event_s=event, end_s=end,
                confidence="high", destination="center_table" if kind=="place" else None, **fields)


class TeachingEventTest(unittest.TestCase):
    def test_flex_then_preshape_and_grasp_share_one_hold(self):
        angles = [0,0,15,16,16,16,16,30,32,32,32,18,0,0]
        changes = finger_changes(list(range(len(angles))), angles)
        self.assertEqual([c["change"] for c in changes], ["flex","flex","extend"])
        hold, = hold_windows({"right":changes}, 13)
        self.assertEqual(len(hold["flex"]), 2)
        self.assertEqual(hold["extend"]["to_deg"], 0)

    def test_closed_at_start_and_shallow_grip(self):
        times = list(range(7))
        changes = finger_changes(times, [15,15,15,15,7,1,1])
        hold, = hold_windows({"left":changes}, 6)
        self.assertEqual((hold["flex"],hold["window"]), ([],[0,6]))
        steady, = hold_windows({"left":[]}, 6)
        self.assertIsNone(steady["extend"])
        self.assertEqual(steady["window"], [0,6])

    def test_tilt_requires_a_return_and_is_not_a_liquid_label(self):
        def poses(degrees):
            return [(t, (math.sin(math.radians(a)),0,math.cos(math.radians(a)))) for t,a in enumerate(degrees)]
        candidate, = tilt_changes(poses([0,0,20,40,18,0,0]))
        self.assertEqual(candidate["peak_s"], 3)
        self.assertNotIn("action", candidate)
        self.assertEqual(tilt_changes(poses([0,5,20,32,40,40])), [])

    def test_model_landmark_cannot_move_or_invent_a_finger_event(self):
        c = dict(id="R1", change="flex", from_s=3, event_s=4, to_s=5)
        obs = dict(changes={"right":[c]}, holds=[dict(candidate=1,hand="right",flex=[c],extend=None)])
        raw = [action("grasp","right","cloth",(2,6,7), candidate=1),
               action("place","right","cloth",(8,9,10), candidate=1)]
        indexed, unmatched, unused = apply_geometry(raw, obs)
        self.assertEqual((indexed[0]["event_s"], indexed[0]["visual_event_s"]), (4,6))
        self.assertEqual((unmatched, unused), ([raw[1]], []))

    def test_frames_and_refinement_remain_distinct_during_two_hand_overlap(self):
        rows = [action("grasp","right","bowl",(1,2,3)), action("place","right","bowl",(2.5,4,5)),
                action("grasp","left","bowl",(2.5,3,4)), action("other","right","unknown",(5.5,5.6,5.7))]
        info = dict(session="test",episode=0,origin_ns=0,fps=10,frames=61,sha256={"trajectory.npz":"abc"})
        catalog = {"grasp-right":{"teaching_refinement":{"hand":"right","object":"bowl","grasp_window":"cup"}}}
        profile = {"grasps":{"cup":dict(side="right",start_frame=10,end_frame=19)}}
        d = compile_events({"actions":rows}, info, catalog, profile)
        sections = d["reference_sections"]
        self.assertEqual([f for r in sections for f in range(r["start_frame"],r["stop_frame"])], list(range(61)))
        self.assertTrue(any(len(r["action_ids"]) == 2 for r in sections))
        self.assertEqual(sections[-1], dict(start_frame=50,stop_frame=61,action_ids=[]))
        self.assertEqual([a["terminal_refinement"] and a["terminal_refinement"]["skill"] for a in d["actions"]],
                         ["grasp-right", None, None])
        self.assertEqual(len(d["other_events"]), 1)

    def test_tilt_review_uses_only_this_grasp_and_measured_receiver(self):
        infer = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/infer-teaching-events"))
        group = dict(hand="left", candidate=3, window=[0, 12], flex=[dict(from_s=1, to_s=2)], extend=dict(to_s=11))
        tilt = dict(start_s=5, peak_s=7, return_s=9)
        frames = [(i, f"frame{i}") for i in range(13)]
        grips = {(3, "left"): dict(object="bowl", event_s=2, confidence="high"),
                 (3, "right"): dict(object="whisk", event_s=2, confidence="high"),
                 (2, "left"): dict(object="kettle", event_s=1, confidence="high")}
        joints = {7: {f"L_{axis}_cm": "12" for axis in "xyz"}}
        positions = {7: {"waste_bowl": [35, 24, -38]}}
        context, files = infer["tilt_context"](group, tilt, frames, grips, joints, positions)
        self.assertIn('"object": "bowl"', context)
        self.assertNotIn('"object": "whisk"', context)
        self.assertNotIn('"object": "kettle"', context)
        self.assertIn('7s wrist=[12.0, 12.0, 12.0] vessels={"waste_bowl":[35,24,-38]}', context)
        self.assertEqual(files, [name for _, name in frames if name in files])
        self.assertTrue({"frame0", "frame7", "frame12"}.issubset(files))
        no_fixes, _ = infer["tilt_context"](group, tilt, frames, {}, joints, {})
        self.assertNotIn("vessels=", no_fixes)
        self.assertNotIn("Earlier grasp review", no_fixes)

    def test_directed_tips_take_their_label_from_the_recipient(self):
        infer = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/infer-teaching-events"))
        answer = dict(object="bowl", liquid_visible=False, confidence="medium", evidence="rim tips then returns",
                      other_receiver=None)
        for relation, expected in [("tip_into_tea_bowl", ("pour", "bowl")),
                                   ("tip_into_waste_bowl", ("discard", "waste_bowl")),
                                   ("carry_or_reorient", ("other", None)),
                                   ("unresolved", ("uncertain", None)),
                                   ("tip_into_other_waste_receiver", ("uncertain", None))]:
            with self.subTest(relation=relation):
                row = infer["vessel_review"](dict(answer, relation=relation))
                self.assertEqual((row["assessment"], row["destination"]), expected)
                self.assertFalse(row["liquid_visible"])

    def test_tilt_review_rejects_a_stale_receiver_measurement(self):
        infer = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/infer-teaching-events"))
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory/"hand-motion.csv").write_text("t_s,L_x_cm,L_y_cm,L_z_cm\n1,10,20,30\n")
            source = dict(origin_ns=800000000000001111, source="session", episode=2, recording_manifest_sha256="m")
            sample = dict(t_s=1, stamp_ns=source["origin_ns"] + 1_000_000_000, centers_cm={"bowl": [4, 5, 6]})
            report = dict(source=source, frame="R_shoulder_pitch_v4.0", samples=[sample])
            path = directory/"vessel-positions.json"
            path.write_text(json.dumps(report))
            self.assertEqual(infer["tilt_inputs"](directory, source, None, "model")[2], {1:sample["centers_cm"]})
            sample["stamp_ns"] -= 400_000_000
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Unaligned"):
                infer["tilt_inputs"](directory, source, None, "model")
            with self.assertRaisesRegex(ValueError, "another recording"):
                infer["tilt_inputs"](directory, dict(source, episode=3), None, "model")

    def test_closeup_replaces_only_the_reviewed_excursion(self):
        first = action("pour","left","kettle",(4,5,6),candidate=1)
        later = action("pour","left","kettle",(12,13,14),candidate=1)
        review = dict(tilt_reviews=[dict(candidate=1,tilt=dict(start_s=4,peak_s=5,return_s=6))],actions=[])
        self.assertEqual(reviewed_liquids([first, later], review), ([later],[first]))


if __name__ == "__main__":
    unittest.main()
