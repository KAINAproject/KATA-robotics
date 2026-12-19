import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

from scipy.spatial.transform import Rotation

from kata.display_pose import DisplayToolPoses
from kata.foxglove_tools import OperatorTools
from kata.object_timeline import RecordedTools


def observation(x, frame, *, source="observed", yaw=0, constraint="full"):
    return dict(id="kettle", position_m=[x, 0., 0.], model_size_m=[.1, .1, .1],
                bounds_m=[[round(x-.05, 4), -.05, -.05], [round(x+.05, 4), .05, .05]],
                position_source=source, observed_ns=str(frame * 200_000_000),
                orientation_xyzw=Rotation.from_euler("z", yaw, degrees=True).as_quat().tolist(),
                orientation_source="mesh_fit" if source == "observed" else source,
                orientation_constraint=constraint, orientation_observed_ns=str(frame * 200_000_000))


class StationaryToolsTest(unittest.TestCase):
    def setUp(self):
        self.display = DisplayToolPoses({})

    def shown(self, obj, held=False):
        return self.display.update([obj], obj["observed_ns"], {"kettle": "left"} if held else {})[0]

    def test_first_resolved_spout_replaces_the_unknown_heading_on_that_frame(self):
        self.shown(observation(.30, 0, constraint="ambiguous"))
        measured = observation(.30, 1, yaw=1.25)
        self.assertEqual(self.shown(measured)["orientation_xyzw"], measured["orientation_xyzw"])

    def test_partial_or_missing_rotation_keeps_last_fix_while_position_updates(self):
        fixed = self.shown(observation(.30, 0, yaw=65))["orientation_xyzw"]
        for frame in range(1, 15):
            obj = observation(.34, frame, constraint="ambiguous" if frame < 8 else "axis_only")
            obj["orientation_xyzw"] = Rotation.from_euler("x", 50, degrees=True).as_quat().tolist()
            shown = self.shown(obj)
            self.assertEqual(shown["orientation_xyzw"], fixed)
        self.assertEqual(shown["position_m"][0], .34)
        missing = observation(.34, 15)
        del missing["orientation_xyzw"]
        self.assertEqual(self.shown(missing)["orientation_xyzw"], fixed)
        self.assertEqual(self.shown(obj, held=True)["orientation_xyzw"], fixed)
        carried = observation(.35, 16, source="hand_estimate", constraint="ambiguous", yaw=80)
        self.assertEqual(self.shown(carried, held=True), carried)

    def test_jitter_bounds_and_fresh_evidence_for_unexpected_move(self):
        initial = self.shown(observation(.30, 0))
        for frame, x in enumerate([.302, .293, .299, .304, .34, .30, .34], 1):
            raw = observation(x, frame)
            shown = self.shown(raw)
            self.assertEqual(shown["position_m"], initial["position_m"])
            self.assertEqual(shown["bounds_m"], initial["bounds_m"])
            self.assertEqual(shown["observed_ns"], raw["observed_ns"])
            self.assertEqual(raw["position_m"][0], x)

        # Repeated snapshots, occlusion and the gap before reacquisition don't count.
        for _ in range(5):
            self.assertEqual(self.shown(observation(.34, 7))["position_m"][0], .30)
        self.assertEqual(self.shown(observation(.34, 7, source="last_seen"))["position_m"][0], .30)
        for frame, x in [(18, .34), (19, .342)]:
            self.assertEqual(self.shown(observation(x, frame))["position_m"][0], .30)
        self.assertEqual(self.shown(observation(.341, 20))["position_m"][0], .341)
        self.assertEqual(self.shown(observation(.344, 21))["position_m"][0], .341)

    def test_live_camera_stream_follows_a_push_and_settles_at_the_new_location(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            library = root / "operator-tools"
            library.mkdir()
            (library / "catalog.json").write_text(json.dumps({"kettle": {"label": "やかん", "size_m": [.1]*3}}))
            view = OperatorTools({"ee_frame": "robot"}, None, root, root, root)
            ch = Mock()
            start = time.time_ns()
            run = dict(run_id="test", task="unknown", state="complete")
            def sample(frame, x):
                packet = dict(session="1", sequence=frame, monotonic_ns=time.monotonic_ns(),
                              timestamp_ns=str(start + frame*200_000_000), centers={"kettle": [x, 0., 0.]})
                view.path.write_text(json.dumps(packet))
                view.poll(ch, run, "live", {})
                return ch.log.call_args.args[0]["objects"][0]["position_m"][0]

            xs = [.30, .303, .296, .32, .34, .36, .38, .40, .401, .399, .403]
            seen = [sample(i, x) for i, x in enumerate(xs)]
            self.assertEqual(seen[:5], [.30]*5)
            self.assertEqual(seen[5:9], [.34, .36, .38, .40])
            self.assertEqual(seen[9:], [.40, .40])

    def test_held_estimates_follow_even_with_unchanged_optical_stamp(self):
        self.shown(observation(.30, 0))
        self.assertEqual(self.shown(observation(.303, 1))["position_m"][0], .30)
        measured = observation(.305, 2, yaw=5)
        self.assertEqual(self.shown(measured, held=True), measured)
        for x, yaw in [(.37, 22), (.385, 43)]:
            carried = observation(x, 2, source="hand_estimate", yaw=yaw)
            self.assertEqual(self.shown(carried), carried)
        released = observation(.385, 2, source="last_estimate", yaw=43)
        self.assertEqual(self.shown(released), released)
        self.assertEqual(self.shown(observation(.388, 3, yaw=45))["position_m"], released["position_m"])
        for frame in range(4, 7):
            placed = self.shown(observation(.41, frame, yaw=43))
        self.assertEqual(placed["position_m"][0], .41)

    def test_stationary_rotations_respect_symmetry_and_confirm_a_real_turn(self):
        rest = self.shown(observation(.30, 0))["orientation_xyzw"]
        for frame in range(1, 10):
            o = observation(.30, frame, yaw=100, constraint="axis_only")
            if frame % 2:
                o["orientation_xyzw"] = [-x for x in o["orientation_xyzw"]]
            self.assertEqual(self.shown(o)["orientation_xyzw"], rest)
        self.assertEqual(self.shown(observation(.30, 10, yaw=160))["orientation_xyzw"], rest)
        self.assertEqual(self.shown(observation(.30, 11, yaw=-2))["orientation_xyzw"], rest)
        for frame in range(12, 18):
            turned = self.shown(observation(.30, frame, yaw=60))
        self.assertAlmostEqual(Rotation.from_quat(turned["orientation_xyzw"]).as_euler("zyx", degrees=True)[0], 60)
        self.assertEqual(turned["position_m"], [.30, 0., 0.])

    def test_seeking_before_or_after_a_grasp_matches_forward_playback(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            meta = dict(task="tea", origin_ns=0, fps=5)
            with ZipFile(folder / "tea.zip", "w") as z:
                z.writestr("index.json", json.dumps(meta))
            xs = [.3, .305, .298, .308, .312, .348, .351, .348, .352, .4, .402, .401]
            samples = [[str(i*200_000_000), [observation(x, i)]] for i, x in enumerate(xs)]
            with gzip.open(folder / "tea.tracks.json.gz", "wt") as f:
                json.dump(dict(recording=meta, samples=samples), f)
            def open_track():
                return RecordedTools("tea", folder, folder, intervals=[("kettle", "left", 3, 7)])

            playback = open_track()
            expected = [playback.sample(i) for i in range(len(xs))]
            positions = [packet["objects"][0]["position_m"][0] for packet in expected]
            self.assertEqual(positions, [.3, .3, .3, *xs[3:7], .351, .351, .351, .351, .401])
            seek = open_track()
            for i in [11, 0, 8, 3, 10, 4]:
                self.assertEqual(seek.sample(i), expected[i])
