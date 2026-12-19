import json
from pathlib import Path
from unittest import TestCase

import numpy as np

from kata.taught import _left_cup_index, _right_cup_fingers


class CupClosureTest(TestCase):
    def test_v3_index_closes_with_middle_and_holds_until_handoff(self):
        library = Path(__file__).resolve().parents[1] / "library"

        def section(task):
            return json.loads((library / "tasks" / f"{task}.json").read_text())["recorded_sections"][0]

        source = section("sadocompletev3")
        with np.load(library / "references" / source["library_bundle"] / "trajectory.npz") as data:
            recording = {key: data[key] for key in ("names", "commands")}
        names = recording["names"].tolist()
        index = [names.index("right_index_" + joint) for joint in ("mp", "pip")]
        ticks = np.arange(446, 552)
        original = recording["commands"][ticks]
        old, new = original.copy(), original.copy()
        _right_cup_fingers(section("sadocompletev2.8-xy-closure"), recording, ticks, old)
        _right_cup_fingers(source, recording, ticks, new)
        np.testing.assert_array_equal(old[:, index], original[:, index])
        np.testing.assert_array_equal(np.delete(new, index, 1), np.delete(old, index, 1))
        np.testing.assert_array_equal(new[[0, 1, -1]], original[[0, 1, -1]])
        for joint in index + [names.index("right_middle_mp")]:
            start, grip = recording["commands"][[447, 550], joint]
            progress = (new[:, joint] - start) / (grip - start)
            t = np.clip((ticks[1:-1] - 447) / 23, 0, 1)
            np.testing.assert_allclose(progress[1:-1], t*t*(3-2*t))

    def test_left_index_follows_middle_through_pour_and_release_only_in_v3(self):
        library = Path(__file__).resolve().parents[1] / "library"
        for task in ("sadocompletev3", "sadocompletev2.8-xy-closure"):
            source = json.loads((library / "tasks" / f"{task}.json").read_text())["recorded_sections"][0]
            with np.load(library / "references" / source["library_bundle"] / "trajectory.npz") as data:
                ticks = np.arange(4350, 6170)
                original = data["commands"][ticks]
                names = data["names"].tolist()
                commands = original.copy()
                _left_cup_index(source, data, ticks, commands)
            expected = original.copy()
            if task == "sadocompletev3":
                for joint in ("mp", "pip"):
                    index = names.index("left_index_" + joint)
                    middle = names.index("left_middle_" + joint)
                    held = (ticks >= 4400) & (ticks <= 6090)
                    np.testing.assert_array_equal(commands[held, index], original[held, middle])
                    active = (ticks > 4370) & (ticks < 6150)
                    expected[active, index] = commands[active, index]
            np.testing.assert_array_equal(commands, expected)

    def test_left_grip_stays_fixed_across_pour_and_placement(self):
        from unittest.mock import patch
        from kata import taught

        library = Path(__file__).resolve().parents[1] / "library"
        source = json.loads((library / "tasks/sadocompletev3.json").read_text())["recorded_sections"][0]
        with np.load(library / "references" / source["library_bundle"] / "trajectory.npz") as data:
            recording = {key: data[key] for key in ("names", "commands")}
        original = dict(source)
        del original["left_cup_hold"]
        with patch.object(taught, "asset", return_value=recording):
            def replay(rule):
                return taught._measured_section(recording, rule, rule["side"], include_fingers=True)["commands"]
            old, new = replay(original), replay(source)
            np.testing.assert_array_equal(new[:, :26], old[:, :26])
            np.testing.assert_array_equal(new[:981], old[:981])
            np.testing.assert_array_equal(new[1278:], old[1278:])
            grip = new[980, 26:]
            np.testing.assert_array_equal(grip[6:8], grip[4:6])
            for begin, end in [(980, 990), (990, 1022), (1022, 1160), (1160, 1257)]:
                path, _, knots = taught.recorded_playback(source, new, begin, end)
                np.testing.assert_array_equal(path[knots], new[begin:end+1])
                np.testing.assert_array_equal(path[:, 26:], np.broadcast_to(grip, (len(path), 12)))
