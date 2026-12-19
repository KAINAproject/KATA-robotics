"""Contract tests for the standalone offline experiments."""

import functools
import operator
import unittest
from pathlib import Path

import numpy as np
from common import DIRS, config, read, sha
from gate import trigger
from servo import correction
from shadow import Shadow


class OfflineTests(unittest.TestCase):
    def test_trigger(self):
        self.assertIsNone(trigger(np.array([50] * 8 + [12, 42, 12])))
        self.assertEqual(trigger(np.zeros(10)), 7)
        self.assertEqual(trigger(np.array([50] * 8 + [20, 22])), 9)

    def test_height(self):
        n = np.array([0.02, 0.04, 1.0])
        n /= np.linalg.norm(n)
        for height in [0.08, 0.085, 0.087, 0.095]:
            x = height * n
            out = correction(x, x, x - 0.2 * n, n, height, 0.085, step=0.0025)
            self.assertGreaterEqual(out @ n, min(0.087, height + 0.0025) - 1e-9)
            self.assertLessEqual(np.linalg.norm(out - x), 0.0025001)

    def test_temporal(self):
        x = Shadow(Path.cwd(), "caddy", np.zeros(3), np.eye(3))
        raw = (np.eye(4), np.zeros((1024, 3)), np.zeros((144, 256, 3), np.uint8))
        self.assertIsNone(x.update(1, *raw, 0))
        with self.assertRaises(ValueError):
            x.update(2, *raw, 3)
        self.assertFalse(x.update(100000001, *raw, 1)["wrist_valid"])
        with self.assertRaises(ValueError):
            x.update(100000001, *raw, 0)
        with self.assertRaises(ValueError):
            x.update(400000001, *raw, 0)

    def test_contract(self):
        m = read(Path("input.json"))
        self.assertEqual(len({x["source"] for x in m["entries"]}), len(m["entries"]))
        for name in DIRS:
            self.assertEqual(m["runs"][name]["ckpt"], config[name + "_dp3"]["sha256"])
            split = m["runs"][name]["split"]
            ids = functools.reduce(operator.iadd, split.values(), [])
            self.assertEqual(len(ids), len(set(ids)))
            for p, h in read(Path("frozen.json"))["training"][name].items():
                self.assertEqual(sha(Path("dev") / p), h)
                self.assertEqual(sha(Path("test") / p), h)

    def test_replay(self):
        for r in read(Path("replay.json")):
            if r["mode"] != "soft2":
                continue
            if r["plant"] == "stuck":
                self.assertNotEqual(r["status"], "settled")
            self.assertFalse(r["height_loss"])
            self.assertLessEqual(max(x["angle_deg"] for x in r["history"]), 2.00001)
            self.assertLessEqual(
                np.max(abs(np.diff([x["u"] for x in r["history"]], axis=0)), initial=0),
                0.045001,
            )

    def test_identical_start(self):
        for split in ("dev", "test"):
            initial = {}
            for r in read(Path(split) / "joined.json"):
                key = r["key"], r["plant"]
                self.assertEqual(
                    initial.setdefault(key, r["history"][0]["q"]), r["history"][0]["q"]
                )
                self.assertTrue(np.isfinite(r["achieved_mm"]))


if __name__ == "__main__":
    unittest.main()
