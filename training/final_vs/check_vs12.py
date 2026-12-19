"""Network-free rehearsal of v2.9 on recorded D435 anchors and simulated joint feedback."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from common import DIRS, ROOT, read
from servo import local_rotation, preclose

sys.path.insert(0, str(ROOT / "tests"))
from test_vs12 import Rehearsal, FakeMotion, simulated_feedback
from kata.trajectory import vs12
from policies.reference_replay.pinocchio_ik import ARM_INDICES


def lagged_feedback(name):
    # Same synthetic response as join.py, at the simulated feedback timestamp.
    # The median following bias is for the plant only, never a policy input.
    history = read(Path("handoffs.json"))
    arm = ARM_INDICES[int(name == "kettle")]
    bias = np.zeros(38)
    bias[arm] = np.median([np.subtract(r["q"], r["u"]) for r in history if r["name"] == name], axis=0)[arm]

    def samples(motion, settings, *, after):
        for command, stamp in simulated_feedback(motion, settings, after=after):
            if not hasattr(motion, "q"):
                motion.q = command + bias
                motion.t0 = stamp
            else:
                ticks = (stamp - motion.t) * 1.e-8
                scale = .5 + .5 * .85**((stamp - motion.t0) * 1.e-8)
                motion.q += (1. - .65**ticks) * (command + scale*bias - motion.q)
            motion.t = stamp
            yield motion.q.copy(), stamp
    return samples


def check_anchor(scene, name, row, split, model, lag):
    ep = row["episode"]
    archive = ROOT / "runs" / DIRS[name]
    with np.load(archive / f"dataset/{ep}.npz") as source, np.load(archive / f"cache/{ep}.npz") as cache:
        y = source["action"].astype(float)
        frame = vs12.Frame(source["origin"], source["axes"], float(cache["offset"]), vs12.MIN_HEIGHT.get(name))
    teacher = frame.root(y[preclose(name, y), :3] * 1000)
    poses = np.tile(np.eye(4), (len(y), 1, 1))
    poses[:, :3, :3] = frame.axes @ local_rotation(y)
    poses[:, :3, 3] = y[:, :3] @ frame.axes.T + frame.origin
    predictions = np.stack([vs12.predict(model, frame, pose) for pose in poses])
    with np.load(Path(split) / f"{name}-{ep}.npz") as data:
        expected = data["p+r"] * .001 @ frame.axes.T + frame.origin
    np.testing.assert_allclose(predictions, expected, atol=1.e-7)
    out = dict(tool=name, episode=ep, split=split, predictions=len(predictions))
    motion = FakeMotion()
    try:
        _, _, report = scene.run(name, xyz=frame.origin.tolist(), normal=frame.axes[:, 2].tolist(),
                                 offset=frame.offset, motion=motion,
                                 feedback=lagged_feedback(name) if lag else simulated_feedback)
    except (ValueError, RuntimeError, AssertionError) as exc:
        return dict(out, failed=str(exc), segments=len(motion.segments))
    hand = int(name == "kettle")
    arm = ARM_INDICES[hand]
    err = lambda key: float(np.linalg.norm(teacher - report[key]) * 1000)
    segments = []
    for label, path, times, kw in motion.segments:
        xyz = np.array([scene.solver.forward(q)[hand, :3, 3] for q in path])
        speed = np.max(np.abs(np.diff(path[:, arm], axis=0)), axis=1) / np.diff(times)
        segments.append(dict(label=label, max_speed_rad_s=float(speed.max()),
                             max_step_rad=float(np.abs(np.diff(path[:, arm], axis=0)).max()),
                             min_height_mm=float(min(map(frame.height, xyz))*1000),
                             seconds=float(times[-1]-times[0])))
    return dict(out, ik_mm=err("entry_m"), predicted_mm=err("predicted_m"), final_mm=err("measured_xyz_m"),
                tracking_mm=report["position_error_m"]*1000, updates=len(report["updates"])-1, segments=segments)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lag", action="store_true")
    lag = parser.parse_args().lag
    output = Path("vs12-ceremony-lag.json" if lag else "vs12-ceremony.json")
    rows = []
    with TemporaryDirectory() as tmp:
        scene = Rehearsal(Path(tmp))
        for name in DIRS:
            model = vs12.load_model(name, scene.cfg[name+"_vs12"])
            for row in read(ROOT / "runs" / DIRS[name] / "dataset/manifest.json")["episodes"]:
                if row["split"] not in ("validation", "test"):
                    continue
                split = "test" if row["split"] == "test" else "dev"
                result = check_anchor(scene, name, row, split, model, lag)
                rows.append(result)
                print({k:v for k, v in result.items() if k != "segments"}, flush=True)
                output.write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
