"""Derive the Episode 8 placement from its immutable 50 Hz measured reference."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.reference_replay.segments import smoothstep
from kata.trajectory.bowl_placement import _whisk_roll_path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build(root, dest):
    src = root / "references/chasenput-3e2417d8"
    assert src.resolve() != dest.resolve()
    info = json.loads((src / "manifest.json").read_text())
    assert digest(src / "trajectory.npz") == info["sha256"]["trajectory.npz"]
    assert (info["session"], info["episode"], info["fps"]) == ("chasenput", 8, 50)
    with np.load(src / "trajectory.npz") as archive:
        data = dict(archive)
    rows = data["commands"]
    joint = data["names"].tolist().index("right_forearm")
    solver = TablePinocchioIK(np.eye(4), json.loads((root / "profiles/sadocomplete.json").read_text())["ik"])
    # Fade at the closed grip and after clearing the bowl. The final ceremony
    # blend starts after the height correction has returned to zero.
    ticks = np.arange(465, 1341)
    height = .010 * smoothstep(np.clip((ticks-465)/30, 0., 1.)) * smoothstep(np.clip((1340-ticks)/100, 0., 1.))
    offsets = np.zeros((len(ticks), 3))
    offsets[:, 2] = height
    # Keep the hand moving while the forearm waits at the bowl observation.
    # Recover the original clock gradually before the fingers start opening.
    lag = np.minimum(np.maximum(ticks-600, 0), 15) * smoothstep(np.clip((946-ticks)/116, 0., 1.))
    angles = np.interp(ticks-lag, np.arange(len(rows)), rows[:, joint])
    original = rows[ticks]
    adjusted = _whisk_roll_path(original, solver, angles, offsets)
    # Ease into the added pitch by bowl arrival and keep it through opening.
    pitch = data["names"].tolist().index("right_wrist_pitch")
    weight = smoothstep(np.clip((ticks-600)/180, 0., 1.)) * smoothstep(np.clip((1250-ticks)/90, 0., 1.))
    span = (ticks >= 600) & (ticks <= 1250)
    pitches = adjusted[span, pitch] + np.deg2rad(10.) * weight[span]
    adjusted[span] = _whisk_roll_path(original[span], solver, angles[span], offsets[span], pitches=pitches)
    adjusted[[0,-1]] = original[[0,-1]]
    xyz = lambda q: np.stack([solver.forward(x)[0, :3, 3] for x in q])
    errors = np.linalg.norm(xyz(adjusted)-xyz(original)-offsets, axis=1)
    print("Max XYZ error mm", errors.max()*1000, "max joint step rad", np.max(abs(np.diff(adjusted[:,:7],axis=0))))
    assert errors.max() < .0005 and np.max(abs(np.diff(adjusted[:,:7],axis=0))) < .1
    np.testing.assert_array_equal(adjusted[:,7:], original[:,7:])
    rows[ticks] = adjusted
    # Keep the released thumb clear until the ceremony blend restores the next pose.
    mpa = data["names"].tolist().index("right_thumb_mpa")
    rows[1100:, mpa] = rows[1100, mpa]
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "trajectory.npz", **data)
    shutil.copyfile(src / "placement.json", dest / "placement.json")
    info["derived_from"] = dict(library_bundle=src.name, bundle_sha256=digest(src/"manifest.json"),
                                trajectory_sha256=info["sha256"]["trajectory.npz"], height_m=.010,
                                mpa_hold_tick=1100, pitch_back_deg=10., pitch_ticks=[600, 780, 1160, 1250],
                                forearm_delay_s=.30, delay_start_tick=600, delay_end_tick=946)
    info["sha256"]["trajectory.npz"] = digest(dest/"trajectory.npz")
    (dest/"manifest.json").write_text(json.dumps(info, indent=2)+"\n")
    print(digest(dest/"manifest.json"))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
