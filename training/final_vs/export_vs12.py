"""Export the validation-selected p+r models. Run from runs/final-vs-01."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from common import DIRS, ROOT, read, sha
from experiment import load, model_output, train
from servo import predict


def export(name):
    keys, lam, mode = read(Path("dev") / f"{name}-selection.json")["p+r"]
    assert keys == "p+r"
    data = load(name, True)
    training = [e for e in data if e["split"] == "train"]
    model = train(training, keys, lam, mode)
    # Compare with the original frozen per-episode predictions, never refit on them.
    for e in data:
        if e["split"] == "train":
            continue
        directory = "dev" if e["split"] == "validation" else "test"
        with np.load(Path(directory) / (e["key"] + ".npz")) as stored:
            np.testing.assert_allclose(model_output(e, model, keys, mode), stored[keys], atol=1e-8)
    median = np.median([e["gt"] for e in training], axis=0)
    # A fixed pregrasp for the IK approach, computed once using training examples only.
    directions, rotations = [], []
    for e in training:
        offset = e["x"][1:e["stop"]] - e["gt"]
        i = int(np.argmin(abs(np.linalg.norm(offset, axis=1) - 22.)))
        directions.append(offset[i])
        rotations.append(e["R"][i+1])
    direction = np.median(directions, axis=0)
    rotation = Rotation.from_matrix(rotations).mean().as_matrix()
    # Choose the stand-off on the demonstrated approach ray using training data only.
    # A long reach can leave a systematic gap for a regularized delta estimator.
    # The caddy needs more overhead clearance to avoid approaching a straight elbow.
    minimum = 22. if name == "caddy" else 15.
    candidates = median + np.arange(minimum, 26.)[:, None] * direction / np.linalg.norm(direction)
    features = np.column_stack((candidates, np.tile(rotation.ravel(), (len(candidates), 1))))
    estimates = predict(model, features) + (candidates if mode == "delta" else 0.)
    pregrasp = candidates[np.argmin(np.linalg.norm(estimates - median, axis=1))]
    dest = ROOT / "library/references/vs12" / f"{name}.json"
    dest.parent.mkdir(exist_ok=True)
    payload = dict(schema="kata-vs12-v1", target=name, input="p_mm+rotation_row_major",
                   output=mode, ridge=lam, training_episodes=len(training), median_mm=median.tolist(),
                   pregrasp_mm=pregrasp.tolist(), pregrasp_rotation=rotation.tolist(),
                   manifest_sha256=read(Path("input.json"))["runs"][name]["manifest"],
                   **{key: value.tolist() for key, value in model.items()})
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    print(name, mode, len(training), "stand-off mm", np.linalg.norm(pregrasp - median), sha(dest), flush=True)


if __name__ == "__main__":
    for tool in DIRS:
        export(tool)
