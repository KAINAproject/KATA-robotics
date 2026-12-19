"""Run-scoped handoffs between the reference IK and wrist DP skills."""
from hashlib import file_digest

import numpy as np
from tools.reference_ee_kinematics import MODEL_SOURCE, V4_URDF

from kata.modules import read, step_dir, write


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def save_arrays(path, **arrays):
    np.savez(path, **arrays)
    return digest(path)


def read_arrays(path, expected):
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Trajectory handoff changed: {path.name}")
        source.seek(0)
        with np.load(source, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}


def load_approach(job):
    directory = step_dir(job, "approach")
    handoff = read(directory / "handoff.json")
    if handoff["pick"]["side"] != job["args"]["side"] or handoff["plan_step"] != job["inputs"]["plan"]:
        raise ValueError("Cup handoff belongs to a different arm or reference plan")
    if digest(V4_URDF) != handoff["urdf_sha256"] or digest(MODEL_SOURCE) != handoff["joint_contract_sha256"]:
        raise ValueError("Robot model differs between trajectory providers")
    return handoff, read_arrays(directory / "approach.npz", handoff["sha256"])


def boundary_result(job, motion, start, end, output):
    receipt = motion.last_receipt
    boundary = dict(frame=end, sent_ns=receipt["sent_ns"], command=receipt["command"])
    if isinstance(getattr(motion, "bowl_grip", None), dict):
        boundary["bowl_grip"] = motion.bowl_grip
    write(step_dir(job) / "boundary.json", boundary)
    return dict(first_frame=start, last_frame=end, sent_ns=receipt["sent_ns"],
                outputs={output: job["step"], output + "_receipt": boundary})
