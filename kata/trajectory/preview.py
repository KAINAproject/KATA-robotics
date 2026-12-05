"""Display copies produced by the skill that owns the reference section or DP output."""
import logging

import numpy as np

from kata.modules import step_dir, write


def section(job, segment_id, times, commands, first_frame):
    directory = step_dir(job)
    try:
        stage = directory / "operator-section.tmp"
        with stage.open("wb") as handle:
            np.savez(handle, segment_id=segment_id, times=times, commands=commands,
                     first_frame=-1 if first_frame is None else first_frame)
        stage.replace(directory / "operator-section.npz")
    except OSError:
        logging.exception("Cannot publish the operator reference section")


def prediction(job, side, points, stamp, *, reference_frame=None, fixture=False):
    try:
        write(step_dir(job) / "operator-prediction.json", dict(side=side, points=np.asarray(points).tolist(),
              timestamp_ns=str(stamp), reference_frame=reference_frame, fixture=fixture))
    except OSError:
        logging.exception("Cannot publish the operator DP prediction")
