"""Recovery at a stopped observation boundary, never by replaying a motion."""
from time import monotonic_ns

from kata.detection import ObservationUnavailable
from . import preview


class MissingSample(ObservationUnavailable):
    """A measurement window ended empty. Invalid joint data is a separate fault."""


def warn(motion, code, message):
    preview.publish_warning(motion, f"警告：{code}　{message}", monotonic_ns(), code=code)


def recheck(job, code, label, error, motion=None):
    """Qwen may authorize a new reading only. Return its exclusive time boundary."""
    if (not isinstance(job, dict) or job.get("mode") != "live" or not job.get("run_id")
            or getattr(job, "uses_startup_scene", False) or not hasattr(job, "ask")):
        raise error
    if motion is not None:
        motion.check()
    review = job.ask("assess-task-readiness", failure=str(error), recheck_id=code,
                     checkpoint=f"{code}　現在位置で{label}を再計測。動作は再生しない")
    if motion is not None:
        motion.check()
    if review.get("decision") != "can_continue":
        raise error
    if motion is not None:
        warn(motion, code, f"{error}。Qwenの判断により{label}を再計測します。")
    return monotonic_ns()


def read_again(job, code, label, read, *, motion=None, failures=(ObservationUnavailable,)):
    """The callback must only observe/validate. A failed second read propagates."""
    try:
        return read(0)
    except failures as exc:
        after = recheck(job, code, label, exc, motion)
    return read(after)
