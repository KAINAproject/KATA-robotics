"""Append skill and model calls to the history consumed by the Foxglove bridge."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import logging
from pathlib import Path
from time import monotonic_ns, time_ns
from uuid import uuid4


BACKGROUND_CALLS = Path("plans/background-calls.jsonl")


def record_call(path, step, skill, parent, call_id, event, **fields):
    with path.open("a", encoding="utf-8") as stream:
        # Executor and inference services can append to the same run concurrently.
        fcntl.flock(stream, fcntl.LOCK_EX)
        row = dict(step=step, skill=skill, parent=parent, id=call_id, event=event,
                   monotonic_ns=monotonic_ns(), time_ns=time_ns(), **fields)
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


@dataclass(frozen=True)
class QwenTrace:
    path: Path
    step: int = 0
    parent: str | None = None

    @classmethod
    def for_job(cls, job):
        from .modules import run_dir
        return cls(run_dir(job) / "skill-calls.jsonl", job.get("step", 0), job.get("skill_call_id"))

    @classmethod
    def background(cls, runs):
        return cls(runs / BACKGROUND_CALLS)

    @contextmanager
    def call(self, purpose):
        call_id = str(uuid4())

        def emit(event, **fields):
            try:
                if event == "call":
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                record_call(self.path, self.step, "qwen", self.parent, call_id, event, **fields)
            except OSError as exc:
                logging.warning("Qwenの呼び出し履歴を書き込めません（%s）: %s", self.path, exc)

        emit("call", service="qwen-model", purpose=purpose)
        try:
            yield
        except (InterruptedError, KeyboardInterrupt, SystemExit):
            emit("interrupted")
            raise
        except Exception as exc:
            emit("error", error=dict(message=str(exc)))
            raise
        else:
            emit("return")
