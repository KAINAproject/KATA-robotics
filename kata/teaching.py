"""Independent, durable teaching recordings coordinated by the executor."""
import fcntl
from threading import RLock, Thread
import time
from uuid import UUID

from .modules import read, write
from .tasks import Conflict


class TeachingSessions:
    def __init__(self, runner):
        self.runner = runner
        self.index = runner.runs / "latest-teaching.json"
        self.lock = RLock()
        self.worker = None
        self.closed = False
        self.current = {"state": "idle"}
        try:
            self.directory = runner.runs / str(UUID(read(self.index)["run_id"]))
            self.current = read(self.directory / "teaching.json")
        except FileNotFoundError:
            pass  # Archived teaching recordings leave no active recording on startup.
        if self.current["state"] in {"recording", "saving"}:
            receipt = self.directory / "step-1" / "result.json"
            if receipt.exists():
                self.current.update(state="saved", **read(receipt))
            else:
                self.current.update(state="interrupted", message="録画中に Executor が再起動しました")
            self.save()

    def save(self):
        write(self.directory / "teaching.json", self.current)

    def status(self):
        with self.lock:
            result = dict(self.current)
            if self.current["state"] in {"recording", "saving"}:
                progress = self.directory / "teaching-progress.json"
                if progress.exists():
                    result.update(read(progress))
            return result

    def start(self, task, request_id):
        run_id = str(UUID(request_id))
        profile = self.runner.catalog.steps(task, "home")[0]["profile"]
        with self.lock:
            dest = self.runner.runs / run_id
            if (dest / "teaching.json").is_file():
                previous = read(dest / "teaching.json")
                if previous["task"] != task or previous["mode"] != self.runner.mode:
                    raise Conflict("この録画IDは別の操作で使用されています")
                return previous
            if self.worker or self.closed or dest.exists():
                raise Conflict("録画中、またはこのIDは使用済みです")
            try:
                dest.mkdir()
            except FileExistsError:
                raise Conflict("この録画IDは使用済みです") from None
            (dest / "profiles").mkdir()
            write(dest / "profiles" / (profile + ".json"), read(self.runner.catalog.profiles[profile]))
            owner = (dest / "owner.lock").open("a")
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.directory = dest
                self.current = dict(run_id=run_id, task=task, mode=self.runner.mode, state="recording",
                                    started_ns=time.time_ns(), counts={})
                self.save()
                write(self.index, {"run_id":run_id})
                job = dict(run_id=run_id, mode=self.runner.mode, step=1, profile=profile, args={}, inputs={})
                self.worker = Thread(target=self.capture, args=(job, owner), name="teaching-recording")
                self.worker.start()
            except Exception:
                owner.close()
                self.worker = None
                raise
            return dict(self.current)

    def capture(self, job, owner):
        try:
            result = self.runner.run_step.invoke("record-demonstration", job, root=True)
            terminal = dict(state="saved", **result)
        except Exception as exc:
            progress = self.directory / "teaching-progress.json"
            terminal = dict(read(progress) if progress.exists() else {}, state="error", message=str(exc))
        finally:
            owner.close()
        with self.lock:
            self.current.update(terminal, ended_ns=time.time_ns())
            self.save()
            self.worker = None

    def stop(self, run_id):
        with self.lock:
            if self.current.get("run_id") != run_id:
                raise Conflict("録画IDが更新されています")
            if self.worker:
                (self.directory / "teaching-stop").touch()
                self.current.update(state="saving")
                self.save()
            return self.status()

    def close(self):
        with self.lock:
            self.closed = True
            worker = self.worker
            if worker:
                self.stop(self.current["run_id"])
        if worker:
            worker.join()
