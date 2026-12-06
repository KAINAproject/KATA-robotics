import copy
import fcntl
import json
from pathlib import Path
from threading import RLock, Thread
import time
from uuid import UUID

from .detection import RunSignal, TargetNotDetected
from .modules import SKILL_SERVICES


class Conflict(Exception):
    pass


class TaskUnderstandingError(RuntimeError):
    code = "task_understanding_failed"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


class TaskCatalog:
    def __init__(self, library):
        self.skills = read(library / "skills.json")
        self.profiles = {p.stem: p for p in (library / "profiles").glob("*.json")}
        self.tasks = {}
        for path in sorted((library / "tasks").glob("*.json")):
            task = read(path)
            if task["id"] != path.stem or bool(task.get("steps")) == bool(task.get("teaching_events")):
                raise ValueError(f"Invalid task: {path.name}")
            self.tasks[task["id"]] = task
        for task in self.tasks.values():
            if "teaching_events" in task:
                if task.get("profile") not in self.profiles:
                    raise ValueError("Unknown teaching profile")
            else:
                self.expand(task["steps"], (task["id"],))

    def expand(self, steps, stack=()):
        result = []
        for step in steps:
            skill = self.skills[step["skill"]]
            if step["profile"] not in self.profiles:
                raise ValueError("Unknown skill profile")
            if "steps" in skill:
                group = step["skill"]
                if group in stack:
                    raise ValueError("Recursive skill group")
                nested = [dict(step, skill=name) for name in skill["steps"]]
                result.extend(self.expand(nested, (*stack, group)))
            elif "recipe" in skill:
                recipe = skill["recipe"]
                if recipe in stack:
                    raise ValueError("Recursive skill recipe")
                nested = [dict(item, profile=step["profile"]) for item in self.tasks[recipe]["steps"]]
                result.extend(self.expand(nested, (*stack, recipe)))
            else:
                if skill["service"] not in SKILL_SERVICES:
                    raise ValueError("Unknown skill service")
                result.append(step)
        return result

    def steps(self, task_id, action):
        if task_id not in self.tasks or action not in {"start", "home"}:
            raise ValueError("タスクまたは操作が見つかりません")
        task = self.tasks[task_id]
        if action == "home":
            profile = task["profile"] if "teaching_events" in task else task["steps"][0]["profile"]
            return [{"skill": "reference-home-v1", "profile": profile}]
        if "teaching_events" in task:
            raise ValueError("通し教示のスキル列はQwenのタスク計画から取得します")
        return self.expand(task["steps"])


class TaskRunner:
    def __init__(self, library, runs, mode, run_step, planner=None):
        if mode not in {"recorded", "live"}:
            raise ValueError("KATA_MODE must be recorded or live")
        self.catalog = TaskCatalog(library)
        self.runs, self.mode, self.run_step = runs, mode, run_step
        self.planner = planner
        runs.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.worker = None
        self.closed = False
        self.stop = RunSignal()
        self.current = {"state": "idle"}
        index = runs / "latest.json"
        if index.exists():
            self.current = read(runs / str(UUID(read(index)["run_id"])) / "state.json")
            if self.current["state"] in {"running", "stopping"}:
                (runs / self.current["run_id"] / "cancelled").touch()
                self.current.update(state="interrupted", message="実行器が再起動しました")
                if self.current.get("understanding", {}).get("state") == "planning":
                    self.current["understanding"]["state"] = "interrupted"
                self._save()

    def _save(self):
        write(self.runs / self.current["run_id"] / "state.json", self.current)

    def status(self):
        with self.lock:
            tasks = [{"id": t["id"], "name": t["name"]} for t in self.catalog.tasks.values()]
            return dict(mode=self.mode, tasks=tasks, run=copy.deepcopy(self.current))

    def start(self, task_id, action, request_id):
        if task_id not in self.catalog.tasks or action not in {"start","home"}:
            raise ValueError("タスクまたは操作が見つかりません")
        task = self.catalog.tasks[task_id]
        planned = action == "start" and self.planner is not None
        if planned and "teaching_events" in task:
            steps, profiles = [], {task["profile"]}
        else:
            steps = self.catalog.steps(task_id, action)
            profiles = {step["profile"] for step in steps}
        run_id = str(UUID(request_id))
        with self.lock:
            dest = self.runs / run_id
            if (dest / "state.json").is_file():
                previous = read(dest / "state.json")
                if (previous["task"], previous["action"], previous["mode"]) != (task_id, action, self.mode):
                    raise Conflict("同じ操作IDが別の実行に使用されています")
                return previous
            if (dest / "teaching.json").exists():
                raise Conflict("このIDは録画で使用されています")
            if self.worker is not None or self.closed:
                raise Conflict("実行中の操作があります")
            try:
                dest.mkdir()
            except FileExistsError:
                raise Conflict("この実行IDは使用済みです") from None
            snapshots = dest / "profiles"
            snapshots.mkdir(exist_ok=True)
            for name in profiles:
                write(snapshots / (name + ".json"), read(self.catalog.profiles[name]))
            self.stop = RunSignal()
            self.current = dict(run_id=run_id, task=task_id, action=action, mode=self.mode,
                                state="running", message="準備中", results=[], started_ns=time.time_ns())
            if planned:
                self.current.update(understanding={"state":"planning"}, message="実行計画を準備中")
            self._save()
            write(self.runs / "latest.json", {"run_id": run_id})
            self.worker = Thread(target=self._run, args=(task, steps, planned, dest), name="kata-task")
            self.worker.start()
            return copy.deepcopy(self.current)

    def _progress(self, message):
        with self.lock:
            if not self.stop.is_set():
                names = [a["name"] for a in self.current.get("current_actions", [])]
                self.current["message"] = " · ".join([*names, message])
                self._save()

    def _accept_plan(self, task, recipe, dest):
        try:
            plan = self.planner(task, recipe, dest, self.mode, self.stop)
            if self.stop.is_set():
                raise InterruptedError()
            if (plan["schema"] != "kata-task-plan-v1" or plan["task"] != task["id"] or not plan["steps"]
                    or any(not (dest/"profiles"/(s["profile"]+".json")).is_file() for s in plan["steps"])):
                raise ValueError("Task plan and run profiles differ")
            steps = self.catalog.expand(plan["steps"])
            actions = {a["id"]:a for a in plan["actions"]}
            if any(i not in actions for step in steps for i in step["action_ids"]):
                raise ValueError("Unknown action in task plan")
            write(dest/"task-plan.json",plan)
            with self.lock:
                self.current["understanding"] = dict(state="ready", model=plan["model"],
                    input_sha256=plan["input_sha256"], action_count=len(actions), steps=len(steps))
                if "plan_result" in plan:
                    self.current["understanding"]["plan_result"] = plan["plan_result"]
                self._save()
            return steps, actions
        except InterruptedError:
            raise
        except Exception as exc:
            raise TaskUnderstandingError(f"Qwenのタスク理解に失敗しました。{exc}") from exc

    def _run(self, task, steps, planned, dest):
        terminal = "complete"
        message = "初期姿勢の処理が完了しました" if self.current["action"] == "home" else "再生処理が完了しました"
        problem = None
        inputs = {}
        actions = {}
        dispatched = False
        owner = (dest / "owner.lock").open("a")
        fcntl.flock(owner, fcntl.LOCK_EX)
        try:
            if planned:
                steps, actions = self._accept_plan(task, steps, dest)
            for i, step in enumerate(steps):
                if self.stop.is_set():
                    raise InterruptedError()
                with self.lock:
                    self.current.update(step=i + 1, skill=step["skill"])
                    if planned:
                        ids = step["action_ids"]
                        following = next((s["action_ids"] for s in steps[i+1:]
                                          if s["action_ids"] and s["action_ids"] != ids), [])
                        self.current["current_actions"] = [actions[k] for k in ids]
                        self.current["next_actions"] = [actions[k] for k in following]
                    self._save()
                skill = dict(self.catalog.skills[step["skill"]], id=step["skill"], args=step.get("args", {}), inputs=inputs.copy())
                if planned:
                    skill["task_name"] = "・".join(actions[k]["name"] for k in step["action_ids"])
                dispatched = True
                result = self.run_step(skill,
                                       self.catalog.profiles[step["profile"]], self.mode,
                                       dest / f"step-{i + 1}", self.stop, self._progress)
                with self.lock:
                    self.current["results"].append(result)
                    inputs.update(result.get("outputs", {}))
                    self._save()
        except InterruptedError:
            terminal, message = "stopped", "停止しました"
        except Exception as exc:
            problem = exc
        finally:
            try:
                if dispatched and hasattr(self.run_step, "finish"):
                    summary = self.run_step.finish(dest, self.mode, problem is not None or self.stop.is_set())
                    if summary:
                        with self.lock:
                            self.current["io"] = summary
            except Exception as exc:
                problem = problem or exc
            finally:
                owner.close()
            with self.lock:
                error = None
                if self.stop.failure is not None:
                    problem = self.stop.failure
                elif self.stop.is_set():
                    terminal, message, problem = "stopped", "停止しました", None
                if problem is not None:
                    terminal, message = "error", str(problem)
                    error = {"code": getattr(problem, "code", "execution_error")}
                    if isinstance(problem, TargetNotDetected):
                        error.update(source=problem.source, attempts=problem.attempts)
                if self.current.get("understanding", {}).get("state") == "planning":
                    self.current["understanding"]["state"] = terminal
                if planned:
                    self.current["next_actions"] = []
                    if terminal == "complete":
                        self.current["current_actions"] = []
                self.current.update(state=terminal, message=message, error=error, ended_ns=time.time_ns())
                try:
                    self._save()
                finally:
                    self.worker = None

    def cancel(self, run_id):
        with self.lock:
            if self.current.get("run_id") != run_id:
                raise Conflict("実行IDが更新されています")
            if self.worker is not None:
                self.stop.set()
                (self.runs / run_id / "cancelled").touch()
                if self.current.get("step") and hasattr(self.run_step, "cancel"):
                    self.run_step.cancel(self.runs / run_id, self.mode)
                self.current.update(state="stopping", message="停止中")
                self._save()
            return copy.deepcopy(self.current)

    def close(self):
        with self.lock:
            self.closed = True
            worker = self.worker
            self.stop.set()
            if worker is not None:
                (self.runs / self.current["run_id"] / "cancelled").touch()
        if worker is not None:
            worker.join()
