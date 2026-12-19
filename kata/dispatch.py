"""Executor resolves skill names, owns motion sessions and passes results between services."""
import json
from math import degrees, dist, isfinite
from threading import Lock
from time import monotonic_ns
from uuid import uuid4

from .detection import MotionCheckFailed, ObservationUnavailable, TargetNotDetected
from .grasp_geometry import CUP_CLOSURE_ACTION
from .http_client import request_json
from .modules import ReviewStop, SKILL_SERVICES, alive, error_detail, read, run_dir, write
from .motion_report import report_for
from .skill_dialog import drive
from .skill_trace import record_call


class SkillDispatcher:
    def __init__(self, library):
        self.skills = read(library / "skills.json")
        self.sessions = {}
        self.lock = Lock()
        for name, skill in self.skills.items():
            for child in skill.get("uses", []):
                if self.skills[child].get("service") not in SKILL_SERVICES:
                    raise ValueError(f"Unknown dependency {child} in {name}")

    def __call__(self, skill, profile, mode, output, stop, progress):
        if stop.is_set():
            raise InterruptedError("停止しました")
        progress(skill.get("name", skill["id"]))
        job = dict(run_id=output.parent.name, step=int(output.name.split("-")[-1]),
                   profile=profile.stem, mode=mode, args=skill["args"], inputs=skill["inputs"])
        if skill.get("task_name"):
            job["task_name"] = skill["task_name"]
        return self.invoke(skill["id"], job, root=True)

    def preflight(self, directory, mode, step, steps, inputs):
        rows = []
        for profile in dict.fromkeys(s["profile"] for s in steps):
            selected = [s for s in steps if s["profile"] == profile]
            try:
                result = self.invoke("check-motion-plan", dict(run_id=directory.name, mode=mode, profile=profile,
                                     step=step, args=dict(steps=selected, observations=inputs)))
                rows.extend(result["rows"])
            except InterruptedError:
                raise
            except (OSError, RuntimeError, ValueError) as exc:
                for s in selected:
                    rows.append(dict(step=s["step"], label=s["label"], action_ids=s["action_ids"],
                                     issues=[dict(text=f"事前チェックを完了できませんでした。{exc}")], pending=[]))
        return report_for(sorted(rows, key=lambda row: row["step"]))

    def trace(self, job, name, parent, call_id, event, **fields):
        if "run_id" in job:
            record_call(run_dir(job) / "skill-calls.jsonl", job["step"], name, parent, call_id, event, **fields)

    def invoke(self, name, job, *, root=False, parent=None):
        spec = self.skills[name]
        service, operation = spec["service"], spec["operation"]
        url = SKILL_SERVICES[service]
        job = dict(job, operation=operation)
        call_id = str(uuid4())
        if "run_id" in job and service in {"perception", "task-understanding"}:
            job["skill_call_id"] = call_id
        self.trace(job, name, parent, call_id, "call", service=service, task_name=job.get("task_name"))
        try:
            review_stop = None
            if "run_id" in job:
                terminal_read = name in {"capture-failure-observations", "diagnose-robot-motion"}
                if terminal_read and read(run_dir(job)/"state.json")["state"] != "error":
                    raise ValueError("動作診断にはエラーで終了した試行が必要です")
                review_read = name in {"observe-current-d435", "assess-task-readiness"}
                if review_read:
                    review_stop = ReviewStop(run_dir(job))
                    state = read(run_dir(job)/"state.json")
                    active_review = job.get("resume_checkpoint") and state.get("state") == "running" and alive(run_dir(job))
                    if state.get("mode") != "live" or not (active_review or state.get("readiness", {}).get("state") == "checking"):
                        raise ValueError("実機の続行判断中ではありません")
                if not terminal_read and not review_read and name not in {"stop-motion", "finish-motion"} and not alive(run_dir(job)):
                    raise InterruptedError("実行が終了しました")
                if service == "robot-io" and operation in {"play", "segment", "state", "cut"}:
                    with self.lock:
                        job["token"] = self.sessions.get(job["run_id"])

            def dependency(child, args):
                if child not in spec["uses"] or not isinstance(args, dict):
                    raise ValueError(f"{name} cannot invoke {child}")
                # A delayed dialog request may already be obsolete before GPU dispatch.
                if child in {"predict-right-cup-dp3", "predict-left-cup-dp3"} and "deadline_ns" in args:
                    if monotonic_ns() > args["deadline_ns"]:
                        return {"expired": True}
                context = {k:job[k] for k in ("run_id", "mode", "profile", "step")}
                if child == "assess-task-readiness":
                    return self.review_checkpoint(job, args["failure"], args["checkpoint"], args.get("grasp_review"),
                                                  recheck_id=args.get("recheck_id"))
                try:
                    return self.invoke(child, dict(context, args=args), parent=call_id)
                except (ObservationUnavailable, TargetNotDetected) as exc:
                    # Retry only the read at the blocked call site. Do not replay the parent skill.
                    if (job["mode"] != "live" or child not in {"observe-grasp-caddy", "observe-grasp-kensui",
                            "observe-grasp-kettle", "observe-grasp-bowl", "observe-grasp-utensil"}):
                        raise
                    review = self.review_checkpoint(job, exc, f"{child}：現在位置で対象を再観測")
                    if review["decision"] != "can_continue":
                        raise
                    return self.invoke(child, dict(context, args=args), parent=call_id)

            route = "skill" if root else "action"
            if spec.get("uses"):
                result = drive(url, "/dialog/" + route, job, dependency, error_detail,
                               lambda: (run_dir(job) / "cancelled").touch())
            else:
                result = request_json("POST", url + "/" + route, job, **({"stop": review_stop} if review_stop else {}),
                                      timeout=5 if name in {"stop-motion", "finish-motion", "capture-failure-observations"} else None)
            if name == "open-motion":
                with self.lock:
                    self.sessions[job["run_id"]] = result["token"]
                result = {"ready": True}
            stamp = result.get("sent_ns", result.get("observed_ns"))
            if name == "check-motion-plan" and result.get("state") == "failed":
                self.trace(job, name, parent, call_id, "error", error=error_detail(MotionCheckFailed(result["message"])))
            else:
                detail = {}
                if name == "read-joints":
                    stamp = result.get("stamp")
                    detail["feedback_ns"] = {**result.pop("_client_ns", {}), **result.pop("_io_ns", {}),
                                             "before_trace": monotonic_ns()}
                if name == "assess-task-readiness":
                    detail = dict(checkpoint=job.get("resume_checkpoint"), decision=result["decision"], reason=result["reason"])
                self.trace(job, name, parent, call_id, "return", outputs=list(result.get("outputs", {})),
                           stamp_ns=stamp, **detail)
            return result
        except Exception as exc:
            self.trace(job, name, parent, call_id, "error", error=error_detail(exc))
            raise

    def review_checkpoint(self, job, problem, checkpoint, grasp_review=None, *, recheck_id=None):
        if recheck_id is not None and (grasp_review or recheck_id not in {
                "B02", "B04", "B05", "B06", "B09", "B10", "B11", "Y01", "Y02", "Y03", "K01", "K02", "F06"}):
            raise ValueError("未登録の再計測です")
        directory = run_dir(job)
        if not alive(directory):
            raise InterruptedError("実行が停止しました")
        state = read(directory / "state.json")
        if state.get("step") != job["step"]:
            raise InterruptedError("続行判断の対象ステップが変わりました")
        path = directory / f"step-{job['step']}" / "qwen-readiness.json"
        # Permit one read per distinct measurement gate. Never revisit a denial
        # or let an earlier approval authorize a different read.
        prior = None
        reviewed = []
        with self.lock:
            if path.exists():
                prior = read(path)
                old = prior.get("grasp_review") or {}
                reviewed = prior.get("reviewed_measurements", [])
                new_measurement = (recheck_id and reviewed and recheck_id not in reviewed
                                   and prior.get("decision") == "can_continue" and not old)
                # The final cloud can disagree after an approved approach.
                # This is a distinct finger-only check, never a retry of a denial.
                closure = (grasp_review and old and prior.get("decision") == "can_continue"
                           and old.get("target") == grasp_review.get("target") == "茶碗"
                           and old.get("side") == grasp_review.get("side") in ("left", "right")
                           and old.get("next_action") == "指を閉じて把持"
                           and grasp_review.get("next_action") == CUP_CLOSURE_ACTION
                           and "previous_ns" not in grasp_review
                           and old["observed_ns"] < min(prior["camera_stamp_ns"], prior["wrist_ns"])
                           and grasp_review["observed_ns"] > max(prior["camera_stamp_ns"], prior["wrist_ns"]))
                if not new_measurement and not closure and not (grasp_review and old and "previous_ns" not in old
                        and prior.get("decision") == "can_continue" and prior.get("checkpoint") == checkpoint
                        and grasp_review.get("previous_ns") == old["observed_ns"]
                        and all(grasp_review.get(k) == old[k] for k in ("side", "target", "next_action"))
                        and old["observed_ns"] < min(prior["camera_stamp_ns"], prior["wrist_ns"])
                        and grasp_review["observed_ns"] > max(prior["camera_stamp_ns"], prior["wrist_ns"])):
                    return dict(decision="human_check", reason="このステップの続行判断は実施済みです")
            elif grasp_review and "previous_ns" in grasp_review:
                return dict(decision="human_check", reason="再判定元がありません")
            write(path, dict(state="checking", checkpoint=checkpoint))
        try:
            result = self.assess_failure(directory, state, job["profile"], problem, checkpoint=checkpoint, grasp_review=grasp_review)
        except Exception as exc:
            write(path, dict(state="failed", decision="human_check", reason=str(exc), checkpoint=checkpoint))
            raise
        if prior is not None:
            result = dict(result, previous_review=prior)
        if recheck_id:
            result = dict(result, reviewed_measurements=[*reviewed, recheck_id])
        write(path, dict(result, checkpoint=checkpoint))
        if not alive(directory):
            raise InterruptedError("判断中に実行が停止しました")
        return result

    def assess_failure(self, directory, state, profile, problem, *, checkpoint=None, grasp_review=None):
        job = dict(run_id=directory.name, mode="live", step=state.get("step", 0), profile=profile, resume_checkpoint=checkpoint)
        evidence = dict(task=state["task"], requested_operation=state["action"],
                        current_actions=state.get("current_actions", []), next_actions=state.get("next_actions", []),
                        skill=state.get("skill"), failure=str(problem), io=state.get("io", {}), resume_checkpoint=checkpoint)
        if grasp_review is not None:
            views = self.invoke("observe-recovery-views", dict(job, args=dict(
                side=grasp_review["side"], after_ns=grasp_review["observed_ns"])))
            evidence["grasp_review"] = grasp_review
            evidence["camera_stamp_ns"] = views["front_ns"]
            evidence["wrist_ns"] = views["wrist_ns"]
            result = self.invoke("assess-task-readiness", dict(job, args=dict(evidence=evidence, images=views["images"])))
            return dict(result, grasp_review=grasp_review, camera_stamp_ns=views["front_ns"], wrist_ns=views["wrist_ns"])
        try:
            frame = self.invoke("observe-current-d435", dict(job, args={}))
        except InterruptedError:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            frame = {}
            evidence["camera_error"] = str(exc)
        evidence["camera_stamp_ns"] = frame.get("stamp_ns")
        step = directory / f"step-{job['step']}"
        for path in [step/"convergence.json", *sorted(step.glob("caddy-check-*.json"))[-1:]]:
            if path.is_file():
                evidence[path.stem] = read(path)
        journal = directory / "robot-io.jsonl"
        if journal.exists():
            with journal.open("rb") as stream:
                stream.seek(max(0, journal.stat().st_size - 32768))
                for line in reversed(stream.readlines()):
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("measured") is not None and row.get("command") is not None:
                        evidence["last_feedback"] = {k: row.get(k) for k in
                            ("phase", "command", "measured", "monotonic_ns", "measured_ns")}
                        break
        result = self.invoke("assess-task-readiness", dict(job, args=dict(evidence=evidence, jpeg=frame.get("jpeg"))))
        return dict(result, camera_stamp_ns=evidence["camera_stamp_ns"])

    def cancel(self, directory, mode):
        try:
            return self.finish(directory, mode, True)
        except RuntimeError:
            # The persistent cancellation marker also reaches the I/O worker.
            pass

    def finish(self, directory, mode, failed):
        if failed:
            (directory / "cancelled").touch()
        job = dict(run_id=directory.name, mode=mode, step=0, args={})
        try:
            return self.invoke("stop-motion" if failed else "finish-motion", job)
        finally:
            with self.lock:
                self.sessions.pop(directory.name, None)

    def wrist_infer(self, observation, context):
        if "detector_sha256" not in observation:
            observation = self.invoke("mask-wrist-images", {"args":{"observation": observation}})
        return self.invoke("predict-wrist", {"args":{"observation": observation, "context": context}})

    def check_wrist(self, bundle):
        checks = []
        for side in ("right", "left"):
            example = self.invoke("observe-recorded-wrist", {"args":{"side": side, "bundle": bundle}})
            result = self.wrist_infer(example["observation"], {"side": side})
            action, expected = result["action"], example["expected"]
            if action is None or len(action) != 6:
                raise ValueError(f"{side} UMI returned no target for the recorded cup")
            mm, deg = 1000 * dist(action[:3], expected[:3]), degrees(dist(action[3:], expected[3:]))
            if not all(isfinite(n) and n <= .01 for n in (mm, deg)):
                raise ValueError(f"{side} UMI differs from the recorded target")
            checks.append(dict(side=side, position_difference_mm=mm, rotation_vector_difference_deg=deg))
        self.invoke("reset-wrist", {"args": {}})
        return checks
