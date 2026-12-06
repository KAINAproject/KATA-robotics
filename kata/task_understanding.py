"""Qwen's upper-level planner. Its output is a task plan for Executor."""
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic_ns

from .http_client import module_connection, request_json
from .modules import read, run_dir, serve, watching, write
from .qwen_teaching import evidence_key, resolve_teaching, teaching_evidence
from .saved_plans import fingerprint, legacy_results, plan_lock, read_saved, save_result
from .task_plan import recipe_plan, teaching_choices, teaching_plan
from .teaching_events import digest

MODEL = os.environ.get("KATA_QWEN_MODEL", "qwen4:35b-a3b-q4_K_M")
ENGINE = "qwen-model"
LIBRARY = Path("/kata/library")
BUNDLE = Path("/sadocomplete")
MANIFESTS = Path("/ollama-manifests")
SYSTEM = """You are the upper-level task interpreter for the KATA tea robot. Plan the operator's selected
task from the supplied evidence. Give each manipulation a short, specific Japanese name, including the hand,
object, and destination when known. Use the apparatus names 茶碗, やかん, 茶巾, 茶筅, 棗 and 建水. Preserve uncertainty and observed order. Return only the requested JSON."""
TEACHING = """These are the time-grounded observations of your previous visual pass over one demonstration.
Return exactly one action for each event ID in the supplied order. Keep grasp, pour, discard and place separate.
Select the listed compatible pre-grasp refinement for a supported grasp. Use null when there is no suitable
skill. The executor follows the recorded trajectory for the rest. Do not invent liquid transfer or an action
that was not observed. Do not emit joint commands or choose new timing."""
RECIPE = """Interpret the registered anchor-replay procedure. Group consecutive skill steps into
meaningful tasks (observation and preparation, reaching/grasping, carrying/placing, etc.) and name each in
Japanese according to the steps it contains. Each through_step is the inclusive last step of its group.
Cover every step exactly once, in order, through the final step."""


def response_schema(fields, minimum, maximum):
    item = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    return dict(type="object", properties={"actions":dict(type="array",items=item,minItems=minimum,maxItems=maximum)},
                required=["actions"], additionalProperties=False)


def ask_qwen(messages, schema, stop):
    """Disconnect the in-flight inference when the owning run is cancelled, including during model load."""
    if stop.is_set():
        raise InterruptedError("タスク理解を停止しました")
    body = dict(model=MODEL, messages=messages, format=schema, think=True, stream=True, keep_alive="10m",
                options=dict(temperature=0, seed=42, num_ctx=16384, num_predict=8192))
    with module_connection(ENGINE, 11434, 600, stop) as conn:
        conn.request("POST", "/api/chat", json.dumps(body).encode(), {"Content-Type":"application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Ollama returned HTTP {response.status}: {response.read(1024).decode()}")
            parts = []
            thinking = False
            final = {}
            for line in response:
                event = json.loads(line)
                if "error" in event:
                    raise RuntimeError(event["error"])
                message = event.get("message", {})
                parts.append(message.get("content", ""))
                thinking |= bool(message.get("thinking"))
                if event.get("done"):
                    final = event
            if final.get("done_reason") != "stop" or final.get("model") != MODEL:
                raise ValueError("Qwen did not complete the task plan")
            return json.loads("".join(parts)), dict(thinking_used=thinking, eval_count=final.get("eval_count"),
                prompt_eval_count=final.get("prompt_eval_count"), duration_ns=final.get("total_duration"))


def installed_model():
    tags = request_json("GET", f"http://{ENGINE}:11434/api/tags", timeout=5)["models"]
    tag = next((t for t in tags if t["name"] == MODEL), None)
    if tag is None:
        raise ValueError(f"Qwen model is unavailable: {MODEL}")
    return tag


def model_manifest():
    # Ollama stores local names as registry.ollama.ai/library/name/tag.
    name, tag = MODEL.rsplit(":", 1) if ":" in MODEL.rsplit("/", 1)[-1] else (MODEL, "latest")
    parts = name.split("/")
    if len(parts) == 1:
        parts.insert(0, "library")
    if len(parts) == 2:
        parts.insert(0, "registry.ollama.ai")
    return MANIFESTS.joinpath(*parts, tag)


class TaskUnderstanding:
    name = "task-understanding"

    def handle(self, operation, job):
        if operation != "plan":
            raise ValueError("Unknown task-understanding operation")
        directory = run_dir(job)
        with watching(job) as stop, plan_lock(directory/"qwen.lock", stop):
            return self.plan(job, directory, stop)

    def plan(self, job, directory, stop):
        start_ns = monotonic_ns()
        task = job["task"]
        skills = read(LIBRARY / "skills.json")
        profiles = {p.stem:read(p) for p in (directory/"profiles").glob("*.json")}
        manifest = model_manifest()
        tag = None if manifest.is_file() else installed_model()
        revision = digest(manifest) if tag is None else tag["digest"]
        inputs = dict(task=task, recipe=job["recipe"], profiles=profiles, skills=skills, model=MODEL,
                      model_revision=revision, planner=digest(Path(__file__)),
                      compiler=digest(Path(__file__).with_name("task_plan.py")))
        evidence = None
        if "teaching_events" in task:
            evidence = teaching_evidence(task, profiles[task["profile"]], BUNDLE, stop)
            inputs.update(evidence=evidence_key(evidence, revision), bundle=digest(BUNDLE/"manifest.json"))
            verified = task["teaching_events"].get("verified")
            if verified:
                name = verified["file"]
                if Path(name).name != name:
                    raise ValueError("Invalid verified annotation filename")
                annotation = LIBRARY/"annotations"/name
                inputs["annotation"] = digest(annotation) if annotation.is_file() else None
        key = fingerprint(inputs)
        receipt = directory/"qwen-decision.json"
        prior = read(receipt) if receipt.is_file() else None
        previous_use = prior.get("plan_result") if prior else None
        if previous_use and previous_use["key"] != key:
            raise ValueError("Task-understanding request changed for this run")
        store = directory.parent/"plans"/task["id"]
        store.mkdir(exist_ok=True, parents=True)
        path = store/(key+".json")
        with plan_lock(path.with_suffix(".lock"), stop):
            result = read_saved(path)
            if result is None:
                result = self.build(job, directory, tag or installed_model(), stop, skills, profiles, evidence, prior)
                if stop.is_set():
                    raise InterruptedError("タスク計画の準備を停止しました")
                if tag is None and digest(manifest) != revision:
                    raise ValueError("The installed model changed during planning")
                save_result(path, result)
        if stop.is_set():
            raise InterruptedError("タスク計画の準備を停止しました")
        plan = result["plan"]
        if prior and prior["input_sha256"] != plan["input_sha256"]:
            raise ValueError("Task-understanding request changed for this run")
        origin = result["source_run_id"]
        usage = previous_use or dict(source="generated" if origin == directory.name else "reused",
                                     source_run_id=origin, key=key, elapsed_ms=round((monotonic_ns()-start_ns)/1e6, 2))
        metadata = {k:v for k,v in plan.items() if k not in {"schema","task","actions","steps"}}
        write(receipt, dict(**metadata, decision=result["decision"], plan_result=usage))
        return dict(plan, plan_result=usage)

    def build(self, job, directory, tag, stop, skills, profiles, evidence, prior):
        task = job["task"]
        if evidence is not None:
            profile = profiles[task["profile"]]
            source, visual = resolve_teaching(task, profile, LIBRARY, BUNDLE,
                                              directory.parent/".qwen-teachings", tag, stop, evidence=evidence)
            choices = teaching_choices(source, profile, skills, BUNDLE)
            observations = []
            for a in source["actions"]:
                option = choices[a["id"]]
                observations.append(dict(id=a["id"], hand=a["hand"], observed=a["action"], object=a["object"],
                    destination=a["destination"], confidence=a["confidence"], evidence=a["evidence"],
                    event_s=a["event_s"], compatible_refinement=option["skill"] if option else None))
            available = sorted({x["skill"] for x in choices.values() if x is not None})
            schema = response_schema(dict(id={"type":"integer"}, name={"type":"string"},
                refinement_skill={"enum":[None,*available]}), len(observations), len(observations))
            reference = source["reference"]
            provenance = dict(teaching=reference, **visual,
                              recording_manifest_sha256=source["recording_manifest_sha256"],
                              event_annotator=source["annotator"])
            material = dict(goal=task["name"], events=observations)
            instructions = TEACHING
        else:
            steps = job["recipe"]
            material = dict(goal=task["name"], procedure=[dict(step=i, skill=s["skill"],
                description=skills[s["skill"]]["name"], arguments=s.get("args",{})) for i,s in enumerate(steps,1)])
            schema = response_schema(dict(through_step={"type":"integer"}, name={"type":"string"}),1,len(steps))
            provenance = dict(recipe=task["id"])
            instructions = RECIPE
        messages = [dict(role="system",content=SYSTEM),
                    dict(role="user",content=instructions+"\n"+json.dumps(material,ensure_ascii=False))]
        identity = sha256(json.dumps([task,material,messages,schema,tag["digest"]],
                          ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        def compile_decision(decision):
            if evidence is not None:
                return teaching_plan(task, source, choices, decision)
            return recipe_plan(job["recipe"], decision)

        origin = directory.name
        if prior:
            if prior["input_sha256"] != identity:
                raise ValueError("Task-understanding request changed for this run")
            origin = prior.get("plan_result", {}).get("source_run_id", origin)
            decision, stats = prior["decision"], prior["inference"]
        else:
            for rid, old, plan in legacy_results(directory, task["id"], identity, profiles, provenance):
                try:
                    if (old["model"], old["model_digest"]) != (MODEL, tag["digest"]):
                        continue
                    compiled = compile_decision(old["decision"])
                    if compiled == (plan["actions"], plan["steps"]) and plan["inference"] == old["inference"]:
                        return dict(plan=plan, decision=old["decision"], source_run_id=rid)
                except (KeyError, TypeError, ValueError):
                    continue
            decision, stats = ask_qwen(messages, schema, stop)
        actions, steps = compile_decision(decision)
        plan = dict(schema="kata-task-plan-v1", task=task["id"], model=MODEL, model_digest=tag["digest"],
                    input_sha256=identity, inference=stats, actions=actions, steps=steps, **provenance)
        return dict(plan=plan, decision=decision, source_run_id=origin)


if __name__ == "__main__":
    serve(TaskUnderstanding())
