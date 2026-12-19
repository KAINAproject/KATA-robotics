"""Qwen's upper-level planner. Its output is a task plan for Executor."""
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
from threading import Event
from time import monotonic_ns

from .http_client import module_connection, request_json
from .modules import MODE, RUNS, ReviewStop, read, run_dir, serve, watching, write
from .qwen_teaching import evidence_key, resolve_teaching, teaching_evidence
from .saved_plans import fingerprint, legacy_results, matching_results, plan_lock, read_saved, save_result
from .skill_trace import QwenTrace
from .task_plan import configured_teaching, recipe_plan, teaching_choices, teaching_plan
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
    body = dict(model=MODEL, messages=messages, format=schema, think=True, stream=True, keep_alive=-1,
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


GRASP_STATES = {
    "already_held": ("can_continue", "指定した手が対象をすでに保持しています"),
    "ready_to_close": ("can_continue", "今の位置で指を閉じて把持できます"),
    "misaligned": ("needs_adjustment", "握る前に手と把持部の位置合わせが必要です"),
    "unsafe_or_unclear": ("human_check", "安全に把持できることを確認できません"),
}


def review_grasp(job, review, images):
    """Classify the current finger/object relationship, not the subsequent transport."""
    context = {key: review[key] for key in ("side", "target", "next_action")}
    prompt = ("画像1はD435全景、画像2は指定した手の手首。現在の手と対象の把持部の関係だけを判定。"
              "取り違え、干渉、落下、人の介入、遮蔽、画像の矛盾、判断不能はunsafe_or_unclearを優先。"
              "安全に保持中ならalready_held。把持部が指の間にあり、このまま安全に握れるならready_to_close。"
              "把持部が指から外れていて握る前に位置合わせが必要な場合だけmisaligned。"
              "腕を動かさないのは握る間だけ。把持後の持ち上げ、移動、配置は判定対象外。"
              "observationには両画像で確認した現在の指と対象の位置だけを日本語で30字以内で記す。")
    fields = dict(grasp_state=dict(type="string", enum=list(GRASP_STATES)), observation=dict(type="string"))
    response = request_json("POST", f"http://{ENGINE}:11434/api/chat", dict(
        model=MODEL, messages=[dict(role="system", content=prompt),
            dict(role="user", content=json.dumps(context, ensure_ascii=False), images=images[::-1])],
        format=dict(type="object", properties=fields, required=list(fields), additionalProperties=False),
        think=False, stream=False, keep_alive=-1, options=dict(temperature=0, num_ctx=16384, num_predict=128)),
        timeout=90, stop=ReviewStop(run_dir(job)))
    if response.get("model") != MODEL or response.get("done_reason") != "stop":
        raise ValueError("Qwenの把持判定が完了しませんでした")
    answer = json.loads(response["message"]["content"])
    state = answer.get("grasp_state")
    observation = answer.get("observation")
    if (set(answer) != set(fields) or state not in GRASP_STATES
            or not isinstance(observation, str) or not observation.strip()):
        raise ValueError("Qwenの把持判定の形式が不正です")
    decision, reason = GRASP_STATES[state]
    return dict(state="ready", model=MODEL, grasp_state=state, decision=decision, observation=observation.strip(),
                reason=reason, next_check="把持状態を確認" if decision == "can_continue" else "指と把持部の位置を確認")


def select_right_cup_grasp(job):
    args = job["args"]
    views = args["views"]
    images = views.get("images", [])
    if (job.get("mode") != "live" or len(images) != 2 or not all(images)
            or min(views.get("front_ns", 0), views.get("wrist_ns", 0)) <= args["observed_ns"]):
        raise ValueError("茶碗把持の新しい全景・手首画像がありません")
    choices = ["grasp", "stop"]
    if args.get("direction"):
        choices.append("correct_p")
    fields = dict(action=dict(type="string", enum=choices), reason=dict(type="string", minLength=1))
    prompt = ("右手で茶碗を掴む。画像1のD435全景で対象と進路、画像2の右手首で指と茶碗の位置を確認。"
              "茶碗を安全に保持中、または把持部が指の間にありそのまま握れるならgraspを優先。把持後の移動は判定対象外。"
              "まだ握れず、提示したロボット基準の方向への微小移動で把持しやすくなり、指を開いたまま干渉なく動けると"
              "両画像から判断できる場合に限りcorrect_pを選ぶ。補正方向の提示がなければ補正不可。"
              "取り違え、人の介入、衝突のおそれ、遮蔽、判断不能ならstop。前の判断は引き継がない。"
              "画像で確認できた理由を日本語で一文。")
    context = dict(補正方向=args.get("direction"), 補正済み回数=args["corrections"])
    with QwenTrace.for_job(job).call("右手で茶碗を握るか、P制御で寄せるか、停止するか判断"):
        response = request_json("POST", f"http://{ENGINE}:11434/api/chat", dict(
            model=MODEL, messages=[dict(role="system", content=prompt),
            dict(role="user", content=json.dumps(context, ensure_ascii=False), images=[images[1], images[0]])],
            format=dict(type="object", properties=fields, required=list(fields), additionalProperties=False),
            think=False, stream=False, keep_alive=-1, options=dict(temperature=0, num_ctx=16384, num_predict=128)),
            timeout=90, stop=ReviewStop(run_dir(job)))
        if response.get("model") != MODEL or response.get("done_reason") != "stop":
            raise ValueError("茶碗把持の判断が完了しませんでした")
        answer = json.loads(response["message"]["content"])
        if (answer.get("action") not in choices or not isinstance(answer.get("reason"), str)
                or not answer["reason"].strip()):
            raise ValueError("茶碗把持の判断が不正です")
        return dict(action=answer["action"], reason=answer["reason"].strip())


class TaskUnderstanding:
    name = "task-understanding"

    def handle(self, operation, job):
        if operation == "select-right-cup-grasp":
            return select_right_cup_grasp(job)
        if operation == "assess-task-readiness":
            args = job["args"]
            message = dict(role="user", content=json.dumps(args["evidence"], ensure_ascii=False))
            decisions = ["can_continue", "needs_adjustment", "human_check"]
            options = dict(temperature=0, num_ctx=16384)
            if args["evidence"].get("grasp_review"):
                images = args.get("images", [])
                if not args["evidence"].get("resume_checkpoint") or len(images) != 2 or not all(images):
                    return dict(decision="human_check", reason="所作判定の画像または再開点がありません")
                # Perception returns wrist first. Present the whole task scene first.
                message["images"] = [images[1], images[0]]
                evidence = args["evidence"]
                review = evidence["grasp_review"]
                if "指を閉じ" in review.get("next_action", ""):
                    return review_grasp(job, review, images)
                context = {key:evidence.get(key) for key in ("task", "current_actions", "next_actions")}
                context.update({key:review.get(key) for key in ("side", "target", "next_action")})
                message["content"] = json.dumps(context, ensure_ascii=False)
                options["num_predict"] = 224
                prompt = ("画像1はD435全景、画像2は同時刻の手首。全景を基準に指定の手と道具、周囲、行き先を特定し、"
                          "今の状態から補正せずnext_actionを実行できるか判断する。手首は指先と死角の確認に使う。"
                          "把持は把持部が指の間に入っているか、接近は進路が空いているか、置く時は支えがあるか、"
                          "茶碗へ放す時は対象が縁に当たらず開口に入るか、湯捨ては茶碗の保持と建水への流れを確認する。"
                          "目的を達成できる具体的根拠があればcan_continue。空振りや置き先のずれはneeds_adjustment。"
                          "取り違え、落下、人の介入、干渉、画像の矛盾や判断不能ならhuman_check。"
                          "見えない接触や補正の成功を推測しない。観察、理由、次の確認を日本語で各30字以内。")
            else:
                if args.get("jpeg"):
                    message["images"] = [args["jpeg"]]
                evidence = args["evidence"]
                context = {key:evidence.get(key) for key in ("task", "current_actions", "next_actions", "failure")}
                if not evidence.get("resume_checkpoint") or not args.get("jpeg"):
                    decisions = ["needs_adjustment", "human_check"] if args.get("jpeg") else ["human_check"]
                    prompt = ("停止時の所作とD435全景から、対象と手の位置関係や進路を説明する。"
                              "具体的な配置の問題が見える場合だけneeds_adjustment。それ以外はhuman_check。"
                              "制御上の事情を物理的な異常と解釈しない。画像がなければ確認不能と書く。"
                              "初期化、再実行、移動を指示せず、現場で目視確認する点だけを示す。日本語で各30字以内。")
                else:
                    context["再計測の内容"] = evidence["resume_checkpoint"]
                    prompt = ("茶道ロボットの再計測可否を日本語で判定する。"
                              "current_actions の目的・手・対象・置き先と、今撮影した正面D435のRGB画像を照合する。"
                              "指定された再計測を一度試す判断に限る。"
                              "再計測後の動作条件は制御側が照合する。続けられそうならcan_continueを優先する。"
                              "一時的な検出失敗、実測の欠落、小さなずれ、手による部分遮蔽、接触の確証がないことだけならcan_continue。"
                              "例えば茶筅の深度が一度取れなくても、手元に茶筅が見え再観測できそうならcan_continue。"
                              "再計測だけでは解消しない具体的な配置修正が必要ならneeds_adjustment。"
                              "画像欠落、明らかな干渉・落下、対象の取り違え、人の介入、状況を判別できない場合はhuman_check。"
                              "観察と推測を区別し、必要な次の確認を具体的に示す。各欄は重複を避け、30字以内の1文にする。")
                message["content"] = json.dumps(context, ensure_ascii=False)
            fields = dict(decision=dict(type="string", enum=decisions), observation=dict(type="string"),
                          reason=dict(type="string"), next_check=dict(type="string"))
            response = request_json("POST", f"http://{ENGINE}:11434/api/chat", dict(model=MODEL,
                messages=[dict(role="system", content=prompt), message],
                format=dict(type="object", properties=fields, required=list(fields), additionalProperties=False),
                think=False, stream=False, keep_alive=-1, options=options), timeout=90, stop=ReviewStop(run_dir(job)))
            if response.get("model") != MODEL or response.get("done_reason") != "stop":
                raise ValueError("Qwenの続行判断が完了しませんでした")
            answer = json.loads(response["message"]["content"])
            if answer.get("decision") not in decisions or not all(isinstance(answer.get(k), str) and answer[k].strip() for k in fields):
                raise ValueError("Qwenの続行判断の形式が不正です")
            if not message.get("images"):
                answer["decision"] = "human_check"
            return dict(state="ready", model=MODEL, **answer)
        if operation == "classify-grasp-offset":
            args = dict(job["args"])
            views = args.pop("views", {})
            images = views.get("images", [])
            if len(images) != 2 or not all(images):
                return dict(approved=False)
            if "directions" not in args and "指を閉じ" in args.get("next_action", ""):
                review = review_grasp(job, args, images)
                return dict(approved=review["decision"] == "can_continue", grasp_state=review["grasp_state"])
            if "directions" in args:
                choices = args["directions"]
                if (job.get("mode") != "live" or not choices
                        or any(d not in ("前", "後ろ", "左", "右") for d in choices)):
                    return dict(direction="stop")
                response = request_json("POST", f"http://{ENGINE}:11434/api/chat", dict(
                    model=MODEL, messages=[dict(role="system", content=(
                        "画像1はD435全景、画像2は指定側の手首。指定の手を開いたまま水平に最大3mm動かす。"
                        "ロボット基準の候補方向から、把持部が指の間に近づき、経路に干渉がないと両画像で確認できる方向を一つ選ぶ。"
                        "対象の取り違え、人、接触、遮蔽、方向不明、改善が不確かならstop。理由は日本語で一文。")),
                        dict(role="user", content=json.dumps(args, ensure_ascii=False), images=images[::-1])],
                    format=dict(type="object", properties=dict(direction=dict(type="string", enum=["stop", *choices]),
                                reason=dict(type="string")), required=["direction","reason"], additionalProperties=False),
                    think=False, stream=False, keep_alive=-1, options=dict(temperature=0, num_ctx=16384, num_predict=128)),
                    timeout=60, stop=ReviewStop(run_dir(job)))
                if response.get("model") != MODEL or response.get("done_reason") != "stop":
                    return dict(direction="stop")
                answer = json.loads(response["message"]["content"])
                if (answer.get("direction") not in choices or not isinstance(answer.get("reason"), str)
                        or not answer["reason"].strip()):
                    return dict(direction="stop")
                return dict(direction=answer["direction"], reason=answer["reason"])
            response = request_json("POST", f"http://{ENGINE}:11434/api/chat", dict(
                model=MODEL, messages=[dict(role="system", content="画像1は把持側の手首、画像2はD435の全景。両方の対象・指・周囲を比較する。"
                    "指定の次動作が可能か判断する。指を閉じる場合は対象の把持部が指の間にあり、干渉がないことを確認する。"
                    "片方でも見えない、食い違う、危険ならhuman。実測と画像の双方から動作可能ならrobot。"
                    "位置履歴の単位はm。"
                    "危険、異常、判断不能なら human。"), dict(role="user", content=json.dumps(args, ensure_ascii=False), images=images)],
                format=dict(type="object", properties=dict(decision=dict(type="string", enum=["human","robot"])),
                            required=["decision"]), think=False, stream=False, keep_alive=-1,
                options=dict(temperature=0, num_ctx=16384)), timeout=60)
            approved = (response.get("model") == MODEL and response.get("done_reason") == "stop"
                        and json.loads(response["message"]["content"]).get("decision") == "robot")
            return dict(approved=approved)
        if operation == "diagnose-motion":
            from .recovery_evidence import diagnose
            import fcntl
            directory = run_dir(job)
            slot = directory.parent/"mujoco"/".gpu-slot"
            slot.mkdir(parents=True, exist_ok=True)
            fd = os.open(slot, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                return diagnose(directory, parent=job.get("skill_call_id"))
            finally:
                os.close(fd)
        if operation != "plan":
            raise ValueError("Unknown task-understanding operation")
        directory = run_dir(job)
        with watching(job) as stop, plan_lock(directory/"qwen.lock", stop):
            return self.plan(job, directory, stop)

    def plan(self, job, directory, stop, *, prepared_profiles=None):
        start_ns = monotonic_ns()
        task = job["task"]
        skills = read(LIBRARY / "skills.json")
        planning_only = prepared_profiles is not None
        profiles = (prepared_profiles if planning_only else
                    {p.stem:read(p) for p in (directory/"profiles").glob("*.json")})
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
        receipt = None if planning_only else directory/"qwen-decision.json"
        prior = read(receipt) if receipt is not None and receipt.is_file() else None
        previous_use = prior.get("plan_result") if prior else None
        if previous_use and previous_use["key"] != key:
            raise ValueError("Task-understanding request changed for this run")
        store = directory.parent/"plans"/task["id"]
        store.mkdir(exist_ok=True, parents=True)
        path = store/(key+".json")
        with plan_lock(path.with_suffix(".lock"), stop):
            result = read_saved(path)
            if result is None:
                result = self.build(job, directory, tag or installed_model(), stop, skills, profiles, evidence, prior,
                                    store=store, revision=revision, source_run_id=None if planning_only else directory.name)
                if stop.is_set():
                    raise InterruptedError("タスク計画の準備を停止しました")
                if tag is None and digest(manifest) != revision:
                    raise ValueError("The installed model changed during planning")
                save_result(path, dict(result, model_revision=revision))
        if stop.is_set():
            raise InterruptedError("タスク計画の準備を停止しました")
        plan = result["plan"]
        if prior and prior["input_sha256"] != plan["input_sha256"]:
            raise ValueError("Task-understanding request changed for this run")
        origin = result["source_run_id"]
        source = "prepared" if origin is None else "generated" if origin == directory.name else "reused"
        usage = previous_use or dict(source=source,
                                     source_run_id=origin, key=key, elapsed_ms=round((monotonic_ns()-start_ns)/1e6, 2))
        if receipt is not None:
            metadata = {k:v for k,v in plan.items() if k not in {"schema","task","actions","steps"}}
            write(receipt, dict(**metadata, decision=result["decision"], plan_result=usage))
        return dict(plan, plan_result=usage)

    def build(self, job, directory, tag, stop, skills, profiles, evidence, prior, *, store, revision, source_run_id):
        task = job["task"]
        trace = (QwenTrace(directory / "skill-calls.jsonl") if source_run_id is not None
                 else QwenTrace.background(directory.parent))
        subject = ("事前準備 " if source_run_id is None else "") + f"「{task['name']}」"
        configured = None
        ik_grasps = None
        if evidence is not None:
            profile = profiles[task["profile"]]
            source, visual = resolve_teaching(task, profile, LIBRARY, BUNDLE,
                                              directory.parent/".qwen-teachings", tag, stop, evidence=evidence,
                                              trace=trace, subject=subject, allow_inference=source_run_id is None or MODE != "live")
            choices = teaching_choices(source, profile, skills, BUNDLE)
            if "refinement_mode" in task:
                configured, ik_grasps = configured_teaching(task, source, choices, skills)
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
                return teaching_plan(task, source, choices, decision, ik_grasps)
            return recipe_plan(job["recipe"], decision)

        origin = source_run_id
        if prior:
            if prior["input_sha256"] != identity:
                raise ValueError("Task-understanding request changed for this run")
            origin = prior.get("plan_result", {}).get("source_run_id", origin)
            decision, stats = prior["decision"], prior["inference"]
        elif configured is not None:
            decision, stats = configured, dict(source="operator", thinking_used=False)
        else:
            if evidence is None or provenance.get("evidence_key"):
                for result in matching_results(store, identity, revision, provenance):
                    plan = result["plan"]
                    try:
                        if ((plan["model"], plan["model_digest"]) == (MODEL, tag["digest"])
                                and compile_decision(result["decision"]) == (plan["actions"], plan["steps"])):
                            return result
                    except (KeyError, TypeError, ValueError):
                        continue
            for rid, old, plan in legacy_results(directory, task["id"], identity, profiles, provenance):
                try:
                    if (old["model"], old["model_digest"]) != (MODEL, tag["digest"]):
                        continue
                    compiled = compile_decision(old["decision"])
                    if compiled == (plan["actions"], plan["steps"]) and plan["inference"] == old["inference"]:
                        return dict(plan=plan, decision=old["decision"], source_run_id=rid)
                except (KeyError, TypeError, ValueError):
                    continue
            if evidence is not None and source_run_id is not None and MODE == "live":
                raise RuntimeError("一致する所作計画がありません。make live で事前準備してください")
            purpose = "の教示所作に把持補正スキルを割り当てる" if evidence is not None else "の手順を所作にまとめて実行計画を作る"
            if stop.is_set():
                raise InterruptedError("タスク理解を停止しました")
            with trace.call(subject + purpose):
                decision, stats = ask_qwen(messages, schema, stop)
                if stop.is_set():
                    raise InterruptedError("タスク理解を停止しました")
        actions, steps = compile_decision(decision)
        plan = dict(schema="kata-task-plan-v1", task=task["id"], model=MODEL, model_digest=tag["digest"],
                    input_sha256=identity, inference=stats, actions=actions, steps=steps, **provenance)
        return dict(plan=plan, decision=decision, source_run_id=origin)


def prepare_registered_plans(stop):
    from .tasks import TaskCatalog

    catalog = TaskCatalog(LIBRARY)
    planner = TaskUnderstanding()
    # A new teaching may need the large vision context. Load it before short
    # planning requests so Ollama can reuse the same runner on the Jetson.
    tasks = sorted(catalog.tasks.values(), key=lambda task: "teaching_events" not in task)
    for task in tasks:
        task_id = task["id"]
        try:
            recipe, names = catalog.planning_inputs(task_id)
            profiles = {name:catalog.profile_config(task_id, name) for name in names}
            result = planner.plan(dict(task=task, recipe=recipe), RUNS/".plan-preparation", stop,
                                  prepared_profiles=profiles)
            print(json.dumps(dict(task=task_id, **result["plan_result"]), ensure_ascii=False), flush=True)
        except InterruptedError:
            break
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            print(f"{task_id} の実行計画の事前準備に失敗しました。{exc}", file=sys.stderr, flush=True)


def preload_qwen():
    # On a cold start the 35B model can take longer than an inference request.
    # Closing this connection early also cancels the load on the Ollama side.
    result = request_json("POST", f"http://{ENGINE}:11434/api/generate",
                          dict(model=MODEL, keep_alive=-1, stream=False, options=dict(num_ctx=16384)),
                          timeout=300)
    if result.get("model") != MODEL or result.get("done_reason") != "load":
        raise RuntimeError("Qwenの事前ロードに失敗しました")


def main():
    prepare_only = sys.argv[1:] == ["prepare"]
    if prepare_only or MODE == "live":
        stop = Event()

        def interrupt(*_):
            stop.set()
            raise SystemExit(0)

        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)
        prepare_registered_plans(stop)
        if prepare_only or stop.is_set():
            return
        # Warm up even on a full cache hit, after any larger vision requests.
        preload_qwen()
    serve(TaskUnderstanding())


if __name__ == "__main__":
    main()
