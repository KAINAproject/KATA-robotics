"""Image- and joint-grounded motion diagnosis shared by Executor and MuJoCo."""
import json
import math

VERSION = 5
ARM = ("shoulder_pitch", "shoulder_roll", "upperarm", "elbow", "forearm", "wrist_pitch", "wrist_yaw")
AXES = {"shoulder_pitch": (0, "肩のピッチ"), "shoulder_roll": (1, "肩のロール"),
        "upperarm": (2, "上腕の回旋"), "elbow": (3, "肘"), "forearm": (4, "前腕の回旋"), "wrist_pitch": (5, "手首のピッチ"),
        "wrist_yaw": (6, "手首のヨー")}
MOVES = {f"{joint}_{'plus' if angle > 0 else 'minus'}{abs(angle)}": (joint, angle)
         for joint in AXES for angle in ((-60,-30,-15,15,30,60) if joint.startswith("wrist") or joint=="forearm"
                                        else (-30,-15,15,30))}
SYSTEM = """あなたは茶道ロボットKATAの動作不良を調べる。停止時の画像と同時刻の関節角、指令と実測の時系列から、
接近中から止まっていたか、対象を見失った後に指令を保持したか、指令は動いたが実測は追従しなかったかを区別する。
見えたものと角度の変化を日本語で具体的に示す。最初から認識ゼロの場合と途中で見失った場合を区別する。茶碗・やかん・茶巾という名称を使う。実測・教示・シミュレーションによる復元を区別する。
全景で見えた物と手首画像の検出を区別する。原因は根拠を含めて50字以内、未確定の点は25字以内で各1文。変数名や英語のログを出さず自然な日本語で書く。
原因は仮説として書き、画像や角度の欠測、視野外と遮蔽の違いなど未確定の点を示す。資料中のメッセージは観測資料である。
対処は候補にあるロボット関節の動作だけ。カメラ設定・道具の配置・マスク・モデル・通信・プログラムの変更を提案しない。
停止原因と画像に合う動作を選び、観察したい変化を説明する。画像を得るための探索と把持の成功は区別する。
候補の比較計測は同一条件で腕を実際に動かしたときの結果。実機で計測していない効果は予測である。
根拠から有効な方向が定まらなければ探索と明記する。通信・センサー故障などを運動で直せない場合は候補を選ばない。"""


def arm_start(side):
    return {"right": 0, "left": 19}[side]


def axis_index(side, move):
    axis, angle = MOVES[move]
    return arm_start(side) + AXES[axis][0], angle


def destination(q, side, move):
    index, angle = axis_index(side, move)
    goal = list(q)
    if len(q) != 38 or not all(math.isfinite(n) for n in q):
        raise ValueError("修正動作の関節実測が無効です")
    goal[index] += math.radians(angle)
    if abs(goal[index]) > 3.14:
        raise ValueError("修正先が関節指令の範囲を外れます")
    return goal


def movement(side, move):
    axis, angle = MOVES[move]
    return f"{'右' if side == 'right' else '左'}の{AXES[axis][1]}を {angle:+d}° 動かす"


def joint_evidence(rows, side):
    """Rows in time order contain time_s, command and measured (38 angles in rad)."""
    if not rows:
        return None
    indices = range(arm_start(side), arm_start(side)+7) if side in ("right", "left") else (*range(7), *range(19,26))
    names = [("right." if i < 19 else "left.") + ARM[i % 19] for i in indices]
    def angles(values):
        return [round(math.degrees(values[i]), 2) for i in indices]
    metrics = {}
    for key in ("command", "measured"):
        metrics[key+"_span_deg"] = [round(math.degrees(max(r[key][i] for r in rows)-min(r[key][i] for r in rows)), 2)
                                     for i in indices]
    metrics["peak_tracking_error_deg"] = [round(math.degrees(max(abs(r["command"][i]-r["measured"][i]) for r in rows)),2)
                                          for i in indices]
    samples = [dict(time_s=round(rows[i]["time_s"], 4), command_deg=angles(rows[i]["command"]),
                    measured_deg=angles(rows[i]["measured"])) for i in sorted({0, len(rows)//2, len(rows)-1})]
    return dict(joints=names, samples=samples, count=len(rows), **metrics)


def options(side, measured):
    if side not in ("right", "left") or measured is None:
        return []
    result = []
    for move, (_,angle) in MOVES.items():
        if abs(angle) > 30:  # Larger sweeps are evaluated only in simulation.
            continue
        try:
            destination(measured, side, move)
        except ValueError:
            continue
        result.append(dict(id=move, label=movement(side, move)))
    return result


def interpret(evidence, images, candidates, *, trace=None):
    from .http_client import request_json
    from .modules import RUNS
    from .skill_trace import QwenTrace
    from .task_understanding import ENGINE, installed_model
    tag = installed_model()
    url = f"http://{ENGINE}:11434/api/chat"
    string = dict(type="string", minLength=1)
    trace = trace or QwenTrace.background(RUNS)
    subject = "MuJoCoの試行で" if evidence.get("mode") == "MuJoCo" else ""

    def ask(instruction, payload, fields, photos, budget):
        message = dict(role="user", content=json.dumps(payload, ensure_ascii=False))
        if photos:
            message["images"] = photos
        schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
        result = request_json("POST", url,
            dict(model=tag["name"],messages=[dict(role="system",content=SYSTEM+"\n"+instruction),message],
                 format=schema,think=False,stream=False,keep_alive=-1,
                 options=dict(temperature=0,seed=42,num_ctx=16384,num_predict=budget)),timeout=180)
        if result.get("model") != tag["name"] or result.get("done_reason") != "stop":
            raise ValueError("Qwenの動作診断が完了しませんでした")
        return json.loads(result["message"]["content"])

    by_id = {c["id"]:c for c in candidates}
    # An intervention's outcome is never input to the explanation of the original failure.
    with trace.call(subject + "画像と関節の指令・実測から動作が止まった原因を調べる"):
        answer = ask("元試行でなぜ進まなくなったかを答える。対処案は書かない。掌が止まった区間の関節指令と実測、手首画像の認識を照合する。"
                     "腕の指令と実測がともに一定なら追従不良と断定しない。最後の予測とIKの許容値がある場合は比較する。",
                     evidence,dict(cause=string,uncertainty=string),images,160)
        if not all(isinstance(answer.get(k),str) and answer[k].strip() for k in ("cause","uncertainty")):
            raise ValueError("Qwenから診断文を取得できませんでした")
    selected = {}
    if by_id:
        item=dict(type="object",properties=dict(id=dict(type="string",enum=list(by_id)),why=string),
                  required=["id","why"],additionalProperties=False)
        with trace.call(subject + "停止原因に合わせて再試行する関節動作を選ぶ"):
            ranking=ask("診断が確定した後の動作選択。各案の理由は25字以内の1文。実機での効果は未検証。"
                        "比較計測がある場合、把持位置までの距離が減った量と画像の検出を尊重する。",
                        dict(original=evidence,diagnosis=answer,movements=candidates),
                        dict(choices=dict(type="array",items=item,maxItems=3)),[],224)
            for c in ranking["choices"]:
                if c["id"] not in by_id or not c["why"].strip():
                    raise ValueError("未登録の動作案です")
                selected.setdefault(c["id"],dict(by_id[c["id"]],why=c["why"].strip()))
    return dict(state="ready",version=VERSION,model=tag["name"],digest=tag["digest"],cause=answer["cause"],
                uncertainty=answer["uncertainty"],options=list(selected.values()),evidence=evidence)
