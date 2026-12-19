"""Build offline clips with VOICEVOX:ずんだもん (ノーマル)."""
import json
import os
import io
import wave
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import numpy as np

root = Path(__file__).resolve().parents[1] / "src"
engine = os.getenv("VOICEVOX_URL", "http://127.0.0.1:50021")

def synth(text):
    params = urlencode(dict(speaker=3, text=text))
    with urlopen(engine + "/audio_query?" + params, data=b"", timeout=60) as response:
        query = json.load(response)
    query.update(speedScale=1.0, outputSamplingRate=24000, outputStereo=False)
    request = Request(engine + "/synthesis?speaker=3", json.dumps(query).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        return response.read()

axes = dict(shoulder_pitch="肩のピッチ", shoulder_roll="肩のロール", upperarm="上腕", elbow="ひじ",
            forearm="前腕", wrist_pitch="手首のピッチ", wrist_yaw="手首のヨー")
for digit, name in zip(("pinky","ring","middle","index","thumb"), ("小指","薬指","中指","人差し指","親指")):
    for axis in (("cm","mpa","mpf","pip") if digit == "thumb" else ("mp","pip")):
        sound = dict(cm="シーエム",mpa="エムピーエー",mpf="エムピーエフ",pip="ピーアイピー",mp="エムピー")[axis]
        axes[digit+"_"+axis] = name + "の" + sound
words = {side+"_"+key: label+word for side,label in (("right","右"),("left","左")) for key,word in axes.items()}
words.update(board="制御基板", unknown="関節", test="音声テストです")
for reason in ("通信異常","関節実測の更新停止","診断値の更新停止","入力電圧異常","過熱","電気系異常","過負荷","その他の機器異常","機器異常"):
    words[reason] = reason + "です"
for label, reading in zip(("やかん","茶巾","茶筅","建水","棗","茶碗"), ("やかん","ちゃきん","ちゃせん","けんすい","なつめ","ちゃわん")):
    for message in (f"クウェンは今の位置では{label}を掴めないと判断しました。深度を測って補正方向を確認します。",
                    f"クウェンが{label}を掴めると判断しました。指を閉じて把持します。"):
        words[message] = message.replace(label, reading)
stop = "把持を続けられることを確認できませんでした。指を開いたまま停止します。"
words[stop] = stop
words["correction"] = "クウェンが補正できると判断しました。指を開いたまま、深度で測った把持点へ"
for mm in range(11):
    words[str(mm)] = f"{mm}ミリ動かします。"

for name, message in (("operator-call", "作業者の方、復旧が必要です。画面を確認してください。"),
                      ("voltage-low", "電圧が低下しています。")):
    data = synth(message)
    with wave.open(io.BytesIO(data)) as src:
        samples = np.frombuffer(src.readframes(src.getnframes()), "<i2").astype(float)
    with wave.open(str(root / (name + ".wav")), "wb") as out:
        out.setparams((1,2,24000,0,"NONE",""))
        if name == "voltage-low":
            with wave.open(str(root.parents[1] / "web/voltage-low.wav")) as original:
                # Keep the two warning tones before the old speech begins.
                out.writeframes(np.frombuffer(original.readframes(43200), "<i2")[::2].tobytes())
        out.writeframes((samples * (21000 / np.max(abs(samples)))).astype("<i2").tobytes())

rate = 24000
index = {}
pending = root / "deviceVoice.wav.tmp"
with wave.open(str(pending),"wb") as out:
    out.setparams((1,2,rate,0,"NONE",""))
    for key, text in words.items():
        print(key, flush=True)
        with wave.open(io.BytesIO(synth(text))) as src:
            a = np.frombuffer(src.readframes(src.getnframes()),"<i2").astype(float)
        active = np.flatnonzero(abs(a)>45)
        a = a[max(0,active[0]-1200):active[-1]+1800]
        index[key] = [out.tell()/rate, len(a)/rate]
        out.writeframes((a * (21000 / np.max(abs(a)))).astype("<i2").tobytes())
pending.replace(root / "deviceVoice.wav")
(root/"deviceVoice.json").write_text(json.dumps(index,ensure_ascii=False,indent=2)+"\n")
