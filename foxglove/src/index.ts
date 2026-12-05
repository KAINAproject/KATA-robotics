import type { ExtensionContext, PanelExtensionContext } from "@foxglove/extension";
import { RobotScene } from "./scene";
import { css } from "./style";
import { Call, CloudData, PerceptionData, SceneData, Status, TOPIC, states } from "./types";

const inference = `<div class="workspace"><section class="viewport">
  <div class="bar"><h2>ロボットと次の動作</h2><button class="small" data-id="view">視点を戻す</button></div>
  <div class="canvas" data-id="canvas"></div>
  <div class="leg"><span data-id="reference-legend" hidden><i></i>右手 <i class="left"></i>左手</span>
  <span data-id="dp-legend" hidden><i class="dp"></i>DP 予測</span><span data-id="path-label">軌跡待ち</span></div>
  <div class="leg layers"><label><input data-id="cloud" type="checkbox" checked> D435 点群</label>
  <label><input data-id="objects" type="checkbox" checked> 物体の認識位置</label><span data-id="observation">観測待ち</span></div>
  <div class="leg" data-id="coordinates" hidden></div><div class="leg" data-id="origin">座標を待っています</div></section>
  <div class="rail"><section class="history"><div class="bar"><h2>スキル呼び出し <small data-id="total"></small></h2>
  <label><input type="checkbox" data-id="children"> 子スキル</label></div>
  <ol data-id="list" aria-label="スキル呼び出し履歴（最新順）"></ol><p class="empty" data-id="empty">呼び出しを待っています</p></section>
  <section class="control"><div class="state"><h2>推論操作</h2><span class="pill" data-id="state">待機中</span></div>
  <label class="task">タスク<select data-id="task"></select></label>
  <div class="actions"><button data-act="home">初期位置移動</button><button class="primary" data-act="start">推論開始</button>
  <button class="stop" data-act="stop">推論停止</button></div><p class="note" data-id="note"></p><p class="alert" role="alert" data-id="alert"></p>
  </section></div></div>`;
const recording = `<main class="record"><div class="recbody"><div class="rectop"><div><h2>教示データ録画</h2>
  <p class="note" data-id="source"></p></div><div class="clock" data-id="duration">00:00</div></div>
  <div class="state"><label class="task">タスク<select data-id="task"></select></label><span class="pill" data-id="state">待機中</span></div>
  <div class="actions"><button class="primary" data-act="start">録画開始</button><button class="stop" data-act="stop">録画停止・保存</button></div>
  <table><thead><tr><th>収録元</th><th>画像・関節</th><th>深度</th></tr></thead><tbody data-id="counts"></tbody></table>
  <p class="note" data-id="note"></p><output class="file" data-id="file"></output><p class="alert" role="alert" data-id="alert"></p>
  </div></main>`;

const streams = [
  ["D435 正面", "/camera/center/rgb", "/camera/center/depth/image_raw"],
  ["Gemini 336", "/kaina/camera/gemini336/color", "/kaina/camera/gemini336/depth"],
  ["左手首カメラ", "/camera/wrist/left/rgb"],
  ["右手首カメラ", "/camera/wrist/right/rgb"],
  ["関節実測", "/joint_states"],
];

function newId() {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const a = crypto.getRandomValues(new Uint8Array(16));
  a[6] = (a[6]! & 15) | 64;
  a[8] = (a[8]! & 63) | 128;
  const s = Array.from(a, (x) => x.toString(16).padStart(2, "0")).join("");
  return [s.slice(0, 8), s.slice(8, 12), s.slice(12, 16), s.slice(16, 20), s.slice(20)].join("-");
}

function panel(ctx: PanelExtensionContext, record: boolean) {
  const name = record ? "録画" : "推論";
  ctx.setDefaultPanelTitle("KATA " + name);
  const host = document.createElement("div");
  host.style.cssText = "height:100%;width:100%;min-height:0;container-type:inline-size";
  ctx.panelElement.replaceChildren(host);
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML =
    "<style>" +
    css +
    '</style><div class="app"><header><span class="brand">KATA</span><h1>' +
    name +
    "</h1>" +
    (record
      ? ""
      : '<div class="now" data-id="now" role="status"><small data-id="now-label">現在の動作</small><strong data-id="current">接続待ち</strong></div>') +
    '<span class="mode"><i class="dot"></i><span data-id="mode">接続待ち</span></span></header>' +
    (record ? recording : inference) +
    "</div>";
  const get = <T extends HTMLElement = HTMLElement>(id: string) =>
    root.querySelector<T>('[data-id="' + id + '"]')!;
  const set = (id: string, text: string) => {
    const el = get(id);
    if (el.textContent !== text) el.textContent = text;
  };
  const select = get<HTMLSelectElement>("task"),
    actions = Array.from(root.querySelectorAll<HTMLButtonElement>("button[data-act]"));
  let status: Status | undefined,
    scene: RobotScene | undefined,
    calls: Call[] = [],
    busy = false,
    lastBeat = 0,
    wasFresh = false;
  let listKey = "",
    sceneKey = "",
    tasksKey = "",
    sceneFault = "",
    pending: { key: string; id: string } | undefined,
    waiting = "",
    waitingAt = 0,
    closed = false;
  const rowCells = record
    ? streams.map(([name, , depth]) => {
        const row = document.createElement("tr"),
          first = row.insertCell(),
          count = row.insertCell(),
          dep = row.insertCell();
        first.textContent = name!;
        dep.textContent = depth ? "0" : "—";
        get("counts").append(row);
        return [count, dep];
      })
    : [];
  let observationKey = "",
    cloudKey = "";
  if (!record) {
    try {
      scene = new RobotScene(get("canvas"), (msg) => {
        sceneFault = msg;
        set("origin", "3Dモデルの表示エラー　" + msg);
      });
    } catch (err) {
      sceneFault = String(err);
      set("origin", "3Dの初期化エラー　" + sceneFault);
    }
    const layers = () =>
      scene?.showLayers(get<HTMLInputElement>("cloud").checked, get<HTMLInputElement>("objects").checked);
    get("cloud").onchange = layers;
    get("objects").onchange = layers;
    get("view").onclick = () => scene?.home();
    get("children").onchange = () => {
      listKey = "";
      renderCalls();
    };
  }
  function renderCalls() {
    const children = get<HTMLInputElement>("children").checked;
    const list = children ? calls : calls.filter((s) => !s.parent);
    const signature = JSON.stringify([children, list]);
    if (signature === listKey) return;
    listKey = signature;
    const ol = get("list"),
      previousTop = ol.scrollTop,
      previousHeight = ol.scrollHeight;
    const frag = document.createDocumentFragment();
    for (const call of [...list].reverse()) {
      const row = document.createElement("li"),
        t = document.createElement("time"),
        detail = document.createElement("div");
      const title = document.createElement("b"),
        meta = document.createElement("small"),
        flag = document.createElement("em");
      row.className = "step " + (call.parent ? "sub " : "") + call.state;
      t.textContent = "+" + call.at.toFixed(1) + "s";
      title.textContent =
        (!call.parent && call.step > 0 ? String(call.step).padStart(2, "0") + "　" : "") + call.name;
      const path = call.module + (call.name !== call.skill ? " / " + call.skill : "");
      meta.textContent = [path, call.outputs.length ? "返却 " + call.outputs.join(", ") : "", call.error]
        .filter(Boolean)
        .join(" · ");
      flag.textContent = states[call.state] ?? call.state;
      detail.append(title, meta);
      row.append(t, detail, flag);
      frag.append(row);
    }
    ol.replaceChildren(frag);
    ol.scrollTop = previousTop <= 10 ? 0 : previousTop + ol.scrollHeight - previousHeight;
    get("empty").hidden = !!list.length;
    set("total", list.length ? "(" + list.length + ")" : "");
  }
  function drawStatus() {
    const fresh = Date.now() - lastBeat < 3300 && !!status?.online;
    if (!record && wasFresh && !fresh) resetInference();
    wasFresh = fresh;
    const control = fresh && typeof ctx.callService === "function";
    const app = root.querySelector(".app")!;
    app.classList.toggle("online", fresh);
    app.classList.toggle("live", fresh && status?.mode === "live");
    set("mode", fresh ? (status?.mode === "live" ? "実機接続" : "記録データ・ドライラン") : "接続待ち");
    const session = record ? status?.recording : status?.run,
      state = session?.state ?? "idle";
    if (!record) {
      const run = status?.run;
      const running = fresh && state === "running";
      get("now").classList.toggle("active", running);
      set("now-label", running && run?.step ? "現在の動作　手順 " + run.step : "現在の動作");
      const name =
        run?.skill_name ??
        calls.find((c) => !c.parent && c.step === run?.step && c.skill === run?.skill)?.name;
      set(
        "current",
        !fresh ? "接続待ち" : running ? (name ?? run?.message ?? "準備中") : (states[state] ?? state),
      );
    }
    const active = (record ? ["recording", "saving"] : ["running", "stopping"]).includes(state);
    const tasks = status?.tasks ?? [];
    const key = JSON.stringify(tasks);
    if (key !== tasksKey) {
      tasksKey = key;
      const selected = select.value;
      select.replaceChildren(...tasks.map((t) => new Option(t.name, t.id)));
      select.value = tasks.some((t) => t.id === selected)
        ? selected
        : tasks.some((t) => t.id === "sadocupyakan-v2")
          ? "sadocupyakan-v2"
          : (tasks[0]?.id ?? "");
    }
    if (active && session?.task) select.value = session.task;
    if (pending && session?.run_id === pending.id) pending = undefined;
    if (waiting && (session?.run_id === waiting || (fresh && Date.now() - waitingAt > 3500))) waiting = "";
    set("state", states[state] ?? state);
    select.disabled = !control || active || busy || !!waiting;
    for (const b of actions)
      b.disabled =
        !control ||
        busy ||
        (b.dataset.act === "stop"
          ? !active || ["saving", "stopping"].includes(state)
          : active || !select.value || !!waiting);
    if (record) {
      const rec = status?.recording;
      const s = Math.floor(rec?.elapsed_s ?? 0);
      set(
        "duration",
        Math.floor(s / 60)
          .toString()
          .padStart(2, "0") +
          ":" +
          (s % 60).toString().padStart(2, "0"),
      );
      streams.forEach(([, color, depth], i) => {
        rowCells[i]![0]!.textContent = (rec?.counts?.[color!] ?? 0).toLocaleString();
        rowCells[i]![1]!.textContent = depth ? (rec?.counts?.[depth] ?? 0).toLocaleString() : "—";
      });
      set(
        "source",
        !status?.mode
          ? ""
          : status.mode === "live"
            ? "カメラ4台と制御PCの関節実測"
            : "記録クリップのカメラ4台と関節実測",
      );
      set(
        "file",
        rec?.file ? "Jetson  runs/" + rec.file + "　" + ((rec.bytes ?? 0) / 1048576).toFixed(1) + " MiB" : "",
      );
    }
    let note = fresh
      ? (session?.message ?? "")
      : (status?.message ?? "KATA の Foxglove WebSocket に接続してください");
    if (fresh && !control) note = "このデータソースは操作に対応していません";
    if (record && fresh && !note)
      note =
        state === "saved"
          ? "MCAPを保存しました"
          : state === "recording"
            ? "カメラと関節実測を収録中"
            : state === "saving"
              ? "MCAPを確定しています"
              : "";
    set("note", note);
  }
  for (const b of actions)
    b.onclick = async () => {
      if (b.disabled || busy || !ctx.callService) return;
      const act = b.dataset.act!,
        scope = record ? "teaching" : "inference",
        key = scope + "/" + act + "/" + select.value;
      const session = record ? status?.recording : status?.run;
      if (act !== "stop" && pending?.key !== key) pending = { key, id: newId() };
      const body =
        act === "stop" ? { run_id: session?.run_id } : { task: select.value, request_id: pending!.id };
      busy = true;
      set("alert", "");
      drawStatus();
      try {
        const res = (await ctx.callService("/kata/" + scope + "/" + act, body)) as {
          ok: boolean;
          run_id: string;
        };
        if (!res?.ok) throw Error("Executorから操作の受付結果を取得できませんでした");
        if (act !== "stop") {
          waiting = res.run_id;
          waitingAt = Date.now();
        }
      } catch (err) {
        if (!closed) set("alert", String(err));
      } finally {
        if (!closed) {
          busy = false;
          drawStatus();
        }
      }
    };
  function resetPath() {
    sceneKey = "";
    scene?.clearMotion();
    set("path-label", "軌跡待ち");
    get("reference-legend").hidden = get("dp-legend").hidden = true;
  }
  function resetInference() {
    calls = [];
    cloudKey = observationKey = sceneKey = "";
    scene?.clear();
    scene?.showCloud();
    scene?.showObjects([]);
    get("list").scrollTop = 0;
    renderCalls();
    set("observation", "点群待ち");
    set("path-label", "軌跡待ち");
    get("reference-legend").hidden = get("dp-legend").hidden = get("coordinates").hidden = true;
  }
  function captureTime(stamp: string) {
    const ms = Number(BigInt(stamp) / 1_000_000n);
    return (
      new Date(ms).toLocaleTimeString("ja-JP", { hour12: false }) + "." + String(ms % 1000).padStart(3, "0")
    );
  }
  ctx.subscribe(
    (record ? ["status"] : ["status", "skills", "scene", "perception", "cloud"]).map((n) => ({
      topic: TOPIC + n,
    })),
  );
  ctx.watch("currentFrame");
  ctx.watch("didSeek");
  ctx.watch("colorScheme");
  ctx.onRender = (event, done) => {
    try {
      if (event.colorScheme)
        root.querySelector(".app")!.classList.toggle("light", event.colorScheme === "light");
      if (event.didSeek) {
        status = undefined;
        lastBeat = 0;
        if (!record) resetInference();
      }
      for (const msg of event.currentFrame ?? []) {
        if (msg.topic === TOPIC + "status") {
          const next = msg.message as Status;
          if (!record && next.online && next.run?.run_id !== status?.run?.run_id) {
            resetInference();
          } else if (
            !record &&
            (next.run?.step !== status?.run?.step || next.run?.state !== status?.run?.state)
          ) {
            resetPath();
          }
          status = next;
          lastBeat = Date.now();
        }
        if (msg.topic === TOPIC + "skills" && !record) {
          const data = msg.message as { run_id?: string; calls: Call[] };
          if (status?.run?.run_id && data.run_id !== status.run.run_id) continue;
          calls = data.calls;
          renderCalls();
        }
        if (msg.topic === TOPIC + "cloud" && !record) {
          const data = msg.message as CloudData;
          if (status?.run?.run_id && data.run_id !== status.run.run_id) continue;
          const key = JSON.stringify([data.run_id, data.session, data.timestamp_ns, data.error]);
          if (key !== cloudKey) {
            cloudKey = key;
            scene?.showCloud(data.cloud);
            set(
              "observation",
              data.cloud && data.timestamp_ns
                ? [
                    data.mode === "live" ? "ライブ" : "教示録画",
                    captureTime(data.timestamp_ns),
                    data.cloud.count.toLocaleString() + " 点",
                  ].join(" · ")
                : (data.error ?? "点群待ち"),
            );
          }
        }
        if (msg.topic === TOPIC + "perception" && !record) {
          const data = msg.message as PerceptionData;
          if (status?.run?.run_id && data.run_id !== status.run.run_id) continue;
          const key = JSON.stringify([data.run_id, data.step, data.phase, data.timestamp_ns, data.error]);
          if (key !== observationKey) {
            observationKey = key;
            scene?.showObjects(data.objects);
            const coords = data.objects
              .map((obj) => obj.label + "　XYZ (m)　" + obj.position_m.map((n) => n.toFixed(3)).join(" / "))
              .join("　");
            const plan = data.objects
              .filter((obj) => obj.planning_position_m)
              .map((obj) => obj.planning_position_m!.map((n) => n.toFixed(3)).join(" / "))
              .join("　");
            set(
              "coordinates",
              (data.timestamp_ns ? "最終観測 " + captureTime(data.timestamp_ns) + "　" : "") +
                coords +
                (plan ? "　·　ドライラン計画入力　" + plan : ""),
            );
            get("coordinates").hidden = !coords;
          }
        }
        if (msg.topic === TOPIC + "scene" && !record) {
          const data = msg.message as SceneData & { fault?: string };
          if (status?.run?.run_id && data.run_id !== status.run.run_id) continue;
          if (status?.run && data.step !== status.run.step && !data.fault) continue;
          if (data.fault) {
            scene?.clear();
            sceneKey = "";
            get("reference-legend").hidden = get("dp-legend").hidden = true;
            set("path-label", "軌跡待ち");
            set("origin", "軌跡の読み込みエラー　" + data.fault);
            continue;
          }
          const key = JSON.stringify([data.run_id, data.measured, data.table, data.plan, data.prediction]);
          if (key !== sceneKey) {
            sceneKey = key;
            scene?.update(data);
            const predicting = !!data.prediction?.points.length;
            get("reference-legend").hidden = !data.plan.length;
            get("dp-legend").hidden = !predicting;
            set(
              "path-label",
              predicting
                ? (data.prediction!.side === "right" ? "右手" : "左手") +
                    (data.prediction!.fixture ? "・検証用録画の予測" : "・最新の予測軌道")
                : data.plan.length
                  ? "現在位置から区間の終点まで"
                  : "軌跡待ち",
            );
          }
          if (!sceneFault)
            set(
              "origin",
              data.frame +
                "　·　" +
                (data.joint_source === "feedback" ? "関節実測" : "参照姿勢") +
                "　·　" +
                (data.table_source === "reference" ? "参照の机" : "観測した机"),
            );
        }
      }
      drawStatus();
    } catch (err) {
      set("alert", String(err));
    } finally {
      done();
    }
  };
  drawStatus();
  const timer = window.setInterval(drawStatus, 750);
  return () => {
    closed = true;
    window.clearInterval(timer);
    scene?.dispose();
    host.remove();
  };
}

export function activate(ctx: ExtensionContext) {
  ctx.registerPanel({
    name: "KATA 推論",
    initPanel: (context) => panel(context, false),
  });
  ctx.registerPanel({
    name: "KATA 録画",
    initPanel: (context) => panel(context, true),
  });
}
