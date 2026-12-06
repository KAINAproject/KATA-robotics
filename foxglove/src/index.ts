import type { ExtensionContext, PanelExtensionContext } from "@foxglove/extension";
import { callTitle, errorLabel, runNote } from "./actionLabels";
import { RobotScene } from "./scene";
import { css } from "./style";
import {
  Call, CloudData, displayLayers, FONT_SIZE_PERCENTAGES, ObjectDisplay, PerceptionData,
  savedFontSizePercent, SceneData, Status, TOPIC, states,
} from "./types";

const MAX_VISIBLE_CALLS = 5;

const inference = `<div class="workspace"><section class="viewport">
  <div class="bar scene-bar"><h2>ロボットと次の動作</h2>
  <div class="layers" role="group" aria-label="3D表示">
  <label><input data-id="cloud" type="checkbox"> 机付近の点群を表示</label>
  <label>物体位置 <select data-id="objects"><option value="markers">位置マーカー</option><option value="models">GLBモデル</option><option value="off">非表示</option></select></label>
  <button class="small" data-id="view">視点を戻す</button></div></div>
  <div class="canvas" data-id="canvas"></div>
  <div class="leg"><span data-id="reference-legend" hidden><i></i>右手 <i class="left"></i>左手</span>
  <span data-id="dp-legend" hidden><i class="dp"></i>AIの予測線</span><span data-id="path-label">軌跡待ち</span></div>
  <div class="leg" data-id="observation">点群待ち</div>
  <div class="leg" data-id="model-status" role="status" hidden></div>
  <details class="object-coords" data-id="coordinates" hidden><summary data-id="object-summary"></summary><div data-id="object-rows"></div></details><div class="leg" data-id="origin">座標を待っています</div></section>
  <div class="rail"><section class="history"><div class="bar"><h2>スキル呼び出し <small data-id="total"></small></h2>
  <label><input type="checkbox" data-id="children"> 子スキル・詳細</label></div>
  <ol data-id="list" aria-label="スキル呼び出し履歴（最新順）"></ol><p class="empty" data-id="empty">呼び出しを待っています</p></section>
  <section class="control"><div class="state"><h2>推論操作</h2><span class="pill" data-id="state">待機中</span>
  <label class="font-size">文字サイズ<select data-id="font-size"></select></label></div>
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
  host.style.cssText = "height:100%;width:100%;min-height:0;container:operator-panel / inline-size";
  ctx.panelElement.replaceChildren(host);
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML =
    "<style>" +
    css +
    '</style><div class="app"><header><span class="brand">KATA</span><h1>' +
    name +
    '</h1><span class="mode"><i class="dot"></i><span data-id="mode">接続待ち</span></span></header>' +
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
  let rootCalls = new Map<number, Call>();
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
  let layers = displayLayers(ctx.initialState);
  let hasCoordinates = false;
  let tracking: PerceptionData | undefined;
  let anchor: PerceptionData | undefined;
  function subscribe() {
    const topics = record ? ["status"] : ["status", "skills", "scene", "perception", "objects"];
    if (!record && layers.cloud) topics.push("cloud");
    ctx.subscribe(topics.map(n => ({ topic: TOPIC + n })));
  }
  if (!record) {
    try {
      scene = new RobotScene(get("canvas"), (msg) => {
        sceneFault = msg;
        set("origin", "3Dモデルの表示エラー　" + msg);
      }, (msg) => {
        set("model-status", msg);
        get("model-status").hidden = !msg;
      });
    } catch (err) {
      sceneFault = String(err);
      set("origin", "3Dの初期化エラー　" + sceneFault);
    }
    const fontSize = get<HTMLSelectElement>("font-size");
    fontSize.replaceChildren(...FONT_SIZE_PERCENTAGES.map((percent) => new Option(percent + "%", String(percent))));
    fontSize.value = String(savedFontSizePercent(ctx.initialState));
    const applyFontSize = () =>
      host.style.setProperty("--rail-font-scale", String(Number(fontSize.value) / 100));
    const saveDisplay = () =>
      ctx.saveState({ ...(ctx.initialState as object), layers, fontSizePercent: Number(fontSize.value) });
    fontSize.onchange = () => {
      applyFontSize();
      saveDisplay();
    };
    applyFontSize();

    const cloud = get<HTMLInputElement>("cloud"), objects = get<HTMLSelectElement>("objects");
    cloud.checked = layers.cloud;
    objects.value = layers.objects;
    const showLayers = () => {
      scene?.showLayers(layers.cloud, layers.objects);
      get("observation").hidden = !layers.cloud;
      get("coordinates").hidden = layers.objects === "off" || !hasCoordinates;
    };
    cloud.onchange = objects.onchange = () => {
      const cloudChanged = layers.cloud !== cloud.checked;
      layers = { cloud: cloud.checked, objects: objects.value as ObjectDisplay };
      if (cloudChanged) subscribe();
      showLayers();
      saveDisplay();
    };
    showLayers();
    get("view").onclick = () => scene?.home();
    get("children").onchange = () => {
      listKey = "";
      renderCalls();
    };
  }
  function renderCalls() {
    const children = get<HTMLInputElement>("children").checked;
    const parents = calls.filter((call) => !call.parent);
    rootCalls = new Map(parents.map((call) => [call.step, call]));
    const list = children ? calls : parents;
    const recent = list.slice(-MAX_VISIBLE_CALLS).reverse().map((call) => ({
      call, label: callTitle(call, rootCalls.get(call.step - 1), status?.run?.task),
    }));
    const signature = JSON.stringify([children, list.length, recent]);
    if (signature === listKey) return;
    listKey = signature;
    const ol = get("list"),
      previousTop = ol.scrollTop,
      previousHeight = ol.scrollHeight;
    const frag = document.createDocumentFragment();
    for (const { call, label } of recent) {
      const row = document.createElement("li"),
        t = document.createElement("time"),
        detail = document.createElement("div");
      const title = document.createElement("b"),
        meta = document.createElement("small"),
        flag = document.createElement("em");
      row.className = "step " + (call.parent ? "sub " : "") + call.state;
      t.textContent = "+" + call.at.toFixed(1) + "s";
      const stepNumber = !call.parent && call.step > 0 ? String(call.step).padStart(2, "0") + "　" : "";
      const phase = label.match(/（[^（）]+）$/u)?.[0];
      title.textContent = stepNumber + (phase ? label.slice(0, -phase.length) : label);
      if (phase) {
        const suffix = document.createElement("span");
        suffix.textContent = phase;
        title.append(suffix);
      }
      const path = label === call.skill ? call.module : call.module + " / " + call.skill;
      meta.textContent = [
        children ? path : "",
        children && call.outputs.length ? "返却 " + call.outputs.join(", ") : "",
        call.error && !children ? errorLabel(call.error) : call.error,
      ]
        .filter(Boolean)
        .join(" · ");
      flag.textContent = states[call.state] ?? call.state;
      detail.append(title);
      if (meta.textContent) detail.append(meta);
      row.append(t, detail, flag);
      frag.append(row);
    }
    ol.replaceChildren(frag);
    ol.scrollTop = previousTop <= 10 ? 0 : previousTop + ol.scrollHeight - previousHeight;
    get("empty").hidden = !!list.length;
    const count = list.length > recent.length ? `最新${recent.length}件 / 全${list.length}件` : `${list.length}件`;
    set("total", list.length ? count : "");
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
    if (fresh && !record && status?.run)
      note = runNote(status.run, rootCalls.get((status.run.step ?? 0) - 1));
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
    hasCoordinates = false;
    tracking = anchor = undefined;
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
  subscribe();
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
        if (msg.topic === TOPIC + "cloud" && !record && layers.cloud) {
          const data = msg.message as CloudData;
          if (status?.run?.run_id && data.run_id !== status.run.run_id) continue;
          const key = JSON.stringify([data.run_id, data.session, data.sequence, data.timestamp_ns, data.table, data.error]);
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
        if (!record && (msg.topic === TOPIC + "objects" || msg.topic === TOPIC + "perception")) {
          const incoming = msg.message as PerceptionData;
          if (status?.run?.run_id && incoming.run_id !== status.run.run_id) continue;
          if (msg.topic === TOPIC + "objects") tracking = incoming;
          else anchor = incoming;
          const data = tracking ?? anchor!;
          const plans = (anchor?.objects ?? []).filter(o => o.planning_position_m).map(o =>
            "ドライラン計画入力　" + o.planning_position_m!.map(n => n.toFixed(3)).join(" / "));
          const key = JSON.stringify([data.run_id, data.step, data.phase, data.timestamp_ns, data.objects, data.error, plans]);
          if (key !== observationKey) {
            observationKey = key;
            scene?.showObjects(data.objects);
            const sources = { observed: "カメラ実測", hand_estimate: "手先推定", last_seen: "最終観測位置", last_estimate: "最終推定位置" };
            const lines = data.objects.map(obj => {
              const source = sources[obj.position_source ?? "observed"];
              const stamp = obj.observed_ns || data.timestamp_ns;
              return obj.label + "（" + source + "）　" + obj.position_m.map(n => n.toFixed(3)).join(" / ")
                + (stamp ? "　最終観測 " + captureTime(stamp) : "");
            });
            const moving = data.objects.filter(o => o.position_source === "hand_estimate").map(o => o.label);
            set("object-summary", data.error ?? ("物体位置 " + lines.length + "件" + (moving.length ? "　手先推定 · " + moving.join("・") : "")));
            set("object-rows", [...lines, ...plans].join("\n"));
            hasCoordinates = !!lines.length || !!data.error;
            get("coordinates").hidden = layers.objects === "off" || !hasCoordinates;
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
            if (!layers.cloud && cloudKey) {
              cloudKey = "";
              scene?.showCloud();
              set("observation", "点群待ち");
            }
            scene?.update(data);
            const predicting = !!data.prediction?.points.length;
            get("reference-legend").hidden = !data.plan.length;
            get("dp-legend").hidden = !predicting;
            set(
              "path-label",
              predicting
                ? (data.prediction!.side === "right" ? "右手" : "左手") +
                    (data.prediction!.fixture ? "・検証用録画の予測" : "")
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
