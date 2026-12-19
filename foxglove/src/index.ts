import { exhibition, rgbTopic } from "./exhibition";
import { placementPanel } from "./placementPanel";
import { voiceClip } from "./voiceClip";
import deviceUrl from "./deviceVoice.wav";
import speechIndex from "./deviceVoice.json";
import { deviceAlert, deviceSummary, deviceSpeech, DeviceVoice } from "./deviceAlerts";
import voltageUrl from "./voltage-low.wav";
import operatorCallUrl from "./operator-call.wav";
import type { ExtensionContext, PanelExtensionContext } from "@foxglove/extension";
import { ceremonyTask, TeachingActions } from "../../web/teaching-actions.js";
import { renderMotionCheck } from "../../web/motion-check.js";
import { callHistory, callTitle, errorLabel, runNote } from "./actionLabels";
import { RobotScene } from "./scene";
import { css } from "./style";
import {
  Call, CloudData, displayLayers, FONT_SIZE_PERCENTAGES, ObjectDisplay, OperatorTask, PerceptionData, RefinementMode,
  recognizedPosition, validPosition, savedFontSizePercent, SceneData, Status, TOPIC, states,
} from "./types";

let nextVoltageWarning = 0;
const refinementLabels: Record<RefinementMode, string> = { replay: "教示再生", ai: "AI補正あり", ik: "IKのみ" };

type TaskSettings = {
  taskId?: string;
  voiceEnabled?: boolean;
  deviceVoiceEnabled?: boolean;
  taskRefinement?: Record<string, RefinementMode>;
  actionRefinement?: Record<string, Record<string, RefinementMode | "">>;
  selectedActionIds?: number[];
};

const inference = `<div class="workspace"><section class="viewport">
  <div class="bar scene-bar"><h2>ロボットと次の動作</h2>
  <div class="layers" role="group" aria-label="3D表示">
  <label><input data-id="cloud" type="checkbox"> 机付近の点群を表示</label>
  <label>物体位置 <select data-id="objects"><option value="markers">位置マーカー</option><option value="models">GLBモデル</option><option value="off">非表示</option></select></label>
  <button class="small" data-id="view">視点を戻す</button></div></div>
  <div class="canvas" data-id="canvas"></div>
  <div class="leg"><span data-id="reference-legend" hidden><i></i>右手 <i class="left"></i>左手</span>
  <span data-id="dp-legend" hidden><i class="dp"></i>AIの予測線</span><span data-id="path-label">軌跡待ち</span></div>
  <div class="leg" data-id="ee-legend" hidden>
    <span><b class="sent-ee">□</b>送信指令EE</span><span data-id="measured-legend"><b class="measured-ee">●</b>実測EE</span>
    <span data-id="ik-legend"><b class="ik-target">●</b>IK目標 <b class="ik-ee">◇</b>IK解の終点</span><span data-id="ee-error"></span></div>
  <div class="leg" data-id="observation">点群待ち</div>
  <div class="leg" data-id="model-status" role="status" hidden></div>
  <details class="object-coords" data-id="coordinates" hidden><summary data-id="object-summary"></summary><div data-id="object-rows"></div></details><div class="leg" data-id="origin">座標を待っています</div></section>
  <div class="rail"><section class="history"><div class="bar"><h2>スキル呼び出し <small data-id="total"></small></h2>
  <label><input type="checkbox" data-id="children"> 子スキル・詳細</label></div>
  <ol data-id="list" aria-label="スキル呼び出し履歴（最新順）"></ol><p class="empty" data-id="empty">呼び出しを待っています</p></section>
  <section class="control"><div class="state"><h2>推論操作</h2><span class="pill" data-id="state">待機中</span>
  <label class="font-size">文字サイズ<select data-id="font-size"></select></label></div>
  <div class="task-settings"><label>タスク<select data-id="task"></select></label>
  <label data-id="refinement-row" hidden>把持方式<select data-id="refinement"></select></label></div>
  <p class="note" data-id="active-task" hidden></p>
  <div class="actions"><button data-act="home">開始姿勢へ移動</button><button class="primary" data-act="start">選んだ所作を開始</button>
  <button class="stop" data-act="stop">推論停止</button></div><p class="note" role="status" data-id="note"></p><p class="alert" role="alert" data-id="alert"></p>
  <div class="row"><button data-id="mcap" disabled>● MCAP録画開始</button>
  <span class="note" role="status" data-id="mcap-status" style="overflow-wrap:anywhere;min-width:0"></span></div>
  <div data-id="teaching-actions"></div>
  <details data-id="motion-check" hidden></details>
  <details class="grasp-settings" data-id="grasp-settings" hidden><summary>所作ごとの把持方式</summary><div data-id="action-refinement"></div></details>
  <div data-id="diagnosis" hidden><h3>Qwenの動作診断</h3><p data-id="motion-evidence"></p><p data-id="cause"></p><p data-id="uncertainty"></p>
  <label>手動で試す動作 <select data-id="choice"></select></label><p data-id="why"></p>
  <button data-act="recover">選んだ関節動作を試す</button><button data-act="diagnose" hidden>診断をやり直す</button></div>
  <details class="other-settings">
    <summary>その他設定<span class="alert" data-id="call-badge" hidden> ・要確認</span></summary>
    <label><input data-id="auto-recovery" type="checkbox"> Qwenで微調整・自動復旧</label>
    <label><input data-id="voice-enabled" type="checkbox"> 復旧・呼び出し音声</label> <small>VOICEVOX:ずんだもん</small>
    <button class="small" data-id="test-call">呼び出し音声を試す</button>
    <span role="status" data-id="call-status"></span>
    <p role="alert" data-id="operator-call" hidden></p>
  </details>
  </section></div></div>`;
const recording = `<main class="record"><div class="recbody"><div class="rectop"><div><h2>教示データ録画</h2>
  <p class="note" data-id="source"></p></div><div class="clock" data-id="duration">00:00</div></div>
  <div class="state"><p class="task">通しのお点前</p><span class="pill" data-id="state">待機中</span></div>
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

function panel(ctx: PanelExtensionContext, record: boolean, exhibit = false) {
  const name = exhibit ? "展示会" : record ? "録画" : "推論";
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
    '</h1><span class="mode"><i class="dot"></i><span data-id="mode">接続待ち</span></span>' +
    '<details class="device-menu" data-id="device-menu"><summary data-id="device-summary" aria-live="polite">機器診断待ち</summary>' +
    '<div class="device-pop"><div class="device-bar"><label><input data-id="device-voice" type="checkbox"> 機器異常の音声通知</label>' +
    '<button class="small" data-id="device-test">音声テスト</button><span data-id="device-audio"></span></div>' +
    '<div class="device-alert" role="alert" data-id="device-alert"></div></div></details></header>' +
    (record ? recording : inference) +
    "</div>";
  const get = <T extends HTMLElement = HTMLElement>(id: string) =>
    root.querySelector<T>('[data-id="' + id + '"]')!;
  const set = (id: string, text: string) => {
    const el = get(id);
    if (el.textContent !== text) el.textContent = text;
  };
  const camera = exhibit ? exhibition(root) : undefined;
  const actions = Array.from(root.querySelectorAll<HTMLButtonElement>("button[data-act]"));
  const settings = ctx.initialState as TaskSettings | undefined;
  const deviceVoice = get<HTMLInputElement>("device-voice");
  deviceVoice.checked = settings?.deviceVoiceEnabled ?? true;
  let saveDevice = () => ctx.saveState({ ...settings, deviceVoiceEnabled: deviceVoice.checked });
  let voiceEnabled = settings?.voiceEnabled ?? true;
  let playingSource: AudioBufferSourceNode | undefined;
  let speaking = false;
  const recoverySources = new Set<AudioBufferSourceNode>();
  let recoveryEnd = 0;
  function stopRecovery() {
    for (const source of recoverySources) source.stop();
    recoverySources.clear();
    recoveryEnd = 0;
    if (speaking) window.speechSynthesis?.cancel();
  }
  const heard = new Set<string>();
  let noticeRun: string | undefined;
  let preferredTask = settings?.taskId ?? "sadocompletev2.8";
  const taskRefinement = { ...settings?.taskRefinement };
  const actionRefinement = { ...settings?.actionRefinement };
  let picker: TeachingActions | undefined;
  let status: Status | undefined,
    scene: RobotScene | undefined,
    calls: Call[] = [],
    busy = false,
    lastBeat = 0,
    playback = false,
    wasFresh = false;
  let rootCalls = new Map<number, Call>();
  let listKey = "",
    sceneKey = "",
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
  const currentTask = () => status?.tasks?.find(t => t.id === (record ? ceremonyTask : preferredTask))
    ?? (!record ? status?.tasks?.find(t => t.id === ceremonyTask) ?? status?.tasks?.[0] : undefined);
  function refinementOf(task: OperatorTask) {
    const saved = taskRefinement[task.id];
    if (saved && task.refinement_modes?.includes(saved)) return saved;
    if (task.id === "sadocomplete-kettle-pick" && task.refinement_modes?.includes("ik")) return "ik";
    return task.refinement_modes?.[0];
  }

  function actionMode(task: OperatorTask, id: number): RefinementMode | "" {
    if (!task.refinement_action_ids?.includes(id)) return "";
    const saved = actionRefinement[task.id]?.[id];
    if (saved !== undefined) return saved && task.refinement_modes?.includes(saved) ? saved : "";
    const configured = task.default_action_modes?.[id];
    if (configured) return configured;
    if (task.selectable_dp3) return "";
    const action = task.actions?.find(item => item.id === id);
    return action && /(?:茶巾|茶筅|やかん)を掴む$/.test(action.name) && task.refinement_modes?.includes("ik") ? "ik" : "";
  }
  function subscribe() {
    const topics = record ? ["status"] : ["status", "skills", "scene", "perception", "objects"];
    if (!record && (layers.cloud || camera)) topics.push("cloud");
    const subscriptions = topics.map(n => ({ topic: TOPIC + n }));
    if (camera) subscriptions.push({ topic: rgbTopic });
    ctx.subscribe(subscriptions);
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
      ctx.saveState({ ...(ctx.initialState as object), layers, fontSizePercent: Number(fontSize.value),
        selectedActionIds: savedIds, taskId: preferredTask, voiceEnabled, deviceVoiceEnabled: deviceVoice.checked,
        taskRefinement: { ...taskRefinement }, actionRefinement: { ...actionRefinement } });
    saveDevice = saveDisplay;
    const voice = get<HTMLInputElement>("voice-enabled");
    voice.checked = voiceEnabled;
    get<HTMLButtonElement>("test-call").disabled = !voiceEnabled;
    voice.onchange = () => {
      voiceEnabled = voice.checked;
      get<HTMLButtonElement>("test-call").disabled = !voiceEnabled;
      if (!voiceEnabled) {
        stopRecovery();
        playingSource?.stop();
      }
      saveDisplay();
    };
    let savedIds = settings?.selectedActionIds;
    picker = new TeachingActions(get("teaching-actions"), savedIds, ids => {
      savedIds = ids;
      saveDisplay();
      drawStatus();
    });
    fontSize.onchange = () => {
      applyFontSize();
      saveDisplay();
    };
    applyFontSize();

    get<HTMLSelectElement>("task").onchange = (event) => {
      preferredTask = (event.currentTarget as HTMLSelectElement).value;
      saveDisplay();
      drawStatus();
    };
    get<HTMLSelectElement>("refinement").onchange = (event) => {
      const task = currentTask();
      const mode = (event.currentTarget as HTMLSelectElement).value as RefinementMode;
      if (!task?.refinement_modes?.includes(mode)) return;
      taskRefinement[task.id] = mode;
      saveDisplay();
      drawStatus();
    };
    get("action-refinement").onchange = (event) => {
      const task = currentTask();
      const select = event.target as HTMLSelectElement;
      const id = select.dataset.actionId;
      if (!task || id === undefined) return;
      const modes = { ...actionRefinement[task.id] };
      modes[id] = select.value as RefinementMode | "";
      actionRefinement[task.id] = modes;
      saveDisplay();
    };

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
    const parents = calls.filter((call) => !call.parent && call.module !== "qwen-model");
    rootCalls = new Map(parents.map((call) => [call.step, call]));
    const { total, visible } = callHistory(calls, children);
    const corrections = new Map(status?.recognition_log
      ?.filter(e => e.phase === "dp3" && e.run_id === status?.run?.run_id)
      .map(e => [e.step, e.event]));
    const recent = visible.map((call) => ({
      correction: call.parent || call.skill !== "replay-taught-section" || !corrections.has(call.step) ? "" :
        corrections.get(call.step) === "dp3_started" && status?.run?.state === "running" &&
        status.run.step === call.step && call.state === "running" ? "AI補正中" : "AI補正終了",
      call, label: callTitle(call, rootCalls.get(call.step - 1), status?.run?.task),
    }));
    const signature = JSON.stringify([children, total, recent]);
    if (signature === listKey) return;
    listKey = signature;
    const ol = get("list"),
      previousTop = ol.scrollTop,
      previousHeight = ol.scrollHeight;
    const frag = document.createDocumentFragment();
    for (const { call, label, correction } of recent) {
      const row = document.createElement("li"),
        t = document.createElement("time"),
        detail = document.createElement("div");
      const title = document.createElement("b"),
        meta = document.createElement("small"),
        flag = document.createElement("em");
      row.className = "step " + (call.parent ? "sub " : "") + call.state;
      t.textContent = call.background && call.started_at_ms !== undefined
        ? new Date(call.started_at_ms).toLocaleTimeString("ja-JP", { hour12: false })
        : "+" + call.at.toFixed(1) + "s";
      const stepNumber = !call.parent && call.step > 0 && call.module !== "qwen-model"
        ? String(call.step).padStart(2, "0") + "　" : "";
      const phase = label.match(/（[^（）]+）$/u)?.[0];
      title.textContent = stepNumber + (phase ? label.slice(0, -phase.length) : label);
      if (phase) {
        const suffix = document.createElement("span");
        suffix.textContent = phase;
        title.append(suffix);
      }
      const path = label === call.skill ? call.module : call.module + " / " + call.skill;
      meta.textContent = [
        correction,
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
    get("empty").hidden = !!total;
    const count = total > recent.length ? `表示${recent.length}件 / 全${total}件` : `${total}件`;
    set("total", total ? count : "");
  }
  function drawTaskControls(task: OperatorTask | undefined, locked: boolean, active: boolean) {
    const tasks = status?.tasks ?? [];
    const taskSelect = get<HTMLSelectElement>("task");
    const taskKey = JSON.stringify(tasks.map(t => [t.id, t.name]));
    if (taskSelect.dataset.key !== taskKey) {
      taskSelect.dataset.key = taskKey;
      taskSelect.replaceChildren(...(tasks.length ? tasks.map(t => new Option(t.name, t.id)) : [new Option("接続待ち", "")]));
    }
    taskSelect.value = task?.id ?? "";
    taskSelect.disabled = locked || !tasks.length;

    const modeSelect = get<HTMLSelectElement>("refinement");
    const modes = task?.refinement_modes ?? [];
    const modeKey = modes.join(",");
    if (modeSelect.dataset.key !== modeKey) {
      modeSelect.dataset.key = modeKey;
      modeSelect.replaceChildren(...modes.map(mode => new Option(refinementLabels[mode], mode)));
    }
    modeSelect.value = (task && refinementOf(task)) ?? "";
    modeSelect.disabled = locked || modes.length < 2;
    get("refinement-row").hidden = !modes.length;

    const grasps = task?.actions?.filter(a => task.refinement_action_ids?.includes(a.id)) ?? [];
    const graspSelects = get("action-refinement");
    const graspKey = JSON.stringify([task?.id, grasps, modes]);
    if (graspSelects.dataset.key !== graspKey) {
      graspSelects.dataset.key = graspKey;
      graspSelects.replaceChildren(...grasps.map(action => {
        const label = document.createElement("label"), select = document.createElement("select");
        select.dataset.actionId = String(action.id);
        select.replaceChildren(new Option("タスク設定に従う", ""), ...modes.map(mode => new Option(refinementLabels[mode], mode)));
        label.append(action.name, select);
        return label;
      }));
    }
    for (const select of graspSelects.querySelectorAll("select")) {
      select.value = task ? actionMode(task, Number(select.dataset.actionId)) : "";
      select.disabled = locked;
    }
    get("grasp-settings").hidden = !grasps.length;

    const run = status?.run;
    const runningTask = active && tasks.find(t => t.id === run?.task);
    const mode = run?.refinement_mode;
    const runningGrasps = runningTask ? runningTask.refinement_action_ids ?? [] : [];
    const selectedGrasps = runningGrasps.filter(id => !run?.selected_action_ids || run.selected_action_ids.includes(id));
    const modesInUse = mode ? new Set(runningGrasps.length
      ? selectedGrasps.map(id => run?.action_refinement_modes?.[id] ?? mode)
      : [mode]) : new Set<RefinementMode>();
    const detail = [...modesInUse].map(value => refinementLabels[value]).join("・");
    get("active-task").hidden = !runningTask || (!detail && runningTask.id === task?.id);
    set("active-task", runningTask ? [runningTask.name, detail].filter(Boolean).join(" ／ ") : "");
  }
  let spokenRun: string | undefined;
  let audioContext: AudioContext | undefined;
  let callBuffer: AudioBuffer | undefined;
  let soundBlocked = false;
  let playingCall = false;
  function soundContext() {
    return audioContext ??= new AudioContext();
  }
  function unlockSound() {
    const audio = soundContext();
    if (audio.state !== "running") void audio.resume().then(() => { soundBlocked = false; }).catch(() => {});
  }
  root.addEventListener("click", unlockSound, true);
  const deviceEvents = new DeviceVoice();
  const clips: Record<string, number[]> = speechIndex;
  let deviceSources: AudioBufferSourceNode[] = [];
  let speakingKey = "";
  let deviceSpeechActive: SpeechSynthesisUtterance | undefined;
  function stopDeviceSpeech() {
    if (!deviceSpeechActive) return;
    deviceSpeechActive = undefined;
    window.speechSynthesis.cancel();
  }
  const menu = get<HTMLDetailsElement>("device-menu");
  root.addEventListener("pointerdown", event => {
    if (!event.composedPath().includes(menu)) menu.open = false;
  });
  root.addEventListener("keydown", event => {
    if (event instanceof KeyboardEvent && event.key === "Escape") menu.open = false;
  });
  let deviceFailed = false;
  let testingDevice = false;
  const testDevice = get<HTMLButtonElement>("device-test");
  testDevice.onclick = () => { testingDevice = true; drawStatus(); };
  deviceVoice.onchange = () => {
    saveDevice();
    testingDevice = false;
    deviceFailed = false;
    drawStatus();
  };
  function drawDevices(live: boolean) {
    const devices = live ? status?.power?.devices : undefined;
    const {text, keys} = deviceAlert(devices);
    const summary = !live && status?.mode === "recorded" ? "記録再生" : deviceSummary(devices);
    set("device-summary", summary);
    menu.classList.toggle("fault", keys.length > 0);
    menu.classList.toggle("ok", !!devices?.fresh && !keys.length);
    set("device-alert", text || "機器異常なし");
    testDevice.disabled = !deviceVoice.checked;
    const visible = host.getClientRects().length > 0;
    if (!visible || !deviceVoice.checked || (speakingKey && !keys.includes(speakingKey))) {
      stopDeviceSpeech();
      for (const source of deviceSources) source.stop();
      deviceSources = [];
      speakingKey = "";
      testingDevice = false;
    }
    deviceEvents.next(deviceVoice.checked ? keys : [], false);
    if (!visible || !deviceVoice.checked || (!keys.length && !testingDevice)) {
      set("device-audio", "");
      return;
    }
    const audio = soundContext();
    set("device-audio", deviceFailed ? "音声を再生できません" :
      audio.state !== "running" ? "パネルをクリックして音声を有効化" : "");
    if (audio.state !== "running" || deviceFailed) return;
    if (deviceSources.length || deviceSpeechActive) return;
    const key = testingDevice ? "test" : deviceEvents.next(keys, true);
    if (!key) return;
    speakingKey = testingDevice ? "" : key;
    const { words, message } = testingDevice
      ? { words: ["test","right_thumb_mpa","過負荷"], message: undefined }
      : deviceSpeech(key, clips);
    if (message && window.speechSynthesis && typeof SpeechSynthesisUtterance !== "undefined") {
      const label = devices?.faults.find(row => row.joint === key.slice(0, key.indexOf("/")))?.label;
      const speech = new SpeechSynthesisUtterance([label, message].filter(Boolean).join("、"));
      speech.lang = "ja-JP";
      deviceSpeechActive = speech;
      speech.onend = speech.onerror = () => {
        if (deviceSpeechActive !== speech) return;
        deviceSpeechActive = undefined;
        speakingKey = "";
      };
      window.speechSynthesis.speak(speech);
      return;
    }
    let buffers: AudioBuffer[];
    try {
      buffers = words.map(word => voiceClip(audio, deviceUrl, clips[word]));
    } catch {
      deviceFailed = true;
      testingDevice = false;
      return;
    }
    let when = audio.currentTime;
    for (const buffer of buffers) {
      const source = audio.createBufferSource();
      source.buffer = buffer;
      source.connect(audio.destination);
      deviceSources.push(source);
      source.onended = () => {
        if (!deviceSources.includes(source)) return;
        deviceSources = deviceSources.filter(item => item !== source);
        if (!deviceSources.length) { speakingKey = ""; testingDevice = false; }
      };
      source.start(when);
      when += buffer.duration + .08;
    }
  }
  let voltageBuffer: AudioBuffer | undefined;
  let voltageSource: AudioBufferSourceNode | undefined;
  function voltageWarning(fresh: boolean): string {
    const volts = status?.power?.minimum?.arms?.voltage_v;
    if (!fresh || status?.mode !== "live" || !status.power?.arm_audio_low ||
        volts == null || !(volts > 0 && volts < 33)) {
      voltageSource?.stop();
      voltageSource = undefined;
      nextVoltageWarning = 0;
      return "";
    }
    const label = "電圧低下 " + volts.toFixed(1) + " V";
    if (!host.getClientRects().length || Date.now() < nextVoltageWarning) return label;
    const audio = soundContext();
    if (audio.state !== "running") return label + "（クリックで音声有効）";
    try {
      voltageBuffer ??= voiceClip(audio, voltageUrl);
    } catch {
      return label + "（音声を再生できません）";
    }
    const source = audio.createBufferSource();
    source.buffer = voltageBuffer;
    source.connect(audio.destination);
    source.start();
    voltageSource = source;
    nextVoltageWarning = Date.now() + 10000;
    return label;
  }

  function playRecovery(message: string) {
    const distance = /^クウェンが補正できると判断しました。指を開いたまま、深度で測った把持点へ(\d+)ミリ動かします。$/.exec(message);
    const keys = distance ? ["correction", distance[1]] : [message];
    if (keys.every(key => Array.isArray(clips[key]))) {
      try {
        const audio = soundContext();
        if (audio.state === "running") {
          const buffers = keys.map(key => voiceClip(audio, deviceUrl, clips[key]));
          recoveryEnd = Math.max(recoveryEnd, audio.currentTime);
          for (const buffer of buffers) {
            const source = audio.createBufferSource();
            source.buffer = buffer;
            source.connect(audio.destination);
            source.onended = () => recoverySources.delete(source);
            source.start(recoveryEnd);
            recoverySources.add(source);
            recoveryEnd += buffer.duration;
          }
          return;
        }
      } catch { /* Keep the system voice available if decoding fails. */ }
    }
    if (closed || !voiceEnabled || !window.speechSynthesis) return;
    const speech = new SpeechSynthesisUtterance(message);
    speech.lang = "ja-JP";
    speaking = true;
    speech.onend = speech.onerror = () => { speaking = window.speechSynthesis.pending; };
    window.speechSynthesis.speak(speech);
  }

  async function playCall(runId?: string) {
    if (playingCall || !voiceEnabled) return;
    playingCall = true;
    try {
      const audio = soundContext();
      if (audio.state !== "running") {
        if (!navigator.userActivation?.isActive) throw Error("gesture required");
        await audio.resume();
      }
      const buffer = callBuffer ??= voiceClip(audio, operatorCallUrl);
      if (closed || !voiceEnabled) return;
      const source = audio.createBufferSource();
      source.buffer = buffer;
      source.connect(audio.destination);
      playingSource = source;
      source.onended = () => { if (playingSource === source) playingSource = undefined; };
      source.start();
      spokenRun = runId ?? spokenRun;
      soundBlocked = false;
      set("call-status", "呼び出し音声を再生しました");
    } catch {
      callBuffer = undefined;
      soundBlocked = true;
      if (!closed) set("call-status", "音声を再生できません。「呼び出し音声を試す」を押してください");
    } finally {
      playingCall = false;
    }
  }
  let settingPending = false;
  let captureBusy = false, captureError = "";
  if (!record) {
    get("mcap").onclick = async () => {
      const rec = status?.recording;
      if (!rec || !ctx.callService || captureBusy) return;
      const stop = rec.state === "recording";
      captureBusy = true;
      captureError = "";
      drawStatus();
      try {
        const result = await ctx.callService(stop ? "/kata/teaching/stop" : "/kata/teaching/start",
          stop ? { run_id: rec.run_id } : { task: currentTask()?.id, request_id: newId() }) as {ok: boolean};
        if (!result?.ok) throw Error("録画操作の受付に失敗しました");
      } catch (err) {
        captureError = String(err);
      } finally {
        captureBusy = false;
        if (!closed) drawStatus();
      }
    };
    const toggle = get<HTMLInputElement>("auto-recovery");
    get("test-call").onclick = () => void playCall(status?.run?.operator_call ? status.run.run_id : undefined);
    toggle.onchange = async () => {
      settingPending = true;
      toggle.disabled = true;
      try {
        await ctx.callService!("/kata/inference/auto-recovery", {enabled: toggle.checked});
      } catch (err) {
        set("alert", String(err));
      } finally {
        settingPending = false;
        drawStatus();
      }
    };
  }
  function drawStatus() {
    const fresh = (playback || Date.now() - lastBeat < 3300) && !!status?.online;
    if (!record && wasFresh && !fresh) resetInference();
    wasFresh = fresh;
    const control = !playback && fresh && typeof ctx.callService === "function";
    const app = root.querySelector(".app")!;
    app.classList.toggle("online", fresh);
    app.classList.toggle("live", fresh && status?.mode === "live");
    drawDevices(fresh && status?.mode === "live");
    set("mode", playback ? "MCAP再生" : voltageWarning(fresh) || (fresh ? (status?.mode === "live" ? "実機接続" : "記録データ・ドライラン") : "接続待ち"));
    const session = record ? status?.recording : status?.run,
      state = session?.state ?? "idle";
    const active = (record ? ["recording", "saving"] : ["running", "stopping"]).includes(state);
    const task = currentTask();
    if (!record) {
      const rec = status?.recording;
      const button = get<HTMLButtonElement>("mcap");
      const running = rec?.state === "recording";
      button.disabled = !control || !rec || captureBusy || rec.state === "saving" ||
        (!running && (!task || status?.mode !== "live"));
      button.classList.toggle("stop", running);
      button.textContent = running ? "■ 録画停止・保存" : "● MCAP録画開始";
      set("mcap-status", captureError || (captureBusy ? "処理中…" : !fresh ? "接続待ち" :
        running ? `録画中 ${Math.floor(rec.elapsed_s ?? 0)}秒 ・ 関節 ${rec.counts?.["/joint_states"] ?? 0}件 ・ 診断 ${rec.counts?.["/diagnostics"] ?? 0}件 ・ 認識 ${rec.counts?.["/kata/recognition"] ?? 0}件` :
        rec?.state === "saving" ? "保存中…" : rec?.state === "saved" ? "保存済み runs/" + rec.file :
        rec?.message || (status?.mode === "live" ? "映像・関節実測・認識結果" : "実機接続時に録画できます")));
    }
    if (pending && session?.run_id === pending.id) pending = undefined;
    if (waiting && (session?.run_id === waiting || (fresh && Date.now() - waitingAt > 3500))) waiting = "";
    set("state", states[state] ?? state);
    const options = task?.actions ?? [];
    const runningIds = active && session && session.task === task?.id && session.action !== "recover"
      ? session.selected_action_ids ?? options.map(a => a.id) : active ? [] : undefined;
    const locked = !control || active || busy || !!waiting;
    if (!record) {
      const toggle = get<HTMLInputElement>("auto-recovery");
      toggle.disabled = !control || settingPending;
      if (!settingPending) toggle.checked = !!status?.auto_recovery;
      const call = fresh && status?.auto_recovery && status.run?.operator_call;
      get("call-badge").hidden = !call;
      get("operator-call").hidden = !call;
      set("operator-call", call || "");
      if (fresh && status?.run) {
        if (noticeRun !== status.run.run_id) {
          heard.clear();
          noticeRun = status.run.run_id;
        }
        for (const notice of status.run.recovery_notices ?? []) {
          if (heard.has(notice.id)) continue;
          heard.add(notice.id);
          if (Date.now() - notice.time_ms > 15000) continue;
          set("call-status", notice.message);
          if (voiceEnabled) void playRecovery(notice.message);
        }
      }
      if (call && !voiceEnabled) spokenRun = status?.run?.run_id;
      if (call && voiceEnabled && !soundBlocked && spokenRun !== status?.run?.run_id) void playCall(status?.run?.run_id);
      drawTaskControls(task, locked, active);
      renderMotionCheck(get("motion-check"), status?.run);
      get("teaching-actions").hidden = !options.length;
      picker?.prepareRetry(task?.id, status?.run, options);
      if (options.length) picker?.render(options, locked, runningIds);
      const start = actions.find(b => b.dataset.act === "start")!;
      start.textContent = picker?.retryLabel || (options.length ? "選んだ所作を開始" : "タスクを開始");
    }
    for (const b of actions)
      b.disabled =
        !control ||
        busy ||
        (b.dataset.act === "stop"
          ? !active || ["saving", "stopping"].includes(state)
          : active || !task || (!record && !!options.length && !picker?.ids.length) || !!waiting);
    if (!record) {
      const d = status?.run?.diagnosis, choice = get<HTMLSelectElement>("choice");
      get("diagnosis").hidden = !d || state !== "error";
      const key = JSON.stringify([status?.run?.run_id, d?.options]);
      if (choice.dataset.key !== key) {
        choice.dataset.key = key;
        choice.replaceChildren(new Option("動作を選択", ""), ...(d?.options??[]).map(o=>new Option(o.label,o.id)));
      }
      set("motion-evidence",d?.observations??"");
      set("cause",d?.cause??"画像と関節角を照合中…"); set("uncertainty",d?.uncertainty??"");
      set("why",d?.options?.find(o=>o.id===choice.value)?.why??"");
      choice.onchange=drawStatus;
      const pick=actions.find(b=>b.dataset.act==="recover")!, retry=actions.find(b=>b.dataset.act==="diagnose")!;
      pick.disabled=!control||busy||!!waiting||state!=="error"||!choice.value;
      retry.hidden=d?.state!=="failed"; retry.disabled=!control||busy;
    }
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
    if (fresh && !playback && !control && (record || status?.run?.state !== "error")) note = "このデータソースは操作に対応していません";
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
        task = currentTask(),
        selected = !record && (act === "start" || act === "home") && task?.actions?.length ? picker?.ids : undefined,
        route = selected ? act + "-selected" : act;
      const mode = !record && act === "start" && task ? refinementOf(task) : undefined;
      const overrides: Record<string, RefinementMode> = {};
      if (mode && task) for (const id of selected ?? task.refinement_action_ids ?? []) {
        const effective = actionMode(task, id);
        if (effective) overrides[id] = effective;
      }
      const refinement = mode ? {refinement_mode: mode, action_refinement_modes: overrides} : {};
      const key = act === "recover" ? [act,status?.run?.run_id,get<HTMLSelectElement>("choice").value].join("/")
          : JSON.stringify([scope, route, task?.id, selected, refinement]);
      const session = record ? status?.recording : status?.run;
      if (act !== "stop" && pending?.key !== key) pending = { key, id: newId() };
      const body =
        act === "stop" || act === "diagnose" ? { run_id: session?.run_id }
          : act === "recover" ? {run_id:session?.run_id,option_id:get<HTMLSelectElement>("choice").value,request_id:pending!.id}
          : { task: task?.id, request_id: pending!.id, ...(selected && { action_ids: selected }), ...refinement };
      busy = true;
      set("alert", "");
      drawStatus();
      try {
        const res = (await ctx.callService("/kata/" + scope + "/" + route, body)) as {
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
    get("reference-legend").hidden = get("dp-legend").hidden = get("ee-legend").hidden = true;
  }
  function resetInference() {
    calls = [];
    hasCoordinates = false;
    tracking = anchor = undefined;
    camera?.clear();
    cloudKey = observationKey = sceneKey = "";
    scene?.clear();
    scene?.showCloud();
    scene?.showObjects([]);
    get("list").scrollTop = 0;
    renderCalls();
    set("observation", "点群待ち");
    set("path-label", "軌跡待ち");
    get("reference-legend").hidden = get("dp-legend").hidden = get("ee-legend").hidden = get("coordinates").hidden = true;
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
        if (msg.topic === rgbTopic) { camera?.image(msg.message); continue; }
        // Teaching MCAP stores the live operator packets in ROS 2 String messages.
        const raw = msg.message as { data?: unknown };
        let payload = msg.message;
        if (typeof raw?.data === "string" && Object.keys(raw).length === 1) {
          try { payload = JSON.parse(raw.data); } catch { continue; }
        }
        if (msg.topic === TOPIC + "status") {
          playback = typeof raw?.data === "string";
          const next = payload as Status;
          if (!record && next.online && next.run?.run_id !== status?.run?.run_id) {
            resetInference();
          } else if (
            !record &&
            (next.run?.step !== status?.run?.step || next.run?.state !== status?.run?.state)
          ) {
            resetPath();
          }
          status = next;
          if (!record) renderCalls();
          lastBeat = Date.now();
        }
        if (msg.topic === TOPIC + "skills" && !record) {
          const data = payload as { run_id?: string; calls: Call[] };
          if (status?.run?.run_id && data.run_id !== status.run.run_id) continue;
          calls = data.calls;
          renderCalls();
        }
        if (msg.topic === TOPIC + "cloud" && !record && (layers.cloud || camera)) {
          const data = payload as CloudData;
          if (status?.run?.run_id && data.run_id !== status.run.run_id) continue;
          camera?.cloud(data);
          if (!layers.cloud) continue;
          const key = JSON.stringify([data.run_id, data.session, data.sequence, data.timestamp_ns, data.table, data.error]);
          if (key !== cloudKey) {
            cloudKey = key;
            scene?.showCloud(data.cloud);
            set(
              "observation",
              data.bowl
                ? [
                    "茶碗DP3",
                    `${data.bowl.side === "right" ? "右手" : "左手"}（橙）${data.bowl.hand_points}点`,
                    "周囲（水色）",
                    data.bowl.entering
                      ? `${data.bowl.threshold}点以上を連続 ${data.bowl.streak}/${data.bowl.required} 回`
                      : "AI補正中",
                  ].join(" · ")
                : data.cloud && data.timestamp_ns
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
          const incoming = payload as PerceptionData;
          if (status?.run?.run_id && incoming.run_id !== status.run.run_id) continue;
          if (msg.topic === TOPIC + "objects") tracking = incoming;
          else anchor = incoming;
          const packet = tracking ?? anchor!;
          const data = { ...packet, objects: packet.objects.filter(validPosition) };
          const plans = (anchor?.objects ?? []).filter(o => o.planning_position_m && data.objects.some(obj => obj.id === o.id)).map(o =>
            "ドライラン計画入力　" + o.planning_position_m!.map(n => n.toFixed(3)).join(" / "));
          const key = JSON.stringify([data.run_id, data.step, data.phase, data.timestamp_ns, data.objects, data.error, plans]);
          if (key !== observationKey) {
            observationKey = key;
            scene?.showObjects(data.objects);
            camera?.observe(data);
            const sources = { observed: "カメラ実測", hand_estimate: "手先推定", last_seen: "最終観測位置", last_estimate: "最終推定位置" };
            const lines = data.objects.map(obj => {
              const source = obj.landmark === "body_center" && obj.position_source === "observed"
                ? "把持に使うD435深度・胴体中心" : sources[obj.position_source ?? "observed"]
                  + (obj.landmark === "rim_center" ? "・縁の中心" : "");
              const stamp = obj.observed_ns || data.timestamp_ns;
              return obj.label + "（" + (recognizedPosition(obj) ? "" : "未検出・") + source + "）　" + obj.position_m.map(n => n.toFixed(3)).join(" / ")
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
          const data = payload as SceneData & { fault?: string };
          if (status?.run?.run_id && data.run_id !== status.run.run_id) continue;
          if (status?.run && data.step !== status.run.step && !data.fault) continue;
          if (data.fault) {
            scene?.clear();
            sceneKey = "";
            get("reference-legend").hidden = get("dp-legend").hidden = get("ee-legend").hidden = true;
            set("path-label", "軌跡待ち");
            set("origin", "軌跡の読み込みエラー　" + data.fault);
            continue;
          }
          const key = JSON.stringify([data.run_id, data.measured, data.table, data.plan, data.prediction,
                                      data.targets, data.measured_ee, data.ik_command]);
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
            const ik = data.ik_command;
            get("ee-legend").hidden = !data.targets?.length;
            get("measured-legend").hidden = !data.measured_ee?.length;
            get("ik-legend").hidden = !ik;
            const errors = ik ? [(ik.side === "right" ? "右" : "左") + "手 IK誤差 " +
              (1000 * ik.position_error_m).toFixed(2) + " mm" + (ik.source === "log_replay" ? "（ログ再計算）" : "")] : [];
            if (ik?.tracking_tolerance_m) errors.push("IK終点の追従許容 半径 " + (1000 * ik.tracking_tolerance_m) + " mm");
            for (const side of [0, 1] as const) {
              const sent = data.targets?.[side], measured = data.measured_ee?.[side];
              if (!sent || !measured) continue;
              const mm = 1000 * Math.hypot(sent[0] - measured[0], sent[1] - measured[1], sent[2] - measured[2]);
              errors.push((side === 0 ? "右" : "左") + "手 指令－実測 " + mm.toFixed(1) + " mm");
            }
            set("ee-error", errors.join("　·　"));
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
    stopDeviceSpeech();
    window.clearInterval(timer);
    root.removeEventListener("click", unlockSound, true);
    stopRecovery();
    void audioContext?.close();
    camera?.clear();
    scene?.dispose();
    host.remove();
  };
}

export function activate(ctx: ExtensionContext) {
  ctx.registerPanel({ name: "KATA 展示会", initPanel: context => panel(context, false, true) });
  ctx.registerPanel({ name: "KATA 設置モード", initPanel: placementPanel });
  ctx.registerPanel({
    name: "KATA 推論",
    initPanel: (context) => panel(context, false),
  });
  ctx.registerPanel({
    name: "KATA 録画",
    initPanel: (context) => panel(context, true),
  });
}
