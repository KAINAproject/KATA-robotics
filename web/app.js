import { ceremonyTask, TeachingActions } from "./teaching-actions.js";
import { renderMotionCheck, runFailureText } from "./motion-check.js";

const byId = id => document.getElementById(id);
const labels = {
  idle: "待機中",
  running: "実行中",
  stopping: "停止中",
  stopped: "停止しました",
  complete: "完了",
  interrupted: "中断",
  error: "エラー"
};
const recordingLabels = {
  idle: "待機中",
  recording: "録画中",
  saving: "保存中",
  saved: "保存済み",
  interrupted: "中断",
  error: "録画エラー"
};

let status;
let busy = false;
let lastError = "";
let sequence = 0;
let recording;
let recordingBusy = false;
let recordingOffline = false;
let recordingError = "";
let recordingSequence = 0;
let preferredTask;
const versionOrder = new Intl.Collator("en", {numeric: true});

function latestCeremony(tasks) {
  let latest;
  let version = "";
  for (const task of tasks) {
    const match = /^sadocompletev(\d+(?:\.\d+)*)(?:-|$)/.exec(task.id);
    if (!match) continue;
    const order = versionOrder.compare(match[1], version);
    // Prefer the base release over variants with the same version.
    if (order > 0 || (order === 0 && task.id === "sadocompletev" + match[1])) {
      latest = task;
      version = match[1];
    }
  }
  return latest;
}
const taskPicker = byId("ceremony-task");
const graspLabels = { replay: "教示再生", ai: "AI補正あり", ik: "IKのみ" };
const graspKey = "kata.graspModes";
let graspSettings = {};
try { graspSettings = JSON.parse(localStorage.getItem(graspKey)) || {}; } catch { /* Storage is optional. */ }

function renderGrasps(task, locked, run) {
  const modes = task?.refinement_modes ?? [];
  const ids = task?.refinement_action_ids ?? [];
  byId("grasp-controls").hidden = !ids.length;
  if (!ids.length) return;
  const select = byId("grasp-mode"), rows = byId("grasp-overrides");
  const key = JSON.stringify([task.id, modes, ids, task.dp3_actions, task.vs12_actions]);
  if (rows.dataset.key !== key) {
    rows.dataset.key = key;
    const options = id => modes.map(m => {
      let label = graspLabels[m];
      if (m === "ai" && task.vs12_actions?.length) {
        if (id === undefined) label = "AI補正あり（4道具はIK ＋ 12次元VS）";
        else if (task.vs12_actions.includes(id)) label = "IK ＋ 12次元VS";
      }
      return new Option(label, m);
    });
    select.replaceChildren(...options());
    rows.replaceChildren(...task.actions.filter(a => ids.includes(a.id)).map(a => {
      const label = document.createElement("label"), choice = document.createElement("select");
      choice.dataset.id = String(a.id);
      choice.replaceChildren(new Option("全体設定に従う", ""), ...options(a.id));
      label.append(String(a.id).padStart(2, "0") + "　" + a.name, choice);
      return label;
    }));
  }
  const saved = graspSettings[task.id] ?? {};
  select.value = run?.refinement_mode ?? (modes.includes(saved.mode) ? saved.mode : modes[0]);
  select.disabled = locked;
  for (const choice of rows.querySelectorAll("select")) {
    const id = choice.dataset.id;
    if (!task.selectable_dp3 && task.dp3_actions?.includes(Number(id))) {
      choice.replaceChildren(new Option("手を検出後 DP3 ＋ IK", "ik"));
      choice.disabled = true;
      continue;
    }
    const value = (run ? run.action_refinement_modes : saved.actions)?.[id] ?? task.default_action_modes?.[id];
    choice.value = modes.includes(value) ? value : "";
    choice.disabled = locked || !picker.ids.includes(Number(id));
  }
}

byId("grasp-controls").onchange = event => {
  const saved = graspSettings[taskPicker.value] ??= {};
  if (event.target.id === "grasp-mode") saved.mode = event.target.value;
  else (saved.actions ??= {})[event.target.dataset.id] = event.target.value;
  try { localStorage.setItem(graspKey, JSON.stringify(graspSettings)); } catch { /* Storage is optional. */ }
};

const selectionKey = "kata.sadocomplete.selectedActions";
function savedActions() {
  try { return JSON.parse(localStorage.getItem(selectionKey)); } catch { return null; }
}
const picker = new TeachingActions(byId("teaching-actions"), savedActions(), ids => {
  try { localStorage.setItem(selectionKey, JSON.stringify(ids)); } catch { /* Storage is optional. */ }
  updateControls();
});

function ceremony() {
  return status?.tasks.find(task => task.id === ceremonyTask);
}

function renderRecording() {
  const state = recording?.state;
  const active = state === "recording" || state === "saving";
  byId("recording-start").disabled = !ceremony() || !recording || active || recordingBusy;
  byId("recording-stop").disabled = state !== "recording" || !recording.run_id || recordingBusy;

  const stateElement = byId("recording-state");
  const label = recordingLabels[state] || (recordingOffline ? "未接続" : "接続中");
  if (stateElement.textContent !== label) stateElement.textContent = label;
  const elapsed = byId("recording-elapsed");
  elapsed.hidden = !Number.isFinite(recording?.elapsed_s);
  if (!elapsed.hidden) {
    const seconds = Math.floor(recording.elapsed_s);
    elapsed.textContent = String(Math.floor(seconds / 60)).padStart(2, "0") + ":" +
      String(seconds % 60).padStart(2, "0");
  }
  const detail = byId("recording-detail");
  const joints = recording?.counts?.["/joint_states"];
  detail.textContent = state === "saved" && recording.file ? "保存先 runs/" + recording.file :
    active && Number.isFinite(joints) ? "関節実測 " + joints.toLocaleString("ja-JP") + " 件" : "";
  detail.hidden = !detail.textContent;

  const error = byId("recording-error");
  const message = recordingError || (recordingOffline ? "録画サービスと通信できません" : recording?.message || "");
  if (error.textContent !== message) error.textContent = message;
  error.hidden = !message;
}

const recoveryToggle = byId("auto-recovery");
let recoveryPending = false;

function renderRecovery() {
  const available = typeof status?.auto_recovery === "boolean";
  recoveryToggle.disabled = recoveryPending || !available || status.mode !== "live";
  recoveryToggle.indeterminate = !available;
  if (!recoveryPending) recoveryToggle.checked = available && status.auto_recovery;
  const label = recoveryPending ? "変更中" : !available ? "未接続" :
    status.mode !== "live" ? "実機のみ" : status.auto_recovery ? "オン" : "オフ";
  const messages = {
    "recovery-state": label,
    "recovery-notice": status?.run.recovery_notices?.at(-1)?.message,
    "operator-call": status?.auto_recovery && status.run.operator_call,
  };
  for (const [id, message] of Object.entries(messages)) {
    const element = byId(id);
    if (element.textContent !== (message || "")) element.textContent = message || "";
    element.hidden = !message;
  }
}

recoveryToggle.onchange = async () => {
  if (recoveryToggle.disabled) return;
  recoveryPending = true;
  const error = byId("recovery-error");
  error.hidden = true;
  renderRecovery();
  try {
    await sendCommand("auto-recovery", {enabled: recoveryToggle.checked});
  } catch (exc) {
    error.textContent = "自動復旧の設定を確認してください。" + exc.message;
    error.hidden = false;
  } finally {
    await refresh();
    recoveryPending = false;
    renderRecovery();
  }
};

function renderDiagnosis() {
  const run = status?.run, d = run?.diagnosis, choice = byId("choice");
  byId("diagnosis").hidden = !d || run.state !== "error";
  if (!d) return;
  byId("motion-evidence").textContent = d.observations || "";
  byId("cause").textContent = d.cause || "画像と関節角を照合中…";
  byId("uncertainty").textContent = d.uncertainty || "";
  const key = JSON.stringify([run.run_id,d.options]);
  if (choice.dataset.key !== key) {
    choice.dataset.key = key;
    choice.replaceChildren(new Option("動作を選択", ""), ...(d.options??[]).map(o => new Option(o.label,o.id)));
  }
  byId("why").textContent = d.options?.find(o => o.id === choice.value)?.why || "";
  choice.disabled = busy || !d.options?.length;
  byId("recover").disabled = busy || !choice.value;
  byId("diagnose").hidden = d.state !== "failed";
}

function updateControls() {
  const active = ["running", "stopping"].includes(status?.run.state);
  const disableStart = !status || active || busy;
  const run = status?.run;
  const tasks = status?.tasks.filter(task => task.actions?.length) ?? [];
  const taskKey = JSON.stringify(tasks.map(task => [task.id, task.name]));
  if (taskPicker.dataset.key !== taskKey) {
    taskPicker.dataset.key = taskKey;
    taskPicker.replaceChildren(...tasks.map(task => new Option(task.name, task.id)));
  }
  const task = tasks.find(task => task.id === (active ? run.task : preferredTask))
    ?? latestCeremony(tasks) ?? ceremony() ?? tasks[0];
  taskPicker.value = task?.id ?? "";
  taskPicker.disabled = disableStart || tasks.length < 2;
  const options = task?.actions ?? [];
  const runningIds = active && run.task === task?.id && run.action !== "recover"
    ? run.selected_action_ids ?? options.map(a => a.id) : active ? [] : undefined;
  picker.prepareRetry(task?.id, run, options);
  byId("start").textContent = picker.retryLabel
    ? picker.retryLabel + (status?.mode === "live" ? "" : "（ドライラン）")
    : status?.mode === "live" ? "選んだ所作を開始" : "選んだ所作をドライラン";
  picker.render(options, disableStart, runningIds);
  renderGrasps(task, disableStart, active && run.task === task?.id ? run : null);
  byId("start").disabled = disableStart || !picker.ids.length;
  byId("home").disabled = disableStart || !picker.ids.length;
  byId("check").disabled = disableStart || !picker.ids.length;
  byId("stop").disabled = !status || status.run.state !== "running" || busy;
}

const voltageSound = new Audio("/voltage-low.wav");
const commandVoices = new Map(["start", "stop", "home"].map(action =>
  [action, new Audio("/voice-" + action + ".wav")]));
let currentVoice;

function announceCommand(action) {
  const voice = commandVoices.get(action);
  if (!voice || !voltageSound.paused) return;
  currentVoice?.pause();
  currentVoice = voice;
  voice.currentTime = 0;
  void voice.play().catch(() => {}); // Playback is optional on muted or restricted browsers.
}

const enableSound = byId("enable-voltage-sound");
let soundReady = false;
let soundPending = false;
let nextWarning = 0;

async function checkVoltageSound(unlock = false) {
  const live = status?.mode === "live";
  const volts = live && status.power?.minimum?.arms?.voltage_v;
  const low = live && status.power?.arm_audio_low === true && volts > 0 && volts < 33;
  enableSound.hidden = !live || soundReady;
  if (!low) {
    nextWarning = 0;
    if (!voltageSound.paused) voltageSound.pause();
  }
  if (!live || soundPending || !voltageSound.paused) return;
  const warn = low && Date.now() >= nextWarning;
  if (!warn && (!unlock || soundReady)) return;

  soundPending = true;
  try {
    if (warn) currentVoice?.pause();
    voltageSound.currentTime = 0;
    await voltageSound.play();
    // A user gesture unlocks this audio element during the silent lead-in.
    if (!warn) voltageSound.pause();
    else nextWarning = Date.now() + 10000;
    soundReady = true;
    enableSound.hidden = true;
  } catch {
    soundReady = false;
    enableSound.hidden = false;
  } finally {
    soundPending = false;
  }
}

document.addEventListener("click", () => checkVoltageSound(true));

const deviceMenu = byId("device-menu");
document.addEventListener("pointerdown", event => {
  if (!deviceMenu.contains(event.target)) deviceMenu.open = false;
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") deviceMenu.open = false;
});

function renderPower() {
  checkVoltageSound();
  const power = status?.mode === "live" ? status.power : undefined;
  const reading = byId("voltage-reading"), alert = byId("voltage-alert");
  const devices = power?.devices;
  const panel = byId("device-alert");
  const faults = devices?.faults ?? [];
  const text = !power ? "" : !devices?.fresh ? "機器診断待ち（電源・通信を確認）"
    : faults.length ? ["機器異常　" + faults.length + "軸",
      ...faults.map(f => f.label + "　" + f.reasons.join("・") + "（" + f.flags + "）")].join("\n") : "";
  if (panel.textContent !== text) panel.textContent = text;
  if (!text) panel.textContent = devices?.fresh ? "機器異常なし" : "機器診断待ち";
  panel.hidden = false;
  panel.classList.toggle("waiting", !devices?.fresh);
  const minimum = power?.minimum ?? {};
  const values = [["腕", minimum.arms], ["手", minimum.hands]]
    .filter(([, row]) => Number.isFinite(row?.voltage_v))
    .map(([label, row]) => label + " " + row.voltage_v.toFixed(1) + " V");
  reading.textContent = values.length ? "電圧（最低）　" + values.join(" ／ ") : "";
  reading.hidden = !values.length;
  const message = power?.message ?? "";
  const title = faults.length ? "機器異常 " + faults.length + "軸　" + faults[0].label + " " + faults[0].reasons.join("・")
    : !devices?.fresh ? "機器診断待ち" : "機器異常なし";
  const summary = byId("device-summary");
  summary.textContent = [title, message || values.join(" ／ ")].filter(Boolean).join("　");
  deviceMenu.classList.toggle("fault", !!faults.length || !!message);
  if (alert.textContent !== message) alert.textContent = message;
  alert.hidden = !message;
}

function renderRecognition() {
  const waiting = status?.qwen_recognition;
  const events = status?.recognition_log ?? [];
  const panel = byId("recognition");
  panel.hidden = events.length === 0;
  const latest = events.at(-1);
  const latestMessage = latest?.event === "qwen_started" && latest.time_ns !== waiting?.time_ns ? "" : latest?.message ?? "";
  if (byId("recognition-latest").textContent !== latestMessage) byId("recognition-latest").textContent = latestMessage;
  const key = latest ? latest.run_id + "/" + latest.time_ns : "";
  if (panel.dataset.latest === key) return;
  panel.dataset.latest = key;
  byId("recognition-events").replaceChildren(...events.map(event => {
    const item = document.createElement("li");
    item.dataset.event = event.event;
    const time = new Date(event.time_ns / 1e6).toLocaleTimeString("ja-JP", {hour12:false});
    item.textContent = time + "　" + event.message;
    return item;
  }));
}

function render() {
  if (!status) {
    byId("mode").textContent = "未接続";
    byId("state").textContent = "通信待ち";
    byId("detail").textContent = "";
  } else {
    const run = status.run;
    const live = status.mode === "live";
    byId("mode").textContent = live ? "実機モード" : "録画ドライラン";
    const stateLabel = run.action === "check" && run.state === "running" ? "到達チェック中" :
      labels[run.state] || run.state;
    byId("state").textContent = stateLabel;
    byId("detail").textContent = run.state === "error" || run.message === stateLabel ? "" : run.message || "";
    byId("home").textContent = live ? "選択区間の開始姿勢へ移動" : "選択区間の開始姿勢を確認";
  }
  const error = [runFailureText(status?.run), lastError].filter(Boolean).join("\n");
  byId("error").textContent = error;
  byId("error").hidden = !error;
  updateControls();
  renderMotionCheck(byId("motion-check"), status?.run);
  renderRecovery();
  renderRecognition();
  renderPower();
  renderDiagnosis();
  renderRecording();
}

async function refresh() {
  const ticket = ++sequence;
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    if (!response.ok) throw Error("実行器と通信できません");
    const next = await response.json();
    if (ticket !== sequence) return;
    status = next;
    if (lastError === "実行器と通信できません") lastError = "";
  } catch {
    if (ticket !== sequence) return;
    status = undefined;
    lastError = "実行器と通信できません";
  }
  render();
}

function requestId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const h = Array.from(bytes, n => n.toString(16).padStart(2, "0")).join("");
  return [h.slice(0, 8), h.slice(8, 12), h.slice(12, 16), h.slice(16, 20), h.slice(20)].join("-");
}

async function sendCommand(action, body) {
  const response = await fetch("/api/" + action, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body)
  });
  if (!response.ok) {
    const reply = await response.json().catch(() => ({}));
    throw Error(reply.error || "操作を受け付けられませんでした");
  }
}

async function command(action) {
  if (busy || !status || byId(action).disabled) return;
  busy = true;
  lastError = "";
  updateControls();
  const body = action === "recover" ? {run_id: status.run.run_id, option_id:byId("choice").value,request_id:requestId()}
    : action === "diagnose" ? {run_id:status.run.run_id} : action === "stop"
    ? {run_id: status.run.run_id}
    : {task: taskPicker.value, action_ids: picker.ids, request_id: requestId()};
  if ((action === "start" || action === "check") && !byId("grasp-controls").hidden) {
    body.refinement_mode = byId("grasp-mode").value;
    body.action_refinement_modes = Object.fromEntries(
      [...byId("grasp-overrides").querySelectorAll("select")].filter(s => s.value && picker.ids.includes(Number(s.dataset.id)))
        .map(s => [s.dataset.id, s.value]));
  }
  try {
    const request = sendCommand(["start", "home", "check"].includes(action) ? action + "-selected" : action, body);
    announceCommand(action);
    await request;
  } catch (error) {
    lastError = error.message;
  } finally {
    busy = false;
    await refresh();
  }
}

async function refreshRecording() {
  const ticket = ++recordingSequence;
  try {
    const response = await fetch("/api/teaching/status", {cache: "no-store"});
    if (!response.ok) throw Error("録画状態を取得できません");
    const next = await response.json();
    if (ticket !== recordingSequence) return;
    recording = next;
    recordingOffline = false;
  } catch {
    if (ticket !== recordingSequence) return;
    recording = undefined;
    recordingOffline = true;
  }
  renderRecording();
}

async function recordingCommand(action) {
  if (byId("recording-" + action).disabled) return;
  const body = action === "start" ? {task: ceremonyTask, request_id: requestId()} :
    {run_id: recording.run_id};
  recordingBusy = true;
  recordingError = "";
  renderRecording();
  try {
    await sendCommand("teaching/" + action, body);
  } catch (error) {
    recordingError = error.message;
  } finally {
    await refreshRecording();
    recordingBusy = false;
    renderRecording();
  }
}

byId("choice").onchange = renderDiagnosis;
taskPicker.onchange = () => {
  preferredTask = taskPicker.value;
  updateControls();
};
for (const name of ["start", "home", "check", "stop", "recover", "diagnose"]) {
  byId(name).onclick = () => command(name);
}
for (const action of ["start", "stop"]) {
  byId("recording-" + action).onclick = () => recordingCommand(action);
}

async function poll() {
  await Promise.all([refresh(), refreshRecording()]);
  setTimeout(poll, 700);
}

poll();
