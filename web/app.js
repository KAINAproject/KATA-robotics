"use strict";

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

let status;
let busy = false;
let lastError = "";
let sequence = 0;

function updateControls() {
  const active = ["running", "stopping"].includes(status?.run.state);
  const disableStart = !status || active || busy;
  byId("task").disabled = disableStart;
  byId("start").disabled = disableStart;
  byId("home").disabled = disableStart;
  byId("stop").disabled = !status || status.run.state !== "running" || busy;
}

function render() {
  if (!status) {
    byId("mode").textContent = "未接続";
    byId("state").textContent = "通信待ち";
    byId("detail").textContent = "";
  } else {
    const select = byId("task");
    const taskList = JSON.stringify(status.tasks);
    if (taskList !== select.dataset.tasks) {
      const selected = select.value;
      select.replaceChildren(...status.tasks.map(task => new Option(task.name, task.id)));
      select.dataset.tasks = taskList;
      if (status.tasks.some(task => task.id === selected)) select.value = selected;
    }
    const run = status.run;
    if (run.task && ["running", "stopping"].includes(run.state)) select.value = run.task;
    const live = status.mode === "live";
    byId("mode").textContent = live ? "実機モード" : "録画ドライラン";
    const stateLabel = labels[run.state] || run.state;
    byId("state").textContent = stateLabel;
    byId("detail").textContent = run.state === "error" || run.message === stateLabel ? "" : run.message || "";
    byId("start").textContent = live ? "再生を開始" : "ドライランを開始";
    byId("home").textContent = live ? "初期姿勢へ移動" : "初期姿勢を確認";
  }
  const runError = status?.run.state === "error" ? status.run.message : "";
  const error = lastError || runError;
  byId("error").textContent = error;
  byId("error").hidden = !error;
  updateControls();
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

async function command(action) {
  if (busy || !status) return;
  busy = true;
  lastError = "";
  updateControls();
  const body = action === "stop"
    ? {run_id: status.run.run_id}
    : {task: byId("task").value, request_id: requestId()};
  try {
    const response = await fetch("/api/" + action, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body)
    });
    if (!response.ok) throw Error((await response.json()).error || "操作を受け付けられませんでした");
  } catch (error) {
    lastError = error.message;
  } finally {
    busy = false;
    await refresh();
  }
}

for (const name of ["start", "home", "stop"]) {
  byId(name).onclick = () => command(name);
}

async function poll() {
  await refresh();
  setTimeout(poll, 700);
}

poll();
