// Shared by the phone and Foxglove operator panels.
const toolNames = {
  bowl: "茶碗", "right-cup": "茶碗", "left-cup": "茶碗", kettle: "やかん",
  chakin: "茶巾", chasen: "茶筅", caddy: "棗", kensui: "建水",
};

function checkedRows(run) {
  const selected = run.selected_action_ids;
  return (run.preflight?.rows ?? []).filter(row =>
    !selected || !row.action_ids?.length || row.action_ids.every(id => selected.includes(id)));
}

function recognitionRow(row) {
  return row.skill === "observe-initial-tools" || row.label === "開始時にD435で今回使う道具を認識";
}

export function runFailureText(run) {
  if (run?.state !== "error") return "";
  const check = run.preflight;
  const message = run.message || "";
  // Older runs still name the last completed skill when the subsequent check failed.
  const motion = run.error?.code === "motion_preflight_failed" || run.skill === "check-motion-plan" ||
    (check?.state === "failed" && message && message === check.message);
  if (!motion && run.skill !== "observe-initial-tools") return message;

  const lines = [motion ? "到達範囲の事前チェックで停止しました。" : "開始時のD435道具認識で停止しました。"];
  const tools = [...new Set((run.selected_tool_targets ?? []).map(key => toolNames[key] ?? key))];
  if (tools.length) lines.push("今回の認識対象　" + tools.join("・"));
  const issues = checkedRows(run).filter(row => motion || !recognitionRow(row))
    .flatMap(row => (row.issues ?? []).map(issue => row.label + "　" + issue.text));
  if (!motion) {
    if (message) lines.push(message);
    if (issues.length) lines.push("到達範囲の事前チェックでも問題が見つかりました。");
  }
  if (issues.length) lines.push(...issues);
  else if (motion && !check?.rows?.length && (message || check?.message)) lines.push(message || check.message);
  return lines.join("\n");
}

export function renderMotionCheck(details, run) {
  const check = run?.preflight;
  details.hidden = !check;
  const key = JSON.stringify([run?.run_id, check]);
  if (details.dataset.result === key) return;
  details.dataset.result = key;
  details.replaceChildren();
  if (!check) return;
  const summary = document.createElement("summary");
  summary.textContent = check.state === "checking" ? "全動作を事前チェック中" :
    (check.message || "動作の事前チェック").split("\n")[0];
  const list = document.createElement("ul");
  const rows = checkedRows(run);
  rows.sort((a, b) => Number(Boolean(b.issues.length)) - Number(Boolean(a.issues.length)));
  for (const row of rows) {
    const item = document.createElement("li");
    const range = row.first_frame == null ? "" : "　フレーム" + row.first_frame +
      (row.last_frame === row.first_frame ? "" : "〜" + row.last_frame);
    const result = row.issues.length ? "問題あり" : row.pending.length ? "実行時に再確認" : "確認済み";
    item.textContent = result + "　" + row.label + range;
    if (row.issues.length) item.className = "motion-check-issue";
    for (const message of [...row.issues.map(issue => issue.text), ...row.pending]) {
      const detail = document.createElement("div");
      detail.textContent = message;
      item.append(detail);
    }
    list.append(item);
  }
  details.open = check.state === "failed";
  details.append(summary, list);
}
