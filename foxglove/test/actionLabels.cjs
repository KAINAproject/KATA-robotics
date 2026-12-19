const assert = require("node:assert/strict");
const test = require("node:test");
require("./register-ts.js");
const { callHistory, callTitle, runNote } = require("../src/actionLabels.ts");

const grasp = "右手で茶碗を掴む";
const section = { skill: "replay-taught-section", name: "教示の関節軌道を再生", task_name: grasp, state: "running" };
const correction = { skill: "grasp-right-cup-dp", task_name: grasp, state: "return" };

test("every Qwen request stays visible after five newer skills, with child details on or off", () => {
  const purpose = "Qwen · D435画像で把持前の建水の位置を探す";
  const qwen = { skill: "qwen", name: purpose, module: "qwen-model", parent: "detect", state: "return" };
  const child = { id: "nested", parent: "other", module: "perception" };
  const steps = Array.from({length: 6}, (_, i) => ({ id: String(i), module: "perception" }));
  const calls = [qwen, ...steps, child, {...qwen, state: "running"}];
  for (const details of [false, true]) {
    const { visible, total } = callHistory(calls, details);
    assert.equal(total, details ? calls.length : calls.length - 1);
    assert.deepEqual(visible.filter(c => c.module === "qwen-model").map(c => [callTitle(c), c.state]),
      [[purpose, "running"], [purpose, "return"]]);
    assert.equal(visible.includes(child), details);
    assert.ok(!visible.includes(steps[0]));
  }
});

test("motion failures show every selected issue even with an older last-successful skill", () => {
  const rows = [
    { action_ids: [13], label: "所作13　棗", issues: [{ text: "右手のIK未収束" }], pending: [] },
    { action_ids: [15], label: "所作15　建水", issues: [{ text: "位置差 109.8 mm、補正上限 90 mm" }], pending: [] },
    { action_ids: [11], label: "所作11　茶筅", issues: [{ text: "未選択の所作" }], pending: [] },
  ];
  const note = runNote({ state: "error", skill: "observe-initial-tools", error: { code: "motion_preflight_failed" },
    selected_action_ids: [13, 14, 15], selected_tool_targets: ["caddy", "kensui"], preflight: { state: "failed", rows } });
  assert.equal(note, "到達範囲の事前チェックで停止しました。\n今回の認識対象　棗・建水\n" +
    "所作13　棗　右手のIK未収束\n所作15　建水　位置差 109.8 mm、補正上限 90 mm");
});

test("D435 failures keep the target and cause when a supplemental motion report is present", () => {
  const message = "棗の蓋の深度を確認できません。";
  const row = { skill: "observe-initial-tools", label: "開始時にD435で今回使う道具を認識", issues: [{ text: message }] };
  const run = { state: "error", skill: row.skill, error: { code: "target_not_detected" }, message,
    selected_action_ids: [13], selected_tool_targets: ["caddy"], preflight: { state: "failed", rows: [row,
      { label: "所作13", action_ids: [13], issues: [], pending: ["所作直前に再確認"] }] } };
  const first = runNote(run);
  assert.equal(first, "開始時のD435道具認識で停止しました。\n今回の認識対象　棗\n" + message);
  run.preflight.rows.push({ label: "開始姿勢への移動", action_ids: [], issues: [{ text: "関節範囲を超過" }] });
  assert.equal(runNote(run), first + "\n到達範囲の事前チェックでも問題が見つかりました。\n開始姿勢への移動　関節範囲を超過");
});

test("the history and the active note follow the action before and after grasp correction", () => {
  const run = { state: "running", skill: section.skill, current_actions: [{ name: grasp }], message: section.name };
  assert.equal(callTitle(section), "右手で茶碗を掴みに行く");
  assert.equal(runNote(run), "右手で茶碗を掴みに行く");
  assert.equal(callTitle(section, correction), grasp);
  assert.equal(runNote(run, correction), grasp);
  assert.equal(callTitle({ ...section, task_name: "右手で茶巾を掴む" }, correction), "右手で茶巾を掴みに行く");
  for (const name of ["右手で茶碗を机の中央に置く", "左手でやかんから茶碗へ水を注ぐ所作"])
    assert.equal(callTitle({ ...section, task_name: name }), name);
});

test("the history and active note identify the hand and object of each grasp correction", () => {
  for (const [skill, action] of [
    ["grasp-right-cup-dp", "右手で茶碗を掴む"], ["grasp-left-cup-dp", "左手で茶碗を掴む"],
    ["grasp-kettle-dp", "左手でやかんを掴む"], ["grasp-chakin-dp", "右手で茶巾を掴む"],
  ]) {
    const call = { skill, name: skill, state: "running" };
    const running = action + "（AIが微調整中）";
    assert.equal(callTitle(call), running);
    assert.equal(runNote({ ...call, current_actions: [{ name: grasp }, { name: action }] }), running);
    for (const state of ["return", "error", "interrupted"])
      assert.equal(callTitle({ ...call, state }), action + "（AIの微調整）");
  }
});

test("the shared cup correction uses the hand bound at each recipe step, including in older recordings", () => {
  const skill = "correct-cup-wrist-dp", recipe = "sadocupyakan-v2";
  for (const [step, hand] of [[7, "右手"], [12, "左手"]]) {
    const call = { skill, name: "手首DPでカップの把持位置を補正", step, state: "running" };
    const title = hand + "でカップを掴む（AIが微調整中）";
    assert.equal(callTitle(call, undefined, recipe), title);
    assert.equal(runNote({ ...call, task: recipe, current_actions: [{ name: "右手と左手の受け渡し" }] }), title);
    assert.equal(callTitle({ ...call, name: hand + "による受け渡し · " + call.name }), title);
  }
  assert.equal(callTitle({ skill, name: skill, step: 7, state: "running" }, undefined, "other-recipe"),
    "カップを掴む（AIが微調整中）");
  assert.equal(callTitle({ ...section, skill: "approach-cup-ik", task_name: "左手による受け渡し" }), "左手でカップを掴みに行く");
  assert.equal(callTitle({ ...section, skill: "replay-reference", task_name: "やかん参照軌道の再生" }), "やかんを扱う");
});

test("old recordings, unnamed sections, errors and stop messages remain readable", () => {
  const old = { ...section, task_name: undefined, name: grasp + " · " + section.name };
  assert.equal(callTitle(old), "右手で茶碗を掴みに行く");
  assert.equal(runNote({ skill: old.skill, state: "running", message: old.name }), callTitle(old));
  assert.equal(callTitle({ ...section, task_name: null }), "次の位置へ手を動かす");
  for (const [state, message] of [["error", "対象を3回検出できませんでした"], ["stopping", "停止中"]])
    assert.equal(runNote({ skill: correction.skill, state, message }), message);
  assert.equal(runNote({ state: "error", message: "手首DP（left）で対象物を検出できませんでした（3回）。" }),
    "左手の微調整で対象物を検出できませんでした（3回）。");
  assert.equal(runNote({ state: "complete", action: "start" }), "一連の動作が完了しました");
});
