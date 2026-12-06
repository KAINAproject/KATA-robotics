const assert = require("node:assert/strict");
const test = require("node:test");
require("./register-ts.js");
const { callTitle, runNote } = require("../src/actionLabels.ts");

const grasp = "右手で茶碗を掴む";
const section = { skill: "replay-taught-section", name: "教示の関節軌道を再生", task_name: grasp, state: "running" };
const correction = { skill: "grasp-right-cup-dp", task_name: grasp, state: "return" };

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
