import * as skillCatalog from "../../library/skills.json";
import * as cupRecipe from "../../library/tasks/sadocupyakan-v2.json";
import { runFailureText } from "../../web/motion-check.js";
import type { Call, Run } from "./types";

const hands: Record<string, string | undefined> = { right: "右手", left: "左手" };
const objects: Record<string, string | undefined> = { bowl: "茶碗", kettle: "やかん", cloth: "茶巾" };

// Older Foxglove recordings carry the task and the catalogue label in one field.
function taskFromLabel(label: string): string {
  const end = label.lastIndexOf(" · ");
  return end < 0 ? "" : label.slice(0, end);
}

function callTask(call: Call): string {
  return call.task_name ?? taskFromLabel(call.name);
}

function isAdjustment(skill: string): boolean {
  return skill === "correct-cup-wrist-dp" || (skill.startsWith("grasp-") && skill.endsWith("-dp"));
}

function graspAction(skill: string, task: string, recipe?: string, step?: number): string | undefined {
  const spec = skillCatalog[skill as keyof typeof skillCatalog];
  if (spec && "teaching_refinement" in spec) {
    const { hand, object } = spec.teaching_refinement;
    if (hands[hand] && objects[object]) return hands[hand] + "で" + objects[object] + "を掴む";
  }
  if (skill === "correct-cup-wrist-dp") {
    // The anchor recipe uses the same correction for both hands.
    const binding = recipe === cupRecipe.id && step ? cupRecipe.steps[step - 1] : undefined;
    const side = binding?.skill === skill ? binding.args?.side : undefined;
    const mentioned = new Set(task.match(/右手|左手/gu));
    const hand = (side && hands[side]) ?? (mentioned.size === 1 ? [...mentioned][0] : undefined);
    return (hand ? hand + "で" : "") + "カップを掴む";
  }
  const grasps = task.split("・").filter((name) => /^(右手|左手)で.+を(?:掴む|つかむ)$/u.test(name));
  return grasps.length === 1 ? grasps[0] : undefined;
}

function actionLabel(
  { skill, state, step }: Pick<Run, "skill" | "state" | "step">,
  task: string,
  previous?: Call,
  recipe?: string,
): string | undefined {
  if (!skill) return undefined;
  if (isAdjustment(skill)) {
    const action = graspAction(skill, task, recipe, step);
    const phase = state === "running" ? "AIが微調整中" : "AIの微調整";
    return action ? action + "（" + phase + "）" : phase;
  }
  const hand = task.match(/^(右手|左手)/u)?.[0];
  switch (skill) {
    case "replay-taught-section":
      if (!task) return "次の位置へ手を動かす";
      if (previous && isAdjustment(previous.skill) && callTask(previous) === task) return task;
      return task.replace(/を(?:掴む|つかむ)(?=・|$)/gu, "を掴みに行く");
    case "approach-cup-ik":
      return (hand ? hand + "で" : "") + "カップを掴みに行く";
    case "carry-cup-ik":
      return (hand ? hand + "で" : "") + "カップを運んで置く";
    case "replay-reference":
      return "やかんを扱う";
    case "observe-anchor":
      return "カップの位置を確認する";
    case "verify-anchor":
      return "カップの位置を再確認する";
    case "plan-taught-reference":
    case "plan-reference":
      return "動作を準備する";
    case "reference-home-v1":
      return "初期位置へ移動する";
    case "finish-motion":
      return "動作を終える";
    default:
      return undefined;
  }
}

export function callTitle(call: Call, previous?: Call, recipe?: string): string {
  return actionLabel(call, callTask(call), previous, recipe) ?? call.name;
}

export function callHistory(calls: Call[], children: boolean) {
  const list = calls.filter(call => children || !call.parent || call.module === "qwen-model");
  const visible = list.filter((call, i) => i >= list.length - 5 || call.module === "qwen-model");
  return { total: list.length, visible: visible.reverse() };
}

export function errorLabel(message: string): string {
  return message
    .replaceAll("手首DP（right）", "右手の微調整")
    .replaceAll("手首DP（left）", "左手の微調整")
    .replaceAll("手首DP", "AIの微調整")
    .replaceAll("DPの接近範囲外", "AIが微調整できる範囲の外");
}

export function runNote(run: Run, previous?: Call): string {
  if (run.preflight?.state === "checking" && run.state === "running") return run.message || "全動作を事前チェック中";
  if (run.state === "error") return errorLabel(runFailureText(run));
  if (run.state === "complete" && run.action === "start") return "一連の動作が完了しました";
  const message = run.message ?? "";
  if (run.state !== "running" || !run.skill) return message;
  const task = run.current_actions?.map((action) => action.name).join("・") ?? taskFromLabel(message);
  return actionLabel(run, task, previous, run.task) ?? message;
}
