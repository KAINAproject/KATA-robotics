import type { EEPair, XYZ } from "./model";

export const TOPIC = "/kata/operator/";
export type RefinementMode = "replay" | "ai" | "ik";
export type OperatorTask = {
  id: string;
  name: string;
  actions?: {id: number; name: string}[];
  refinement_modes?: RefinementMode[];
  selectable_dp3?: boolean;
  dp3_actions?: number[];
  refinement_action_ids?: number[];
  default_action_modes?: Record<string, RefinementMode>;
};
export type Run = {
  run_id?: string;
  state: string;
  operator_call?: string;
  recovery_notices?: {id: string; message: string; time_ms: number}[];
  message?: string;
  task?: string;
  action?: string;
  selected_action_ids?: number[];
  selected_tool_targets?: string[];
  error?: {code?: string} | null;
  refinement_mode?: RefinementMode;
  action_refinement_modes?: Record<string, RefinementMode>;
  step?: number;
  skill?: string;
  skill_name?: string;
  preflight?: {state: string; message?: string};
  diagnosis?: {state:string; observations?:string; cause?:string; uncertainty?:string; options?:{id:string;label:string;why:string}[]};
  current_actions?: { id?: number; name: string }[];
};
export type Recording = Run & {
  counts?: Record<string, number>;
  dropped?: Record<string, number>;
  file?: string;
  elapsed_s?: number;
  bytes?: number;
  source?: string;
};
export type Status = {
  recognition_log?: {run_id: string; step: number; event: string; phase: string}[];
  power?: { devices?: import("./deviceAlerts").DeviceStatus; arm_audio_low?: boolean; minimum?: { arms?: { voltage_v?: number } } };
  auto_recovery?: boolean;
  online: boolean;
  mode?: "recorded" | "live";
  tasks?: OperatorTask[];
  run?: Run;
  recording?: Recording;
  message?: string;
};
export type Call = {
  id: string;
  parent?: string;
  step: number;
  skill: string;
  name: string;
  task_name?: string | null;
  module: string;
  at: number;
  background?: boolean;
  started_at_ms?: number;
  state: string;
  outputs: string[];
  error?: string;
};
export type SceneData = {
  frame: string;
  run_id?: string;
  measured: number[];
  table: number[][];
  joint_source: string;
  table_source: string;
  targets: EEPair | [];
  measured_ee?: EEPair | [];
  ik_command?: {
    segment_id: string;
    side: "right" | "left";
    target_xyz_m: XYZ;
    command_xyz_m: XYZ;
    position_error_m: number;
    tracking_tolerance_m?: number;
    source?: "log_replay";
  } | null;
  prediction?: {
    side: "right" | "left";
    points: XYZ[];
    timestamp_ns: string;
    fixture?: boolean;
  } | null;
  step?: number;
  plan: EEPair[];
};
export const states: Record<string, string> = {
  idle: "待機中",
  running: "実行中",
  complete: "完了",
  stopped: "停止",
  stopping: "停止中",
  error: "エラー",
  interrupted: "中断",
  recording: "録画中",
  saving: "保存中",
  saved: "保存済み",
  return: "完了",
};

export interface ObservedObject {
  id: string;
  label: string;
  position_m: XYZ;
  bounds_m?: [XYZ, XYZ];
  planning_position_m?: XYZ;
  position_recognized?: boolean;
  position_source?: "observed" | "hand_estimate" | "last_seen" | "last_estimate";
  observed_ns?: string;
  model_size_m?: XYZ;
  landmark?: "body_center" | "rim_center";
  model_anchor_m?: XYZ;
  orientation_xyzw?: [number, number, number, number];
  orientation_source?: "mesh_fit" | "mesh_landmarks" | "rim_fit" | "table_support" | "depth_spout" | "depth_axis" | "hand_estimate" | "last_seen" | "last_estimate";
  orientation_constraint?: "full" | "axis_only" | "symmetric" | "ambiguous";
  orientation_observed_ns?: string;
}
export function confirmed(obj: ObservedObject) {
  if (!obj.orientation_xyzw || Math.abs(Math.hypot(...obj.orientation_xyzw) - 1) >= .01 ||
      !obj.orientation_xyzw.every(Number.isFinite) ||
      ["last_seen", "last_estimate", "hand_estimate"].includes(obj.orientation_source ?? "")) return false;
  return obj.orientation_constraint === "full" || obj.orientation_constraint === "symmetric" ||
    (obj.orientation_constraint === "axis_only" && obj.id !== "kettle" && obj.id !== "tea_cloth" && obj.id !== "gotoku");
}

export function recognizedPosition(obj: ObservedObject) {
  return obj.position_recognized ?? (obj.position_source == null || obj.position_source === "observed");
}

export function validPosition(obj: ObservedObject) {
  return obj.position_m?.length === 3 && obj.position_m.every(Number.isFinite);
}

export type ObjectDisplay = "markers" | "models" | "off";
export interface DisplayLayers {
  cloud: boolean;
  objects: ObjectDisplay;
}

export function displayLayers(initial: unknown): DisplayLayers {
  const saved = (initial as { layers?: Partial<DisplayLayers> } | null)?.layers;
  return {
    cloud: typeof saved?.cloud === "boolean" ? saved.cloud : true,
    objects: saved?.objects === "markers" || saved?.objects === "off" ? saved.objects : "models",
  };
}

export const FONT_SIZE_PERCENTAGES: readonly number[] = [75, 90, 100, 110, 125, 150, 175, 200];

export function savedFontSizePercent(initial: unknown): number {
  const percent = (initial as { fontSizePercent?: unknown } | null)?.fontSizePercent;
  return typeof percent === "number" && FONT_SIZE_PERCENTAGES.includes(percent) ? percent : 100;
}

export type CloudData = {
  bowl?: { side: "left" | "right"; hand_points: number; threshold: number; streak: number; required: number; entering: boolean };
  run_id?: string;
  session?: string;
  sequence?: string;
  table?: number[][];
  timestamp_ns?: string;
  mode: string;
  cloud?: { count: number; xyz_mm_le: string; rgb: string };
  error?: string;
};
export interface PerceptionData {
  run_id?: string;
  frame?: string;
  camera?: string;
  timestamp_ns?: string;
  step?: number;
  mode: string;
  phase: string;
  objects: ObservedObject[];
  error?: string;
}
