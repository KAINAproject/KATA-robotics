import type { EEPair, XYZ } from "./model";

export const TOPIC = "/kata/operator/";
export type Run = {
  run_id?: string;
  state: string;
  message?: string;
  task?: string;
  action?: string;
  step?: number;
  skill?: string;
  skill_name?: string;
  current_actions?: { name: string }[];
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
  online: boolean;
  mode?: "recorded" | "live";
  tasks?: { id: string; name: string }[];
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
  position_source?: "observed" | "hand_estimate" | "last_seen" | "last_estimate";
  observed_ns?: string;
  model_size_m?: XYZ;
  orientation_xyzw?: [number, number, number, number];
  orientation_source?: "mesh_fit" | "mesh_landmarks" | "rim_fit" | "table_support" | "hand_estimate" | "last_seen" | "last_estimate";
  orientation_constraint?: "full" | "axis_only" | "symmetric" | "ambiguous";
  orientation_observed_ns?: string;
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
