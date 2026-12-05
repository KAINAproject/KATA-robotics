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
  bounds_m: [XYZ, XYZ];
  planning_position_m?: XYZ;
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
