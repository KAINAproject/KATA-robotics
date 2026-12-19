import * as T from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import kettle from "../models/SAM3D_01_kettle.glb";
import gotoku from "../models/SAM3D_02_gotoku.glb";
import blackBowl from "../models/SAM3D_03_black_bowl.glb";
import caddy from "../models/SAM3D_04_tea_caddy.glb";
import whisk from "../models/SAM3D_05_tea_whisk.glb";
import whiskRest from "../models/SAM3D_06_whisk_rest.glb";
import cloth from "../models/SAM3D_07_tea_cloth.glb";
import teaBowl from "../models/SAM3D_08_tea_bowl.glb";
import scoop from "../models/SAM3D_09_tea_scoop.glb";
import scoopRest from "../models/SAM3D_10_scoop_rest.glb";
import tray from "../models/SAM3D_11_round_tray.glb";
import type { ObservedObject } from "./types";

export type ToolAsset = { url: string; names: string[] };
const tools: ToolAsset[] = [
  { url: kettle, names: ["kettle", "yakan", "やかん", "ヤカン", "薬缶", "鉄瓶"] },
  { url: gotoku, names: ["gotoku", "trivet", "五徳"] },
  { url: blackBowl, names: ["black_bowl", "waste_bowl", "kensui", "黒鉢", "黒い鉢", "建水"] },
  { url: caddy, names: ["tea_caddy", "caddy", "natsume", "棗", "なつめ"] },
  { url: whisk, names: ["tea_whisk", "whisk", "chasen", "茶筅", "茶筌"] },
  { url: whiskRest, names: ["whisk_rest", "whisk_holder", "茶筅直し", "茶筅立て"] },
  { url: cloth, names: ["tea_cloth", "cloth", "chakin", "茶巾"] },
  { url: teaBowl, names: ["tea_bowl", "bowl", "cup", "right_cup", "left_cup", "handover_cup", "chawan", "茶碗", "茶わん", "カップ"] },
  { url: scoop, names: ["tea_scoop", "scoop", "chashaku", "茶杓"] },
  { url: scoopRest, names: ["scoop_rest", "tea_scoop_rest", "茶杓置き", "茶杓台"] },
  { url: tray, names: ["round_tray", "tray", "丸盆", "盆"] },
];
const byName = new Map(tools.flatMap(tool => tool.names.map(name => [name, tool] as const)));
function normalized(name: string) {
  return name.normalize("NFKC").toLowerCase().replace(/\s*\([^()]*\)\s*$/u, "").trim().replace(/[\s-]+/gu, "_");
}
export function toolFor(obj: Pick<ObservedObject, "id" | "label">) {
  return byName.get(normalized(obj.id)) ?? byName.get(normalized(obj.label));
}

export function observedBounds(obj: ObservedObject): T.Box3 | undefined {
  const b = obj.bounds_m;
  if (b?.length !== 2 || !b.every(p => p?.length === 3 && p.every(Number.isFinite))) return;
  if (!b[1].every((v, i) => v > b[0][i]!)) return;
  return new T.Box3(new T.Vector3(...b[0]), new T.Vector3(...b[1]));
}

export type ToolModel = { template: T.Group; size: T.Vector3 };

export async function loadTool(asset: ToolAsset): Promise<ToolModel> {
  const data = Uint8Array.from(atob(asset.url.slice(asset.url.indexOf(",") + 1)), c => c.charCodeAt(0));
  const gltf = await new GLTFLoader().parseAsync(data.buffer, "");
  const upright = new T.Group();
  upright.rotation.x = Math.PI / 2; // glTF Y-up to the robot's Z-up frame.
  upright.add(gltf.scene);
  const box = new T.Box3().setFromObject(upright, true);
  const size = box.getSize(new T.Vector3());
  upright.position.copy(box.getCenter(new T.Vector3())).negate();
  const template = new T.Group();
  template.add(upright);
  return { template, size };
}

export function orientTool(instance: T.Object3D, obj: ObservedObject) {
  const q = obj.orientation_xyzw;
  if (q?.length === 4 && q.every(Number.isFinite) && Math.abs(Math.hypot(...q) - 1) < .01) {
    instance.quaternion.set(...q).normalize();
  } else {
    instance.quaternion.identity();
  }
}

export function placeTool(model: ToolModel, obj: ObservedObject, bounds: T.Box3) {
  const instance = model.template.clone();
  const size = obj.model_size_m;
  if (size?.length === 3 && size.every(v => Number.isFinite(v) && v > 0)) {
    // SAM3D assets have arbitrary units. Calibrate footprint and height once in
    // object coordinates, before applying the robot-frame attitude.
    const footprint = Math.max(size[0], size[1]) / Math.max(model.size.x, model.size.y);
    instance.scale.set(footprint, footprint, size[2]/model.size.z);
  } else {
    const ratios = bounds.getSize(new T.Vector3()).divide(model.size);
    instance.scale.setScalar(Math.min(ratios.x, ratios.y, ratios.z));
  }
  if (obj.model_anchor_m?.length === 3 && obj.model_anchor_m.every(Number.isFinite)) {
    // The incoming XYZ locates a point on the calibrated mesh. Put that point
    // at the group origin before the hand rotation is applied.
    const pivot = new T.Vector3(...obj.model_anchor_m).divide(instance.scale);
    instance.children[0]!.position.sub(pivot);
  }
  instance.position.set(...obj.position_m);
  orientTool(instance, obj);
  return instance;
}

export function disposeTool(model: ToolModel) {
  const geometries = new Set<T.BufferGeometry>(), materials = new Set<T.Material>();
  model.template.traverse(node => {
    const mesh = node as T.Mesh;
    if (!mesh.isMesh) return;
    geometries.add(mesh.geometry);
    for (const mat of ([] as T.Material[]).concat(mesh.material)) materials.add(mat);
  });
  geometries.forEach(g => g.dispose());
  materials.forEach(m => m.dispose());
}
