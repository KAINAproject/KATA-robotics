import * as T from "three";
import { disposeTool, loadTool, observedBounds, orientTool, placeTool, toolFor } from "./toolModels";
import type { ToolAsset, ToolModel } from "./toolModels";
import type { CloudData, ObjectDisplay, ObservedObject } from "./types";

const detectionColor = 0xb4f26f;
const linear = Float32Array.from(
  { length: 256 },
  (_, i) => T.ColorManagement.toWorkingColorSpace(new T.Color().setRGB(i / 255, 0, 0), T.SRGBColorSpace).r,
);
function decode(data: string) {
  return Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
}

function caption(text: string) {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d")!;
  const font = '600 32px "Noto Sans JP", sans-serif';
  ctx.font = font;
  canvas.width = Math.ceil(ctx.measureText(text).width) + 24;
  canvas.height = 50;
  ctx.font = font;
  ctx.fillStyle = "rgba(21,39,25,.91)";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#d6ffa5";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 12, 25);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  const sprite = new T.Sprite(new T.SpriteMaterial({ map: texture, depthTest: false, depthWrite: false }));
  sprite.center.set(0.5, 0);
  sprite.scale.set((0.037 * canvas.width) / canvas.height, 0.037, 1);
  sprite.renderOrder = 7;
  return sprite;
}

interface ObjectVisual {
  group: T.Group;
  glyph: T.Group;
  obj: ObservedObject;
  bounds?: T.Box3;
  label: T.Sprite;
  asset?: ToolAsset;
  model?: T.Group;
  requested?: boolean;
  failed?: boolean;
}

function detection(obj: ObservedObject): ObjectVisual {
  const group = new T.Group(), glyph = new T.Group();
  const center = new T.Vector3(...obj.position_m);
  const marker = new T.Mesh(
    new T.SphereGeometry(0.011, 16, 10),
    new T.MeshBasicMaterial({
      color: detectionColor,
      depthTest: false,
      depthWrite: false,
      transparent: true,
    }),
  );
  group.position.copy(center);
  marker.renderOrder = 6;
  glyph.add(marker);
  const bounds = observedBounds(obj);
  if (bounds) {
    const box = new T.Box3Helper(bounds.clone().translate(center.clone().negate()), detectionColor);
    const material = box.material as T.LineBasicMaterial;
    material.depthTest = false;
    material.depthWrite = false;
    material.transparent = true;
    box.renderOrder = 5;
    glyph.add(box);
  }
  const label = caption(obj.label);
  label.position.z = (bounds ? bounds.max.z - center.z : 0) + 0.01;
  group.add(glyph, label);
  return { group, glyph, obj, bounds, label, asset: toolFor(obj) };
}

function sameShape(a: ObservedObject, aBox: T.Box3 | undefined, b: ObservedObject, bBox: T.Box3 | undefined) {
  if (a.model_size_m?.join(",") !== b.model_size_m?.join(",")) return false;
  if (!aBox || !bBox) return aBox === bBox;
  const delta = new T.Vector3(...b.position_m).sub(new T.Vector3(...a.position_m));
  return aBox.min.clone().add(delta).distanceTo(bBox.min) < .0005
    && aBox.max.clone().add(delta).distanceTo(bBox.max) < .0005;
}

export class ObservationLayer {
  readonly group = new T.Group();
  readonly markers = new T.Group();
  readonly points = new T.Points(
    new T.BufferGeometry(),
    new T.PointsMaterial({
      vertexColors: true,
      size: 0.019,
      transparent: true,
      opacity: 0.94,
      sizeAttenuation: true,
      depthWrite: false,
    }),
  );
  private mode: ObjectDisplay = "markers";
  private visuals: ObjectVisual[] = [];
  private templates = new Map<ToolAsset, Promise<ToolModel>>();
  private closed = false;

  constructor(private redraw: () => void, private report: (message: string) => void) {
    this.group.add(this.points, this.markers);
    this.points.frustumCulled = false;
    this.points.renderOrder = 2;
  }

  setObjects(objects: ObservedObject[]) {
    const previous = new Map(this.visuals.map(view => [view.obj.id, view]));
    const next: ObjectVisual[] = [];
    for (const obj of objects) {
      if (obj.position_m?.length !== 3 || !obj.position_m.every(Number.isFinite)) continue;
      let view = previous.get(obj.id);
      const bounds = observedBounds(obj);
      // A translated detection keeps its label, markers, and loaded mesh. Rebuild only
      // if its local bounding box or identity changes (including old snapshot formats).
      if (view && view.obj.label === obj.label && sameShape(view.obj, view.bounds, obj, bounds)) {
        previous.delete(obj.id);
        view.obj = obj;
        view.bounds = bounds;
      } else {
        view = detection(obj);
        this.markers.add(view.group);
      }
      view.group.position.set(...obj.position_m);
      if (view.model) orientTool(view.model, obj);
      view.label.material.opacity = obj.position_source?.startsWith("last_") ? .72 : 1;
      next.push(view);
    }
    for (const view of previous.values()) {
      if (view.model) view.group.remove(view.model);
      view.group.traverse(node => {
        const mesh = node as T.Mesh;
        if (!(node instanceof T.Sprite)) mesh.geometry?.dispose();
        if (mesh.material)
          for (const mat of ([] as T.Material[]).concat(mesh.material)) {
            if (node instanceof T.Sprite) node.material.map?.dispose();
            mat.dispose();
          }
      });
      this.markers.remove(view.group);
    }
    this.visuals = next;
    this.setMode(this.mode);
  }

  setMode(mode: ObjectDisplay) {
    this.mode = mode;
    this.markers.visible = mode !== "off";
    for (const view of this.visuals) {
      const show = mode === "models";
      if (view.model) view.model.visible = show;
      view.glyph.visible = !(show && view.model);
      if (show && view.asset && view.bounds && !view.requested) void this.attachModel(view, view.asset, view.bounds);
    }
    this.reportStatus();
  }

  private async attachModel(view: ObjectVisual, asset: ToolAsset, bounds: T.Box3) {
    view.requested = true;
    let pending = this.templates.get(asset);
    if (!pending) {
      pending = loadTool(asset);
      this.templates.set(asset, pending);
    }
    try {
      const model = await pending;
      if (this.closed || view.group.parent !== this.markers) return;
      view.model = placeTool(model, view.obj, bounds);
      view.model.position.set(0, 0, 0);
      view.model.visible = this.mode === "models";
      view.glyph.visible = !view.model.visible;
      view.group.add(view.model);
    } catch {
      if (this.closed || view.group.parent !== this.markers) return;
      view.failed = true;
    }
    this.reportStatus();
    this.redraw();
  }

  private reportStatus() {
    if (this.closed) return;
    let message = "";
    if (this.mode === "models") {
      const fallback = this.visuals.filter(v => !v.asset || !v.bounds || v.failed);
      if (!this.visuals.length) message = "物体の認識位置を待っています";
      else if (fallback.length) message = fallback.map(v => v.obj.label).join("・") + "は位置マーカーで表示";
      else if (this.visuals.some(v => !v.model)) message = "GLBを読み込み中";
      else {
        const notes: string[] = [];
        const names = (predicate: (o: ObservedObject) => boolean) =>
          this.visuals.map(v => v.obj).filter(predicate).map(o => o.label).join("・");
        const held = names(o => o.orientation_source === "hand_estimate");
        const missing = names(o => !o.orientation_xyzw);
        const partial = this.visuals.filter(v => v.obj.orientation_constraint && v.obj.orientation_constraint !== "full").length;
        if (held) notes.push(held + "の向きは手首から推定");
        if (missing) notes.push(missing + "の姿勢は未推定");
        if (partial) notes.push("軸回りを一意に決められない道具 " + partial + "点");
        message = notes.join(" ／ ");
      }
    }
    this.report(message);
  }

  dispose() {
    this.closed = true;
    this.setObjects([]);
    this.templates.forEach(p => { void p.then(disposeTool, () => {}); });
    this.templates.clear();
    this.points.geometry.dispose();
    this.points.material.dispose();
  }
  setCloud(cloud?: CloudData["cloud"]) {
    this.points.geometry.dispose();
    this.points.geometry = new T.BufferGeometry();
    if (cloud) {
      const packed = decode(cloud.xyz_mm_le),
        rgb = decode(cloud.rgb),
        count = cloud.count;
      if (!Number.isInteger(count) || count < 0 || packed.length !== count * 6 || rgb.length !== count * 3)
        throw Error("点群の点数とデータ長が一致しません");
      const words = new DataView(packed.buffer);
      const xyz = new Float32Array(count * 3),
        colors = new Float32Array(count * 3);
      for (let i = 0; i < xyz.length; i++) {
        xyz[i] = words.getInt16(i * 2, true) / 1000;
        colors[i] = linear[rgb[i]!]!;
      }
      this.points.geometry.setAttribute("position", new T.BufferAttribute(xyz, 3));
      this.points.geometry.setAttribute("color", new T.BufferAttribute(colors, 3));
    }
  }
}
