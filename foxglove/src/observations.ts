import * as T from "three";
import { disposeTool, loadTool, observedBounds, orientTool, placeTool, toolFor } from "./toolModels";
import type { ToolAsset, ToolModel } from "./toolModels";
import { confirmed, recognizedPosition, validPosition } from "./types";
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
  const sprite = new T.Sprite(new T.SpriteMaterial({ map: texture, depthTest: true, depthWrite: false }));
  sprite.center.set(0.5, 0);
  sprite.scale.set((0.037 * canvas.width) / canvas.height, 0.037, 1);
  sprite.renderOrder = 7;
  return sprite;
}

// Draw the expanded back faces behind the original color mesh. Work in view
// coordinates so calibrated model scale and nonuniform height do not affect width.
function outlineMaterial(color: number) {
  const material = new T.MeshBasicMaterial({ color, side: T.BackSide, depthWrite: false, toneMapped: false });
  material.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader.replace("#include <project_vertex>", `
      vec4 mvPosition = modelViewMatrix * vec4(transformed, 1.0);
      vec3 outward = normalMatrix * normal;
      mvPosition.xyz += 0.002 * outward / max(length(outward), 1e-8);
      gl_Position = projectionMatrix * mvPosition;
    `);
  };
  return material;
}

interface ObjectVisual {
  group: T.Group;
  glyph: T.Group;
  obj: ObservedObject;
  bounds?: T.Box3;
  label: T.Sprite;
  asset?: ToolAsset;
  model?: T.Group;
  outlines?: T.Mesh[];
  rotation?: ObservedObject["orientation_xyzw"];
  requested?: boolean;
  failed?: boolean;
}

function detection(obj: ObservedObject): ObjectVisual {
  const group = new T.Group(), glyph = new T.Group();
  const center = new T.Vector3(...obj.position_m);
  const marker = new T.Mesh(
    new T.SphereGeometry(obj.landmark === "body_center" ? 0.004 : 0.011, 16, 10),
    new T.MeshBasicMaterial({
      color: detectionColor,
      depthTest: true,
      depthWrite: false,
      transparent: true,
    }),
  );
  group.position.copy(center);
  marker.renderOrder = 6;
  glyph.add(marker);
  const bounds = observedBounds(obj);
  if (bounds && obj.landmark !== "body_center") {
    const box = new T.Box3Helper(bounds.clone().translate(center.clone().negate()), detectionColor);
    const material = box.material as T.LineBasicMaterial;
    material.depthTest = true;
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
  if (a.landmark !== b.landmark || a.model_anchor_m?.join(",") !== b.model_anchor_m?.join(",")) return false;
  if (a.landmark === "body_center" && aBox && bBox) return true;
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
  private green = outlineMaterial(0x44ef83);
  private yellow = outlineMaterial(0xffd54a);
  private red = outlineMaterial(0xff4848);

  private outline(obj: ObservedObject) {
    if (!recognizedPosition(obj)) return this.red;
    return confirmed(obj) ? this.green : this.yellow;
  }

  private mode: ObjectDisplay = "models";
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
      if (!validPosition(obj)) continue;
      let view = previous.get(obj.id);
      const q = obj.orientation_xyzw;
      const valid = q?.length === 4 && Math.abs(Math.hypot(...q) - 1) < .01;
      const carried = obj.orientation_source === "hand_estimate" || obj.orientation_source === "last_estimate";
      const rotation = valid && (confirmed(obj) || carried || !view?.rotation) ? q : view?.rotation;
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
      view.rotation = rotation;
      if (view.model) orientTool(view.model, { ...obj, orientation_xyzw: rotation });
      const outline = this.outline(obj);
      for (const edge of view.outlines ?? []) edge.material = outline;
      for (const item of view.glyph.children) {
        const material = (item as T.Mesh<T.BufferGeometry, T.MeshBasicMaterial>).material;
        material.color.copy(outline.color);
      }
      if (bounds) view.label.position.z = bounds.max.z - obj.position_m[2] + 0.01;
      view.label.material.opacity = recognizedPosition(obj) ? 1 : .72;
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
      view.glyph.visible = view.obj.landmark === "body_center" || !(show && view.model);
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
      view.model = placeTool(model, { ...view.obj, orientation_xyzw: view.rotation }, bounds);
      const meshes: T.Mesh[] = [];
      view.model.traverse(node => { if ((node as T.Mesh).isMesh) meshes.push(node as T.Mesh); });
      view.outlines = meshes.map(mesh => {
        if (!mesh.geometry.hasAttribute("normal")) mesh.geometry.computeVertexNormals();
        const edge = new T.Mesh(mesh.geometry, this.outline(view.obj));
        edge.renderOrder = 1;
        mesh.add(edge);
        return edge;
      });
      view.model.position.set(0, 0, 0);
      view.model.visible = this.mode === "models";
      view.glyph.visible = view.obj.landmark === "body_center" || !view.model.visible;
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
        const missing = names(o => !o.orientation_xyzw && o.landmark !== "body_center");
        const pending = names(o => recognizedPosition(o) && !confirmed(o));
        const unseen = names(o => !recognizedPosition(o));
        const kettle = this.visuals.find(v => v.obj.id === "kettle")?.obj;
        if (kettle?.landmark === "body_center") notes.push("やかんの点は胴体中心");
        if (kettle && recognizedPosition(kettle) && !confirmed(kettle)) notes.push("注ぎ口の向きは未確定");
        if (held) notes.push(held + "の向きは手首から推定");
        if (missing) notes.push(missing + "の姿勢は未推定");
        if (unseen) notes.push("赤枠は未検出（" + unseen + "）");
        if (pending) notes.push("黄枠は向き未確定（" + pending + "）");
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
    this.green.dispose();
    this.yellow.dispose();
    this.red.dispose();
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
