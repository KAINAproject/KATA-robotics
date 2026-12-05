import * as T from "three";
import type { CloudData, ObservedObject } from "./types";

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
  sprite.scale.set((0.07 * canvas.width) / canvas.height, 0.07, 1);
  sprite.renderOrder = 7;
  return sprite;
}

function detection(obj: ObservedObject) {
  const group = new T.Group();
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
  marker.position.copy(center);
  marker.renderOrder = 6;
  const bounds = new T.Box3(new T.Vector3(...obj.bounds_m[0]), new T.Vector3(...obj.bounds_m[1]));
  const box = new T.Box3Helper(bounds, detectionColor);
  const material = box.material as T.LineBasicMaterial;
  material.depthTest = false;
  material.depthWrite = false;
  material.transparent = true;
  box.renderOrder = 5;
  const label = caption(obj.label);
  label.position.set(center.x, center.y, bounds.max.z + 0.012);
  group.add(marker, box, label);
  return group;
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
  constructor() {
    this.group.add(this.points, this.markers);
    this.points.frustumCulled = false;
    this.points.renderOrder = 2;
  }

  clear() {
    this.setCloud();
    this.setObjects([]);
  }
  setObjects(objects: ObservedObject[]) {
    for (const child of [...this.markers.children]) {
      child.traverse((node) => {
        const mesh = node as T.Mesh;
        if (!(node instanceof T.Sprite)) mesh.geometry?.dispose();
        if (mesh.material)
          for (const mat of ([] as T.Material[]).concat(mesh.material)) {
            if (node instanceof T.Sprite) node.material.map?.dispose();
            mat.dispose();
          }
      });
      this.markers.remove(child);
    }
    for (const obj of objects) this.markers.add(detection(obj));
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
