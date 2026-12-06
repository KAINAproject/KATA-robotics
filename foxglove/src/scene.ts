import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { ROBOT_ASSET_GZIP } from "./assets/robotAsset";
import { DESK_GLB_BASE64 } from "./assets/deskAsset";
import tatamiTextureUrl from "../models/tatami.jpg";
import { applyTatami } from "./tatami";
import { deskPoseFromAnchor, Kinematics, originMatrix, RobotAsset, tabletopView, XYZ } from "./model";
import { ObservationLayer } from "./observations";
import type { SceneData, CloudData, ObjectDisplay, ObservedObject } from "./types";

function bytes(data: string) {
  return Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
}

let assetPromise: Promise<RobotAsset> | undefined;
function robotAsset() {
  if (!assetPromise)
    assetPromise = new Response(
      new Blob([bytes(ROBOT_ASSET_GZIP)]).stream().pipeThrough(new DecompressionStream("gzip")),
    ).json() as Promise<RobotAsset>;
  return assetPromise;
}
function dispose(root: T.Object3D) {
  const materials = new Set<T.Material>(),
    geometries = new Set<T.BufferGeometry>();
  root.traverse((node) => {
    const mesh = node as T.Mesh;
    if (mesh.geometry) geometries.add(mesh.geometry);
    if (mesh.material) for (const mat of ([] as T.Material[]).concat(mesh.material)) materials.add(mat);
  });
  geometries.forEach((g) => g.dispose());
  materials.forEach((m) => {
    if (m instanceof T.MeshStandardMaterial) m.map?.dispose();
    m.dispose();
  });
}

export class RobotScene {
  private scene = new T.Scene();
  private camera = new T.PerspectiveCamera(34, 1, 0.015, 12);
  private renderer = new T.WebGLRenderer({ antialias: true, alpha: false });
  private controls: OrbitControls;
  private desk = new T.Group();
  private observation: ObservationLayer;
  private hasCloud = false;
  private robot = new T.Group();
  private links = new Map<string, T.Group>();
  private kinematics?: Kinematics;
  private lines: T.Line[] = [];
  private markers: T.Mesh[] = [];
  private resize: ResizeObserver;
  private closed = false;
  private atHome = true;
  private latest?: SceneData;

  constructor(
    private holder: HTMLElement,
    onError: (message: string) => void,
    onModelStatus: (message: string) => void,
  ) {
    this.observation = new ObservationLayer(this.draw, onModelStatus);
    this.scene.background = new T.Color(0x111a20);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    this.renderer.domElement.setAttribute("aria-label", "ロボットの実測姿勢、机、左右EEの指令軌跡");
    this.holder.append(this.renderer.domElement);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.minDistance = 0.2;
    this.controls.maxDistance = 6;
    this.controls.addEventListener("start", () => { this.atHome = false; });
    this.controls.addEventListener("change", this.draw);
    const fill = new T.HemisphereLight(0xdeefff, 0x596571, 2.2);
    const key = new T.DirectionalLight(0xffffff, 2.4);
    key.position.set(0.8, -1.6, 2.6);
    const grid = new T.GridHelper(3.6, 36, 0x455462, 0x273644);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -1.14;
    this.desk.matrixAutoUpdate = false;
    this.desk.visible = false;
    this.robot.visible = false;
    this.scene.add(fill, key, grid, this.desk, this.robot, this.observation.group);
    this.home();
    for (const color of [0xffa557, 0x57d5e0]) {
      const mat = new T.LineBasicMaterial({
        color,
        transparent: true,
        depthTest: false,
      });
      const line = new T.Line(new T.BufferGeometry(), mat);
      line.renderOrder = 5;
      this.scene.add(line);
      this.lines.push(line);
      const tip = new T.Mesh(
        new T.SphereGeometry(0.008, 14, 10),
        new T.MeshBasicMaterial({ color, depthTest: false, transparent: true }),
      );
      tip.renderOrder = 6;
      tip.visible = false;
      this.scene.add(tip);
      this.markers.push(tip);
    }
    this.resize = new ResizeObserver(() => {
      const w = holder.clientWidth,
        h = holder.clientHeight;
      if (!w || !h) return;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
      if (this.atHome) this.home();
      this.draw();
    });
    this.resize.observe(holder);
    this.load().catch((err) => {
      if (!this.closed) onError(String(err));
    });
  }

  private async load() {
    const [asset, gltf] = await Promise.all([
      robotAsset(),
      new GLTFLoader().parseAsync(bytes(DESK_GLB_BASE64).buffer, ""),
    ]);
    if (this.closed) {
      dispose(gltf.scene);
      return;
    }
    this.kinematics = new Kinematics(asset);
    const geometries = new Map<string, T.BufferGeometry>();
    for (const [id, mesh] of Object.entries(asset.meshes)) {
      const geometry = new T.BufferGeometry();
      geometry.setAttribute("position", new T.Float32BufferAttribute(mesh.positions, 3));
      geometry.setIndex(mesh.indices);
      geometry.computeVertexNormals();
      geometries.set(id, geometry);
    }
    const materials = [0xc1cbd0, 0x94a5ad, 0xb5c0c5].map(
      (color) =>
        new T.MeshStandardMaterial({
          color,
          roughness: 0.68,
          metalness: 0.23,
          side: T.DoubleSide,
        }),
    );
    asset.links.forEach((link, i) => {
      const group = new T.Group();
      group.matrixAutoUpdate = false;
      for (const v of link.visuals) {
        const mesh = new T.Mesh(geometries.get(v.mesh), materials[i % materials.length]);
        mesh.applyMatrix4(originMatrix(v));
        group.add(mesh);
      }
      this.links.set(link.name, group);
      this.robot.add(group);
    });
    const content = gltf.scene;
    const tatami = new T.TextureLoader().load(tatamiTextureUrl, this.draw);
    tatami.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    applyTatami(content, tatami);
    content.rotation.x = Math.PI / 2;
    content.updateMatrixWorld(true);
    const box = new T.Box3().setFromObject(content),
      center = box.getCenter(new T.Vector3());
    content.position.set(-center.x, -center.y, -box.max.z);
    this.desk.add(content);
    this.updateDeskMaterial();
    if (this.latest) this.update(this.latest);
  }
  home() {
    this.atHome = true;
    const { position, target } = tabletopView(this.desk.visible ? this.desk.matrix : undefined, this.camera.aspect);
    this.camera.position.copy(position);
    this.controls.target.copy(target);
    this.controls.update();
  }
  private updateDeskMaterial() {
    const translucent = this.hasCloud && this.observation.points.visible;
    this.desk.traverse((node) => {
      const mesh = node as T.Mesh;
      if (!mesh.material) return;
      for (const m of ([] as T.Material[]).concat(mesh.material)) {
        if (m.transparent !== translucent) {
          m.transparent = translucent;
          m.needsUpdate = true;
        }
        m.opacity = translucent ? 0.25 : 1;
        m.depthWrite = !translucent;
        m.polygonOffset = true;
        m.polygonOffsetFactor = 1;
        m.polygonOffsetUnits = 1;
      }
    });
  }
  showCloud(cloud?: CloudData["cloud"]) {
    this.observation.setCloud(cloud);
    this.hasCloud = !!cloud?.count;
    this.updateDeskMaterial();
    this.draw();
  }
  showObjects(objects: ObservedObject[]) {
    this.observation.setObjects(objects);
    this.draw();
  }
  showLayers(points: boolean, objects: ObjectDisplay) {
    this.observation.points.visible = points;
    this.observation.setMode(objects);
    this.updateDeskMaterial();
    this.draw();
  }
  clear() {
    this.latest = undefined;
    this.robot.visible = false;
    this.desk.visible = false;
    this.clearMotion();
  }
  clearMotion() {
    this.lines.forEach((l) => (l.visible = false));
    this.markers.forEach((m) => (m.visible = false));
    this.draw();
  }
  update(data: SceneData) {
    this.latest = data;
    const kin = this.kinematics;
    if (!kin || !data.measured || data.measured.length !== kin.asset.jointNames.length) return;
    const values = new Map(kin.asset.jointNames.map((name, i) => [name, data.measured[i]!]));
    const matrices = kin.positions(values);
    for (const [name, group] of this.links) {
      const transform = matrices.get(name);
      if (transform) {
        group.matrix.copy(transform);
        group.matrixWorldNeedsUpdate = true;
      }
    }
    const firstDeskPose = !this.desk.visible;
    this.robot.visible = true;
    this.desk.matrix.copy(deskPoseFromAnchor(data.table));
    this.desk.matrixWorldNeedsUpdate = true;
    this.desk.visible = true;
    for (const side of [0, 1] as const) {
      const hand = side === 0 ? "right" : "left";
      const prediction = data.prediction;
      const points: XYZ[] = prediction
        ? prediction.side === hand
          ? prediction.points
          : []
        : data.plan.map((p) => p[side]);
      const line = this.lines[side]!,
        marker = this.markers[side]!;
      line.visible = marker.visible = points.length > 1;
      if (!line.visible) continue;
      const color = prediction ? 0xffdc52 : side === 0 ? 0xffa557 : 0x57d5e0;
      (line.material as T.LineBasicMaterial).color.setHex(color);
      (marker.material as T.MeshBasicMaterial).color.setHex(color);
      marker.position.set(...points[points.length - 1]!);
      line.geometry.dispose();
      line.geometry = new T.BufferGeometry().setAttribute(
        "position",
        new T.Float32BufferAttribute(points.flat(), 3),
      );
    }
    if (firstDeskPose && this.atHome) this.home();
    this.draw();
  }
  private draw = () => {
    if (!this.closed) this.renderer.render(this.scene, this.camera);
  };
  dispose() {
    this.closed = true;
    this.resize.disconnect();
    this.controls.dispose();
    this.scene.remove(this.observation.group);
    this.observation.dispose();
    dispose(this.scene);
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}
