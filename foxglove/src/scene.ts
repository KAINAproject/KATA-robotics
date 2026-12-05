import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { ROBOT_ASSET_GZIP } from "./assets/robotAsset";
import { DESK_GLB_BASE64 } from "./assets/deskAsset";
import { deskPoseFromAnchor, Kinematics, originMatrix, RobotAsset, XYZ } from "./model";
import { ObservationLayer } from "./observations";
import type { SceneData, PerceptionData } from "./types";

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
  materials.forEach((m) => m.dispose());
}

export class RobotScene {
  private scene = new T.Scene();
  private camera = new T.PerspectiveCamera(34, 1, 0.015, 12);
  private renderer = new T.WebGLRenderer({ antialias: true, alpha: false });
  private controls: OrbitControls;
  private desk = new T.Group();
  private observation = new ObservationLayer();
  private hasCloud = false;
  private robot = new T.Group();
  private links = new Map<string, T.Group>();
  private kinematics?: Kinematics;
  private lines: T.Line[] = [];
  private markers: T.Mesh[] = [];
  private resize: ResizeObserver;
  private closed = false;
  private framed = false;
  private latest?: SceneData;

  constructor(
    private holder: HTMLElement,
    onError: (message: string) => void,
  ) {
    this.scene.background = new T.Color(0x111a20);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    this.renderer.domElement.setAttribute("aria-label", "ロボットの実測姿勢、机、左右EEの指令軌跡");
    this.holder.append(this.renderer.domElement);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.minDistance = 0.2;
    this.controls.maxDistance = 6;
    this.controls.addEventListener("change", this.draw);
    this.home();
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
    for (const color of [0xffa557, 0x57d5e0]) {
      for (const [opacity, order] of [
        [0.35, 1],
        [1, 2],
        [1, 3],
      ]) {
        const mat = new T.LineBasicMaterial({ color, opacity, transparent: true, depthTest: false });
        const line = new T.Line(new T.BufferGeometry(), mat);
        line.renderOrder = order + 2;
        this.scene.add(line);
        this.lines.push(line);
      }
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
    const target = new T.Vector3(0.17, 0.03, -0.36),
      out = new T.Vector3(1, -1, 0.68).normalize();
    let distance = 2.8;
    if (this.robot.visible && this.desk.visible) {
      const bounds = new T.Box3().setFromObject(this.robot).union(new T.Box3().setFromObject(this.desk));
      bounds.getCenter(target);
      const right = new T.Vector3(0, 0, 1).cross(out).normalize(),
        up = out.clone().cross(right);
      const tan = Math.tan(T.MathUtils.degToRad(this.camera.fov / 2));
      distance = 0;
      for (const x of [bounds.min.x, bounds.max.x])
        for (const y of [bounds.min.y, bounds.max.y]) {
          for (const z of [bounds.min.z, bounds.max.z]) {
            const v = new T.Vector3(x, y, z).sub(target);
            distance = Math.max(
              distance,
              v.dot(out) +
                1.06 *
                  Math.max(Math.abs(v.dot(right)) / (tan * this.camera.aspect), Math.abs(v.dot(up)) / tan),
            );
          }
        }
    }
    this.camera.position.copy(target).addScaledVector(out, distance);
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
  showObservation(data?: PerceptionData) {
    if (data) this.observation.set(data);
    else this.observation.clear();
    this.hasCloud = !!data?.cloud?.count;
    this.updateDeskMaterial();
    this.draw();
  }
  showLayers(points: boolean, markers: boolean) {
    this.observation.points.visible = points;
    this.observation.markers.visible = markers;
    this.updateDeskMaterial();
    this.draw();
  }
  clear() {
    this.latest = undefined;
    this.robot.visible = false;
    this.desk.visible = false;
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
    this.robot.visible = true;
    this.desk.matrix.copy(deskPoseFromAnchor(data.table));
    this.desk.matrixWorldNeedsUpdate = true;
    this.desk.visible = true;
    const actual = kin.ee(matrices);
    for (const side of [0, 1] as const) {
      const target = data.targets[side],
        marker = this.markers[side]!;
      marker.visible = !!target;
      if (target) marker.position.set(...target);
      const paths: XYZ[][] = [
        data.plan.map((p) => p[side]),
        data.trail.map((p) => p[side]),
        target ? [actual[side], target] : [],
      ];
      paths.forEach((points, k) => {
        const line = this.lines[side * 3 + k]!;
        line.visible = points.length > 1;
        if (!line.visible) return;
        const positions = new Float32Array(points.length * 3);
        points.forEach((p, i) => positions.set(p, i * 3));
        const geo = new T.BufferGeometry();
        geo.setAttribute("position", new T.BufferAttribute(positions, 3));
        line.geometry.dispose();
        line.geometry = geo;
      });
    }
    if (!this.framed) {
      this.framed = true;
      this.home();
    }
    this.draw();
  }
  private draw = () => {
    if (!this.closed) this.renderer.render(this.scene, this.camera);
  };
  dispose() {
    this.closed = true;
    this.resize.disconnect();
    this.controls.dispose();
    this.observation.clear();
    dispose(this.scene);
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
  }
}
