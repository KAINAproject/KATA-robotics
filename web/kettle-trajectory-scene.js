import * as THREE from "three";
import {OrbitControls} from "/trajectory-assets/OrbitControls.js";
import {TransformControls} from "/trajectory-assets/TransformControls.js";

const colors = {current: 0x627381, draft: 0x147957, seat: 0xae651b, waypoint: 0x4076a3};
const position = xyz => new THREE.Vector3(...xyz).multiplyScalar(.001);

export class KettleTrajectoryScene {
  constructor(holder, onSelect, onTranslate, onStatus) {
    this.holder = holder;
    this.onSelect = onSelect;
    this.links = new Map();
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xeaf2ee);
    this.camera = new THREE.PerspectiveCamera(39, 1, .02, 12);
    this.camera.up.set(0, 0, 1);
    this.renderer = new THREE.WebGLRenderer({antialias: true});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    holder.append(this.renderer.domElement);
    const canvas = this.renderer.domElement;
    canvas.setAttribute("aria-label", "KAINA Metal v4と左手のEE軌道");

    const key = new THREE.DirectionalLight(0xfff6e9, 2.1);
    key.position.set(1.2, -.6, 1.6);
    const fill = new THREE.HemisphereLight(0xffffff, 0x82948f, 2.1);
    const grid = new THREE.GridHelper(1.6, 16, 0xa4b8ad, 0xcddbd3);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(.30, .08, -.44);
    this.scene.add(fill, key, grid, new THREE.AxesHelper(.10));

    this.handle = new THREE.Object3D();
    this.gizmo = new TransformControls(this.camera, canvas);
    this.gizmo.setMode("translate");
    this.gizmo.setSpace("world");
    this.gizmo.setSize(.60);
    this.scene.add(this.handle, this.gizmo);
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.minDistance = .24;
    this.orbit.maxDistance = 4;
    this.orbit.addEventListener("change", () => this.draw());
    this.gizmo.addEventListener("change", () => this.draw());
    this.gizmo.addEventListener("dragging-changed", event => { this.orbit.enabled = !event.value; });
    let dragStart;
    this.gizmo.addEventListener("mouseDown", () => { dragStart = this.handle.position.clone(); });
    this.gizmo.addEventListener("mouseUp", () => {
      if (dragStart && !this.handle.position.equals(dragStart)) {
        onTranslate(this.selected, this.handle.position.clone().sub(dragStart).multiplyScalar(1000).toArray());
      }
      dragStart = undefined;
    });

    const savedStyle = new THREE.LineDashedMaterial({color: colors.current, dashSize: .009, gapSize: .005, depthTest: false});
    const editStyle = new THREE.LineBasicMaterial({color: colors.draft, depthTest: false});
    this.paths = [savedStyle, editStyle].map((material, i) => {
      const line = new THREE.Line(new THREE.BufferGeometry(), material);
      line.renderOrder = 2 + i;
      this.scene.add(line);
      return line;
    });
    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    this.cursor = this.makeMarker(colors.draft, .006);
    this.cursor.visible = false;
    this.scene.add(this.cursor);
    this.pointGeometry = new THREE.SphereGeometry(.009, 14, 10);

    let pointerStart;
    canvas.addEventListener("pointerdown", event => { pointerStart = [event.clientX, event.clientY]; });
    canvas.addEventListener("pointerup", event => {
      if (!pointerStart || Math.hypot(event.clientX-pointerStart[0], event.clientY-pointerStart[1]) > 5
          || this.gizmo.axis || !this.trace) return;
      this.pick(event);
    });
    new ResizeObserver(() => {
      const {clientWidth: width, clientHeight: height} = holder;
      if (!width || !height) return;
      this.camera.aspect = width / height;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(width, height, false);
      this.draw();
    }).observe(holder);
    this.home();
    this.load().then(() => onStatus()).catch(() => onStatus("STLモデルを読み込めませんでした。"));
  }

  async load() {
    const response = await fetch("/trajectory-assets/robot.json");
    if (!response.ok) throw new Error("KAINA robot geometry unavailable");
    const asset = await response.json();
    const meshes = new Map();
    const surface = {metalness: .18, roughness: .67, side: THREE.DoubleSide};
    const metal = new THREE.MeshStandardMaterial({...surface, color: 0x9eabb4});
    const left = new THREE.MeshStandardMaterial({...surface, color: 0x8ea99d});
    for (const link of asset.links) {
      const group = new THREE.Group();
      group.matrixAutoUpdate = false;
      for (const item of link.visuals) {
        if (!meshes.has(item.mesh)) {
          const data = asset.meshes[item.mesh];
          const geometry = new THREE.BufferGeometry();
          geometry.setAttribute("position", new THREE.Float32BufferAttribute(data.positions, 3));
          geometry.setIndex(data.indices);
          geometry.computeVertexNormals();
          meshes.set(item.mesh, geometry);
        }
        const mesh = new THREE.Mesh(meshes.get(item.mesh), link.name.startsWith("L_") ? left : metal);
        mesh.position.set(...item.xyz);
        mesh.rotation.set(...item.rpy, "ZYX");
        group.add(mesh);
      }
      group.visible = false;
      this.links.set(link.name, group);
      this.scene.add(group);
    }
    this.showFrame(this.frame, this.selected);
  }

  home() {
    const center = new THREE.Vector3(.36, .06, -.21);
    this.orbit.target.copy(center);
    this.camera.position.copy(center).add(new THREE.Vector3(.90, -.98, .57));
    this.orbit.update();
    this.draw();
  }

  makeMarker(color, radius) {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 14, 10),
      new THREE.MeshBasicMaterial({color, depthTest: false}));
    mesh.renderOrder = 4;
    return mesh;
  }

  update(report) {
    this.trace = report.draft;
    this.positions = this.trace.points_mm.map(position);
    const encoded = this.trace.robot.positions_and_quaternions;
    const raw = Uint8Array.from(atob(encoded), ch => ch.charCodeAt(0));
    this.poses = new Float32Array(raw.buffer);
    for (const [line, points] of this.paths.map((line, i) => [line, i ? this.positions : report.current.points_mm.map(position)])) {
      line.geometry.dispose();
      line.geometry = new THREE.BufferGeometry().setFromPoints(points);
      line.computeLineDistances();
    }
    for (const marker of [...this.markers.children]) {
      this.markers.remove(marker);
      marker.material.dispose();
    }
    const editable = [
      {key: "seat", frame: this.trace.seated, color: colors.seat},
      {key: "hover", frame: this.trace.hover, color: colors.waypoint},
      ...this.trace.waypoints.map(p => ({key: String(p.progress), frame: p.frame, color: colors.waypoint}))
    ];
    for (const point of editable) {
      const marker = new THREE.Mesh(this.pointGeometry, new THREE.MeshBasicMaterial({color: point.color, depthTest: false}));
      marker.position.copy(this.positions[point.frame]);
      marker.renderOrder = 5;
      marker.userData = point;
      this.markers.add(marker);
    }
  }

  showFrame(frame, selected) {
    this.frame = frame;
    this.selected = selected;
    if (!this.trace || frame === undefined) return;
    this.cursor.visible = true;
    this.cursor.position.copy(this.positions[frame]);
    const names = this.trace.robot.links;
    const translation = new THREE.Vector3();
    const rotation = new THREE.Quaternion();
    const scale = new THREE.Vector3(1, 1, 1);
    names.forEach((name, i) => {
      const link = this.links.get(name);
      if (!link) return;
      const offset = (frame * names.length + i) * 7;
      translation.fromArray(this.poses, offset);
      rotation.fromArray(this.poses, offset + 3);
      link.matrix.compose(translation, rotation, scale);
      link.matrixWorldNeedsUpdate = true;
      link.visible = true;
    });
    const marker = this.markers.children.find(item => item.userData.key === selected);
    if (marker && !this.gizmo.dragging) {
      this.handle.position.copy(marker.position);
      this.gizmo.showX = this.gizmo.showY = selected !== "hover";
      this.gizmo.attach(this.handle);
    } else if (!this.gizmo.dragging) {
      this.gizmo.detach();
    }
    this.draw();
  }

  pick(event) {
    const bounds = this.renderer.domElement.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width * 2 - 1;
    const y = 1 - (event.clientY - bounds.top) / bounds.height * 2;
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(x, y), this.camera);
    const point = ray.intersectObjects(this.markers.children)[0]?.object;
    if (point) {
      this.onSelect(point.userData.frame, point.userData.key);
      return;
    }
    const projected = new THREE.Vector3();
    let frame, distance = 13;
    this.positions.forEach((position, index) => {
      projected.copy(position).project(this.camera);
      const d = Math.hypot((projected.x-x)*bounds.width/2, (projected.y-y)*bounds.height/2);
      if (d < distance) { distance = d; frame = index; }
    });
    if (frame !== undefined) this.onSelect(frame, "");
  }

  draw() {
    this.renderer.render(this.scene, this.camera);
  }
}
