// Sample exactly the centered, metric, Z-up meshes displayed by the operator panel.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Box3, Group, Triangle, Vector3 } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

const dir = fileURLToPath(new URL("../models/", import.meta.url));
const tools = new URL("../../library/operator-tools/", import.meta.url);
const catalog = JSON.parse(readFileSync(new URL("catalog.json", tools)));
const models = {};
for (const name of readdirSync(dir).filter(n => n.endsWith(".glb")).sort()) {
  const id = name.replace(/^SAM3D_\d+_|\.glb$/g, "");
  if (!catalog[id]) continue;
  const bytes = readFileSync(dir + name);
  const gltf = await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), "");
  const upright = new Group();
  upright.rotation.x = Math.PI / 2;
  upright.add(gltf.scene);
  const bounds = new Box3().setFromObject(upright, true);
  const center = bounds.getCenter(new Vector3()), size = bounds.getSize(new Vector3());
  const metric = catalog[id].size_m;
  const footprint = Math.max(metric[0], metric[1]) / Math.max(size.x, size.y);
  const scale = new Vector3(footprint, footprint, metric[2] / size.z);
  const triangles = [], areas = [];
  let area = 0;
  upright.traverse(node => {
    if (!node.isMesh) return;
    const geometry = node.geometry, positions = geometry.getAttribute("position");
    const point = i => new Vector3().fromBufferAttribute(positions, geometry.index?.getX(i) ?? i)
      .applyMatrix4(node.matrixWorld).sub(center).multiply(scale);
    for (let i = 0; i < (geometry.index?.count ?? positions.count); i += 3) {
      const tri = new Triangle(point(i), point(i+1), point(i+2));
      area += tri.getArea();
      areas.push(area);
      triangles.push(tri);
    }
  });
  const samples = [];
  let index = 0;
  for (let i = 0; i < 1024; ++i) {
    const target = (i + 0.5) * area / 1024;
    while (areas[index] < target) ++index;
    const tri = triangles[index], r = Math.sqrt(((i+1)*0.75487766625)%1), v = ((i+1)*0.56984029099)%1;
    const pt = tri.a.clone().multiplyScalar(1-r).addScaledVector(tri.b, r*(1-v)).addScaledVector(tri.c, r*v);
    samples.push(pt.toArray().map(x => Math.round(x * 100000)));
  }
  models[id] = { glb_sha256: createHash("sha256").update(bytes).digest("hex"), size_m: metric, points: samples };
}
writeFileSync(new URL("pose-models.json", tools), JSON.stringify({ unit_m: 0.00001, models }) + "\n");
