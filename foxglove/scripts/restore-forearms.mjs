// Run after bundling the v4 URDF: node scripts/restore-forearms.mjs /path/to/KainaAssets
// The complete CAD surfaces and damaged v4 STLs share mesh coordinates (mm).
// Keep v4's link transforms, joint axes and all other meshes exactly as supplied.
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync, gunzipSync } from "node:zlib";
import { MeshoptSimplifier } from "meshoptimizer";
import { BufferGeometry, BufferAttribute } from "three";
import { mergeVertices, toCreasedNormals } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";

const source = process.argv[2];
if (!source) throw new Error("Pass the path to the KainaAssets Git checkout");
const revision = "99c42e917bf35e93b0d07632fd2cef3ff4b3ed21";
const path = new URL("../src/assets/robotAsset.ts", import.meta.url);
const code = readFileSync(path, "utf8");
const encoded = code.match(/ROBOT_ASSET_GZIP = "([^"]+)"/)[1];
const asset = JSON.parse(gunzipSync(Buffer.from(encoded, "base64")));
if (asset.name !== "KAINA_metal_v4") throw new Error("Expected KAINA_metal_v4");

await MeshoptSimplifier.ready;
for (const side of ["R", "L"]) {
  const key = side + "_forearm_ver.6.stl";
  if (!asset.meshes[key]) throw new Error("Missing " + key);
  const stl = execFileSync("git", ["-C", source, "show", revision + ":KAINA_joint_v3.0/meshes/" + side + "_forearm.stl"],
    { maxBuffer: 32 * 1024 * 1024 });
  const vertices = new STLLoader().parse(stl.buffer.slice(stl.byteOffset, stl.byteOffset + stl.byteLength)).attributes.position.array;
  // Weld face corners at micrometre precision before collapsing edges.
  const welded = new Map(), xyz = [], faces = new Uint32Array(vertices.length / 3);
  for (let i = 0; i < faces.length; i++) {
    const point = [0, 1, 2].map(j => Math.round(vertices[i * 3 + j] * 1000));
    const id = point.join(",");
    if (!welded.has(id)) {
      welded.set(id, welded.size);
      xyz.push(...point);
    }
    faces[i] = welded.get(id);
  }
  const points = Float32Array.from(xyz);
  const [indices] = MeshoptSimplifier.simplify(faces, points, 3, 38000 * 3, .0025);
  // Split sharp edges once at export. Three can then smooth the round hubs
  // without blending their normals into the flat mounting plates.
  const mesh = new BufferGeometry();
  mesh.setAttribute("position", new BufferAttribute(points, 3));
  mesh.setIndex(new BufferAttribute(indices, 1));
  const result = mergeVertices(toCreasedNormals(mesh, Math.PI / 5), .001);
  const positions = Array.from(result.attributes.position.array, value => value / 1e6);
  asset.meshes[key] = { positions, indices: Array.from(result.index.array) };
  console.log(key, positions.length / 3, "vertices,", result.index.count / 3, "triangles");
}
const payload = gzipSync(JSON.stringify(asset), { level: 9 }).toString("base64");
writeFileSync(path, code.replace(encoded, payload));
