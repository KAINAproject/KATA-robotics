const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const ts = require("typescript");
const { Matrix4, Vector3 } = require("three");

// Load the very same TypeScript transform and embedded GLB that the panel renders.
require.extensions[".ts"] = (module, filename) => {
  const source = fs.readFileSync(filename, "utf8");
  const js = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 },
  });
  module._compile(js.outputText, filename);
};
const { deskPoseFromAnchor } = require("../src/model.ts");
const { DESK_GLB_BASE64 } = require("../src/assets/deskAsset.ts");

test("the actual 900 mm tabletop edge follows the lateral anchor axis at any yaw or tilt", () => {
  const bytes = Buffer.from(DESK_GLB_BASE64, "base64");
  const doc = JSON.parse(bytes.subarray(20, 20 + bytes.readUInt32LE(12)));
  const top = doc.nodes.find((node) => node.name.startsWith("Top_"));
  const accessor = doc.accessors[doc.meshes[top.mesh].primitives[0].attributes.POSITION];
  const extent = accessor.max.map((v, i) => v - accessor.min[i]);
  assert.ok(Math.abs(extent[0] - 0.9) < 1e-6);
  assert.ok(Math.abs(extent[2] - 0.6) < 1e-6);
  for (const anchor of [
    new Matrix4(),
    new Matrix4().makeRotationZ(0.41).multiply(new Matrix4().makeRotationX(0.2)),
  ]) {
    anchor.setPosition(0.43, 0.04, -0.445);
    const rowMajor = anchor.clone().transpose().toArray();
    const pose = deskPoseFromAnchor([0, 4, 8, 12].map((i) => rowMajor.slice(i, i + 4)));
    const expectedWidth = new Vector3(0, 1, 0).transformDirection(anchor);
    const expectedUp = new Vector3(0, 0, 1).transformDirection(anchor);
    assert.ok(new Vector3(1, 0, 0).transformDirection(pose).distanceTo(expectedWidth) < 1e-10);
    assert.ok(new Vector3(0, 0, 1).transformDirection(pose).distanceTo(expectedUp) < 1e-10);
    assert.ok(new Vector3().setFromMatrixPosition(pose).distanceTo(new Vector3(0.43, 0.04, -0.445)) < 1e-10);
  }
});
