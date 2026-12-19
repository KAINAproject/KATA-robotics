const assert = require("node:assert/strict");
const test = require("node:test");
const { Matrix4, PerspectiveCamera, Vector3 } = require("three");

require("./register-ts.js");
const { deskPoseFromAnchor, tabletopView } = require("../src/model.ts");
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
    assert.equal(pose.elements[14], -0.445);
    const forward = new Vector3(expectedWidth.y, -expectedWidth.x, 0).normalize();
    const pillarFront = Math.max(...[-0.05, 0.05].flatMap(x =>
      [0, 0.1].map(y => forward.dot(new Vector3(x, y, 0)))));
    const rimFront = Math.min(...[0, -0.025].map(z =>
      forward.dot(new Vector3(0, 0.30, z).applyMatrix4(pose))));
    assert.ok(Math.abs(rimFront - pillarFront) < 1e-10);
  }
});

test("the operator home view frames the tabletop and keeps its four corners in a narrow panel", () => {
  const center = new Vector3(0.43, 0.04, -0.445);
  const desk = new Matrix4().makeTranslation(center.x, center.y, center.z);
  // Sharp corners before the GLB's 50 mm rounding, as fractions of the reference canvas.
  const corners = [
    [-0.30, -0.45, 0.19, 0.65], [-0.30, 0.45, 0.62, 0.40],
    [0.30, 0.45, 0.93, 0.55], [0.30, -0.45, 0.51, 0.98],
  ];
  for (const aspect of [1402 / 969, 0.75, 2]) {
    const camera = new PerspectiveCamera(34, aspect, 0.015, 12);
    camera.up.set(0, 0, 1);
    const { position, target } = tabletopView(desk, aspect);
    camera.position.copy(position);
    camera.lookAt(target);
    camera.updateMatrixWorld();
    for (const [x, y, expectedX, expectedY] of corners) {
      const point = new Vector3(x, y, 0).add(center).project(camera);
      const u = (point.x + 1) / 2, v = (1 - point.y) / 2;
      assert.ok(u > 0 && u < 1 && v > 0 && v < 1, `table corner outside the panel at aspect ${aspect}`);
      if (aspect === 1402 / 969) {
        assert.ok(Math.abs(u - expectedX) < 0.02 && Math.abs(v - expectedY) < 0.02);
      }
    }
  }
});

test("the tatami covers the measured tabletop and rim, with its patterned ends along the 900 mm axis", async () => {
  const { GLTFLoader } = await import("three/examples/jsm/loaders/GLTFLoader.js");
  const { Texture, SRGBColorSpace } = require("three");
  const { applyTatami } = require("../src/tatami.ts");
  const bytes = Buffer.from(DESK_GLB_BASE64, "base64");
  const { scene } = await new GLTFLoader().parseAsync(
    bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), "",
  );
  const top = scene.getObjectByName("Top_R50_thickness25");
  const leg = scene.getObjectByName("Leg_-380_-230");
  const original = top.material;
  const geometry = top.geometry;
  const position = geometry.getAttribute("position"), normal = geometry.getAttribute("normal");
  const fabric = new Texture();
  applyTatami(scene, fabric);
  assert.equal(top.geometry.getAttribute("position"), position);
  assert.equal(top.material[0].map, fabric);
  assert.equal(fabric.colorSpace, SRGBColorSpace);
  assert.equal(top.material[1], original);
  assert.equal(leg.material, original);

  const uv = geometry.getAttribute("uv");
  const [mat, underside] = geometry.groups;
  assert.deepEqual([mat.materialIndex, underside.materialIndex], [0, 1]);
  assert.ok(mat.count > 0 && underside.count > 0);
  assert.equal(mat.count + underside.count, position.count);
  for (let i = 0; i < geometry.index.count; i++) {
    const vertex = geometry.index.getX(i);
    assert.equal(i < mat.count, normal.getY(vertex) > -0.999);
    if (normal.getY(vertex) > 0.999) {
      assert.ok(Math.abs(uv.getX(vertex) - (position.getX(vertex) / .9 + .5)) < 1e-6);
      assert.ok(Math.abs(uv.getY(vertex) - (.5 - position.getZ(vertex) / .6)) < 1e-6);
    }
  }
});
