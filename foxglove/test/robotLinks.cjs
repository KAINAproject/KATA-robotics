const assert = require("node:assert/strict");
const test = require("node:test");
const { gunzipSync } = require("node:zlib");
const { Raycaster, Vector3 } = require("three");
require("./register-ts.js");
const { ROBOT_ASSET_GZIP } = require("../src/assets/robotAsset.ts");
const { robotLinks } = require("../src/robotLinks.ts");

const asset = JSON.parse(gunzipSync(Buffer.from(ROBOT_ASSET_GZIP, "base64")));
const links = robotLinks(asset);

for (const side of ["R", "L"]) {
  const name = side + "_forearm_ver.6";
  const arm = links.get(name);
  const { positions, indices } = asset.meshes[name + ".stl"];

  test(name + " has no open triangle boundaries after simplification", () => {
    // Sharp creases split vertex indices. Match corners by position, and
    // count oriented edges so that touching closed parts are allowed.
    const points = new Map(), ids = [];
    for (let i = 0; i < positions.length; i += 3) {
      const key = positions.slice(i, i + 3).join(",");
      if (!points.has(key)) points.set(key, points.size);
      ids.push(points.get(key));
    }
    const balance = new Map();
    for (let i = 0; i < indices.length; i += 3) {
      for (let j = 0; j < 3; j++) {
        const a = ids[indices[i + j]], b = ids[indices[i + (j + 1) % 3]];
        const edge = Math.min(a, b) * points.size + Math.max(a, b);
        balance.set(edge, (balance.get(edge) ?? 0) + Math.sign(b - a));
      }
    }
    assert.ok([...balance.values()].every(n => n === 0));
    assert.ok(indices.length / 3 <= 40000);
  });

  test(name + " renders the CAD servo faces and open wrist fork", () => {
    arm.updateMatrixWorld(true);
    assert.equal(arm.children.length, 1);
    const [mesh] = arm.children;
    assert.equal(mesh.geometry.index.count, indices.length);
    assert.equal(mesh.material.transparent, false);
    assert.equal(mesh.material.opacity, 1);
    assert.ok(mesh.material.depthTest && mesh.material.depthWrite);
    // Cast only as far as the centreline so the opposite wall cannot hide a hole.
    for (const sign of [-1, 1]) {
      const fromX = (y, z) => new Raycaster(new Vector3(sign * .1, y, z),
        new Vector3(-sign, 0, 0), 0, .1).intersectObject(arm);
      for (const z of [.018, .043, .068]) {
        for (const y of [-.016, .016]) assert.ok(fromX(y, z)[0]?.distance < .065);
      }
      assert.ok(fromX(0, .110)[0]?.distance < .08);
      assert.equal(fromX(0, .155).length, 0);
      const plate = new Raycaster(new Vector3(0, sign * .1, .155), new Vector3(0, -sign, 0), 0, .1);
      assert.ok(plate.intersectObject(arm)[0]?.distance < .07);
    }
  });
}
