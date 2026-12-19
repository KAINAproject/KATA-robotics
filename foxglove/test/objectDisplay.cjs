const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const { Box3, Vector3 } = require("three");
require("./register-ts.js");
require.extensions[".glb"] = (module, filename) => {
  module.exports = { default: "data:model/gltf-binary;base64," + fs.readFileSync(filename).toString("base64") };
};
const { displayLayers, FONT_SIZE_PERCENTAGES, savedFontSizePercent } = require("../src/types.ts");
const { loadTool, observedBounds, placeTool, toolFor, disposeTool } = require("../src/toolModels.ts");
const { ObservationLayer } = require("../src/observations.ts");

const cup = {
  id: "right_cup", label: "カップ（右側）", position_m: [0.36, -0.24, -0.40],
  bounds_m: [[0.305, -0.30, -0.424], [0.415, -0.18, -0.376]], planning_position_m: [3, 4, 5],
};

test("all eleven color meshes load and fit the measured bounds around the observed center", async () => {
  const ids = ["kettle", "gotoku", "black_bowl", "tea_caddy", "tea_whisk", "whisk_rest", "tea_cloth",
    "tea_bowl", "tea_scoop", "scoop_rest", "round_tray"];
  const assets = ids.map(id => toolFor({ id, label: id }));
  assert.equal(new Set(assets).size, 11);
  assert.equal(toolFor(cup), assets[7]);
  assert.equal(toolFor({ id: "handover_cup", label: "カップ（受け渡し）" }), assets[7]);
  assert.equal(toolFor({ id: "instance-2", label: "茶筅直し" }), assets[5]);
  assert.equal(toolFor({ id: "missing", label: "その他" }), undefined);
  const measured = observedBounds(cup);
  assert.equal(observedBounds({ ...cup, bounds_m: undefined }), undefined);
  assert.equal(observedBounds({ ...cup, bounds_m: [[0,0,0],[1,0,1]] }), undefined);
  for (const asset of assets) {
    const model = await loadTool(asset);
    let triangles = 0;
    model.template.traverse(node => {
      if (node.isMesh) {
        assert.ok(node.geometry.getAttribute("color"));
        triangles += node.geometry.index.count / 3;
      }
    });
    assert.ok(triangles > 0 && triangles < 37000);
    const instance = placeTool(model, cup, measured);
    const box = new Box3().setFromObject(instance, true);
    assert.ok(box.getCenter(new Vector3()).distanceTo(new Vector3(...cup.position_m)) < 1e-6);
    const size = box.getSize(new Vector3()), limits = measured.getSize(new Vector3());
    for (const dim of ["x","y","z"]) assert.ok(size[dim] > 0 && size[dim] <= limits[dim] + 1e-6);
    assert.equal(instance.scale.x, instance.scale.y);
    assert.equal(instance.scale.x, instance.scale.z);
    if (asset === assets[7]) {
      assert.ok(size.z < size.x * 0.5, "legacy position-only tea bowl stays upright");
      const measured = { ...cup, model_size_m:[.112,.118,.048], orientation_xyzw:[0,0,0,1] };
      const fitted = placeTool(model, measured, observedBounds(cup));
      const dim = new Box3().setFromObject(fitted, true).getSize(new Vector3());
      assert.ok(Math.abs(dim.z-.048)<1e-6 && Math.abs(Math.max(dim.x,dim.y)-.118)<1e-6);
    }
    disposeTool(model);
  }
});

test("mode switches and pending loads honor the current observation and panel lifetime", async () => {
  global.document = { createElement: () => ({
    getContext: () => ({ measureText: () => ({ width: 90 }), fillRect() {}, fillText() {} }),
  }) };
  const tick = () => new Promise(resolve => setImmediate(resolve));
  let status;
  const layer = new ObservationLayer(() => {}, msg => { status = msg; });
  try {
    layer.setMode("models");
    assert.equal(status, "物体の認識位置を待っています");
    layer.setObjects([cup]);
    layer.setObjects([]);
    await tick();
    assert.equal(layer.markers.children.length, 0);
    layer.setObjects([cup]);
    for (let i = 0; i < 30 && status === "GLBを読み込み中"; i++) await tick();
    assert.match(status, /姿勢は未推定/);
    const [glyph, ,model] = layer.markers.children[0].children;
    assert.equal(glyph.visible, false);
    assert.equal(model.visible, true);
    const group = layer.markers.children[0];
    const dx = .14;
    layer.setObjects([{ ...cup, position_m: [cup.position_m[0]+dx,...cup.position_m.slice(1)],
      bounds_m: cup.bounds_m.map(p => [p[0]+dx,...p.slice(1)]) }]);
    assert.equal(layer.markers.children[0], group);
    assert.ok(group.children[2] === model, "pose updates reuse the loaded GLB");
    assert.equal(group.position.x, cup.position_m[0]+dx);
    assert.deepEqual(model.position.toArray(), [0,0,0]);
    const q = [0, Math.sqrt(.5), 0, Math.sqrt(.5)];
    layer.setObjects([{...cup, orientation_xyzw:q, orientation_source:"hand_estimate", orientation_constraint:"axis_only"}]);
    assert.ok(group.children[2] === model, "pose updates reuse the loaded GLB");
    assert.ok(new Vector3(0,0,1).applyQuaternion(model.quaternion).distanceTo(new Vector3(1,0,0)) < 1e-8);
    assert.match(status, /手首から推定/);
    layer.setObjects([{...cup, orientation_xyzw:[0,0,0,0]}]);
    assert.ok(Math.abs(model.quaternion.w - q[3]) < 1e-8, "invalid orientation keeps the previous attitude");
    layer.setObjects([cup]);
    assert.match(status, /姿勢は未推定/);
    layer.setMode("markers");
    assert.equal(glyph.visible, true);
    assert.equal(model.visible, false);
    layer.setMode("off");
    assert.equal(layer.markers.visible, false);
    assert.equal(layer.points.visible, true);
    layer.setObjects([{ ...cup, id:"unknown", label:"未知の物体" }]);
    layer.setMode("models");
    assert.match(status, /位置マーカー/);
    assert.equal(layer.markers.children[0].children[0].visible, true);
    layer.setObjects([{ ...cup, bounds_m: undefined }]);
    assert.match(status, /位置マーカー/);
    layer.setObjects([cup]);
  } finally {
    layer.dispose();
    delete global.document;
  }
  await tick();
  assert.equal(layer.markers.children.length, 0);
});

test("the kettle GLB rotates about its measured body, including the first asynchronous load", async () => {
  const spec = require("../../library/operator-tools/catalog.json").kettle;
  const xy = .112 / (spec.body_radii_m[0] + spec.body_radii_m[1]);
  const scales = [xy, xy, .049 / spec.body_radii_m[2]];
  const anchor = spec.body_center_m.map((v, i) => v * scales[i]);
  const obj = {
    id: "kettle", label: "やかん", landmark: "body_center", position_m: [.553294782, .237785518, -.342805230],
    bounds_m: [[.497, .181, -.392], [.610, .294, -.294]],
    model_size_m: spec.size_m.map((v, i) => v * scales[i]), model_anchor_m: anchor,
  };
  const model = await loadTool(toolFor(obj));
  const centered = placeTool(model, { ...obj, position_m: [0, 0, 0], model_anchor_m: undefined }, observedBounds(obj));
  centered.updateMatrixWorld(true);
  const bodyInAsset = centered.children[0].worldToLocal(new Vector3(...anchor));
  global.document = { createElement: () => ({
    getContext: () => ({ measureText: () => ({ width: 90 }), fillRect() {}, fillText() {} }),
  }) };
  let status;
  const layer = new ObservationLayer(() => {}, msg => { status = msg; });
  try {
    layer.setMode("models");
    layer.setObjects([obj]);
    const group = layer.markers.children[0];
    for (let i = 0; i < 50 && group.children.length < 3; i++)
      await new Promise(resolve => setImmediate(resolve));
    const instance = group.children[2];
    assert.ok(instance);
    for (const q of [undefined, [.5, .5, .5, .5]]) {
      layer.setObjects([{ ...obj, orientation_xyzw: q }]);
      group.updateMatrixWorld(true);
      const body = instance.children[0].localToWorld(bodyInAsset.clone());
      assert.ok(body.distanceTo(new Vector3(...obj.position_m)) < 1e-8);
      assert.equal(group.children[0].visible, true, "the depth landmark stays visible on the GLB");
      assert.equal(group.children[2], instance);
    }
    assert.match(status, /注ぎ口の向きは未確定/);
    layer.setObjects([{ ...obj, orientation_xyzw: [.5,.5,.5,.5], orientation_constraint: "full", orientation_source: "depth_spout" }]);
    assert.doesNotMatch(status, /未確定|未計測/);
    const edge = layer.visuals[0].outlines[0];
    assert.equal(edge.material.color.getHex(), 0x44ef83);
    const original = edge.parent.material;
    for (const partial of [{ orientation_xyzw: [0,0,0,1], orientation_constraint: "ambiguous" }, {},
                           { orientation_source: "last_seen", orientation_constraint: "full", orientation_xyzw: [0,0,0,1] }]) {
      layer.setObjects([{ ...obj, ...partial }]);
      assert.deepEqual(instance.quaternion.toArray(), [.5,.5,.5,.5]);
      assert.equal(edge.material.color.getHex(), 0xffd54a);
      assert.equal(edge.parent.material, original);
    }
    layer.setObjects([{ ...obj, orientation_xyzw: [0,0,0,1], orientation_constraint: "full", orientation_source: "depth_spout" }]);
    assert.equal(edge.material.color.getHex(), 0x44ef83);
    assert.equal(instance.quaternion.w, 1);
    assert.equal(group.children[2], instance);
  } finally {
    layer.dispose();
    disposeTool(model);
    delete global.document;
  }
});

test("lost positions turn red while visible positions with unknown headings stay yellow", async () => {
  global.document = { createElement: () => ({
    getContext: () => ({ measureText: () => ({ width: 90 }), fillRect() {}, fillText() {} }),
  }) };
  const layer = new ObservationLayer(() => {}, () => {});
  try {
    const tools = ["tea_cloth", "tea_whisk", "kettle", "black_bowl", "tea_bowl"].map(id =>
      ({ ...cup, id, label: id, position_source: "observed", orientation_constraint: "ambiguous" }));
    layer.setObjects(tools);
    assert.equal(layer.markers.children.length, tools.length);
    layer.setObjects(tools.map((o, i) => ({ ...o, position_source:
      ["last_seen", "hand_estimate", "last_estimate", "observed", "observed"][i],
      position_recognized: i === 3 ? false : undefined })));
    for (let i = 0; i < 80 && layer.visuals.some(v => !v.model); i++) await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(layer.visuals.map(v => v.outlines[0].material.color.getHex()),
      [0xff4848, 0xff4848, 0xff4848, 0xff4848, 0xffd54a]);
    assert.equal(layer.markers.children.length, tools.length);
    layer.setMode("markers");
    layer.setObjects(tools.map(o => ({ ...o, position_recognized: false })));
    assert.equal(layer.markers.children.length, tools.length);
    for (const view of layer.visuals) {
      assert.equal(view.outlines[0].material.color.getHex(), 0xff4848);
      for (const item of view.glyph.children) assert.equal(item.material.color.getHex(), 0xff4848);
    }
    layer.setObjects(tools);
    assert.ok(layer.visuals.every(v => v.outlines[0].material.color.getHex() === 0xffd54a));
    layer.setObjects(tools.map(o => ({ ...o, orientation_xyzw: [0,0,0,1], orientation_constraint: "full" })));
    assert.ok(layer.visuals.every(v => v.outlines[0].material.color.getHex() === 0x44ef83));
  } finally {
    layer.dispose();
    delete global.document;
  }
});

test("layout state restores independent cloud and object choices, including old layouts", () => {
  assert.deepEqual(displayLayers({}), { cloud: true, objects: "models" });
  assert.deepEqual(displayLayers({ layers: { cloud: false, objects: "models" } }), { cloud: false, objects: "models" });
  assert.equal(displayLayers({ layers: { objects: "markers" } }).objects, "markers");
  assert.deepEqual(displayLayers({ layers: { cloud: true, objects: "off" } }), { cloud: true, objects: "off" });
  assert.deepEqual(displayLayers({ layers: { cloud: 0, objects: "broken" } }), { cloud: true, objects: "models" });
});

test("the inference font size restores a supported percentage and defaults to 100% for older layouts", () => {
  for (const percent of FONT_SIZE_PERCENTAGES) {
    assert.equal(savedFontSizePercent({ fontSizePercent: percent }), percent);
  }
  for (const initial of [undefined, null, { layers: { cloud: false } }, { fontSizePercent: "150" }, { fontSizePercent: -5 }]) {
    assert.equal(savedFontSizePercent(initial), 100);
  }
});
