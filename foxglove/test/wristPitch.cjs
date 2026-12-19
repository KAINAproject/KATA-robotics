const assert = require("node:assert/strict");
const test = require("node:test");
require("./register-ts.js");
const { Kinematics } = require("../src/model.ts");

test("measured and commanded wrist Pitch use the observed sign on both v4 arms", () => {
  const asset = {
    name: "KAINA_metal_v4",
    jointNames: ["R_forearm_Revolute-20", "L_forearm_Revolute-27"],
    commandNames: ["right_wrist_pitch", "left_wrist_pitch"],
    links: ["root", "right", "left"].map(name => ({ name })),
    joints: ["R_forearm_ver.6_Revolute-7", "L_forearm_ver.6_Revolute-34"].map((name, i) => ({
      name, parent: "root", child: i ? "left" : "right", xyz: [0, 0, 0], rpy: [0, 0, 0],
    })),
  };
  const model = new Kinematics(asset);
  for (const names of [asset.jointNames, asset.commandNames]) {
    assert.equal(model.modelJointAngle(names[0], 0.2), -0.2);
    assert.equal(model.modelJointAngle(names[1], 0.2), 0.2);
  }
  for (const joint of asset.joints) assert.equal(model.modelJointAngle(joint.name, 0.2), 0.2);
});
