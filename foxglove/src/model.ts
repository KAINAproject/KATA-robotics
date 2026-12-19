import { Euler, Matrix4, Quaternion, Vector3 } from "three";

export type XYZ = [number, number, number];
export type Origin = { xyz: XYZ; rpy: XYZ };
export type Joint = Origin & {
  name: string; type: string; parent: string; child: string; axis: XYZ;
  mimic: { joint: string; multiplier: number; offset: number } | null;
};
export type RobotAsset = {
  name: string; jointNames: string[]; commandNames: string[];
  links: { name: string; visuals: (Origin & { mesh: string })[] }[];
  joints: Joint[];
  meshes: Record<string, { positions: number[]; indices: number[] }>;
};
export const EE_LINKS = ["R_hand_base_ver.6", "L_hand_base_ver.6"] as const;
const V4_POLICY_JOINT_ALIASES: Record<string, string> = {
  "Base_link-v1_Revolute-15": "R_shoulder_pitch_v4.0_Revolute-2",
  "R_shoulder_1_Revolute-16": "R_shoulder_roll_v4.0_Revolute-3",
  "R_shoulder_2_Revolute-17": "R_shoulder_yaw_v4_Revolute-4",
  "R_upper_arm_Revolute-18": "R_upperarm_v4_Revolute-5",
  "R_elbow_Revolute-19": "R_elbow_v4_Revolute-6",
  "R_forearm_Revolute-20": "R_forearm_ver.6_Revolute-7",
  "R_wrist_Revolute-29": "R_wrist_ver6_Revolute-8",
  "Rpinky_3rd_v5_Revolute-48": "R_pinky_3rd_v5_Revolute-27",
  "Rpinky_base_Revolute-47": "R_pinky_base_v1_Revolute-26",
  "Rring_base_Revolute-43": "R_ring_base_v1_Revolute-23",
  "Rring_3rd_v5_Revolute-44": "R_ring_3rd_v5_Revolute-24",
  "Rmiddle_base_Revolute-39": "R_middle_base_v1_Revolute-19",
  "Rmiddle_3rd_v5_Revolute-40": "R_middle_3rd_v5_Revolute-20",
  "Rindex_base_Revolute-35": "R_index_base_v1_Revolute-15",
  "Rindex_3rd_v5_Revolute-36": "R_index_3rd_v5_Revolute-16",
  "R_handbase_v5-v1_Revolute-30": "R_hand_base_ver.6_Revolute-10",
  "R_thumb_CM_v5-v1_Revolute-31": "R_hand_thumbbase_ver.6-v2_Revolute-11",
  "Rthumb_base_v5_Revolute-32": "R_thumb_base_v5_Revolute-12",
  "Rthumb_2nd_v5_Revolute-33": "R_thumb_2nd_v5_Revolute-13",
  "Base_link-v1_Revolute-22": "L_shoulder_pitch_v4_Revolute-29",
  "L_shoulder_1_Revolute-23": "L_shoulder_roll_v4_Revolute-30",
  "L_shoulder_2_Revolute-24": "L_shoulder_yaw_v4_Revolute-31",
  "L_upperarm_Revolute-25": "L_upperarm_v4_Revolute-32",
  "L_elbow_Revolute-26": "L_elbow_v4_Revolute-33",
  "L_forearm_Revolute-27": "L_forearm_ver.6_Revolute-34",
  "L_wrist_Revolute-50": "L_wrist_v6_Revolute-35",
  "Lpinky_3rd_v5_Revolute-69": "L_pinky_3rd_v5_Revolute-54",
  "Lpinky_base_Revolute-68": "L_pinky_base_v1_Revolute-53",
  "Lring_base_Revolute-64": "L_ring_base_v1_Revolute-49",
  "Lring_3rd_v5_Revolute-65": "L_ring_3rd_v5_Revolute-50",
  "Lmiddle_base_Revolute-60": "L_middle_base_v1_Revolute-45",
  "Lmiddle_3rd_v5_Revolute-61": "L_middle_3rd_v5_Revolute-46",
  "Lindex_base_Revolute-56": "L_index_base_v1_Revolute-41",
  "Lindex_3rd_v5_Revolute-57": "L_index_3rd_v5_Revolute-42",
  "L_handbase_v5-v2_Revolute-51": "L_hand_base_ver.6_Revolute-36",
  "L_thumb_CM_v5-v2_Revolute-52": "L_hand_thumbbase_ver.6_Revolute-37",
  "Lthumb_base_v5_Revolute-53": "L_thumb_base_v5_Revolute-38",
  "Lthumb_2nd_v5_Revolute-54": "L_thumb_2nd_v5_Revolute-39",
};
// v4's CAD export reverses these axes relative to the policy/command convention.
// Apply this only to policy and command names; native v4 names already use the
// URDF angle convention. Both measured poses and predictions use this conversion.
const V4_POLICY_JOINT_SIGNS: Record<string, number> = {
  "R_shoulder_2_Revolute-17": -1,
  "R_upper_arm_Revolute-18": -1,
  "R_elbow_Revolute-19": -1,
  "R_forearm_Revolute-20": -1,
  "R_wrist_Revolute-29": -1,
  "R_thumb_CM_v5-v1_Revolute-31": -1,
  "Base_link-v1_Revolute-22": -1,
  "L_shoulder_1_Revolute-23": -1,
  "L_wrist_Revolute-50": -1,
  "L_handbase_v5-v2_Revolute-51": -1,
};
export type EEPair = [XYZ, XYZ];

export function originMatrix(origin: Origin): Matrix4 {
  return new Matrix4().compose(new Vector3(...origin.xyz),
    new Quaternion().setFromEuler(new Euler(...origin.rpy, "ZYX")), new Vector3(1, 1, 1));
}

export class Kinematics {
  private readonly joints: Joint[];
  private readonly byName: Map<string, Joint>;
  private readonly origins: Map<string, Matrix4>;
  private readonly policyToModel: Map<string, string>;
  constructor(readonly asset: RobotAsset) {
    this.byName = new Map(asset.joints.map((joint) => [joint.name, joint]));
    this.origins = new Map(asset.joints.map((joint) => [joint.name, originMatrix(joint)]));
    this.policyToModel = new Map(asset.jointNames.map((name) => [
      name,
      asset.name === "KAINA_metal_v4" ? V4_POLICY_JOINT_ALIASES[name] ?? "" : name,
    ]));
    const missing = [...this.policyToModel].filter(([, modelName]) => !modelName || !this.byName.has(modelName));
    if (missing.length) {
      throw new Error("URDF is missing policy joint mappings: " + missing.map(([name]) => name).join(", "));
    }
    // Do not depend on the XML joint order being topological.
    this.joints = [];
    const children = new Set(asset.joints.map((joint) => joint.child));
    const ready = new Set(asset.links.filter((link) => !children.has(link.name)).map((link) => link.name));
    let pending = [...asset.joints];
    while (pending.length) {
      const next = pending.filter((joint) => ready.has(joint.parent));
      if (!next.length) throw new Error("URDF joint tree is disconnected or cyclic");
      for (const joint of next) { this.joints.push(joint); ready.add(joint.child); }
      pending = pending.filter((joint) => !next.includes(joint));
    }
  }

  modelJointName(name: string): string {
    const commandIndex = this.asset.commandNames.indexOf(name);
    const policyName = commandIndex < 0 ? name : this.asset.jointNames[commandIndex]!;
    return this.policyToModel.get(policyName) ?? name;
  }

  modelJointAngle(name: string, angle: number): number {
    if (this.asset.name !== "KAINA_metal_v4") return angle;
    const commandIndex = this.asset.commandNames.indexOf(name);
    const policyName = commandIndex < 0 ? name : this.asset.jointNames[commandIndex]!;
    return angle * (V4_POLICY_JOINT_SIGNS[policyName] ?? 1);
  }

  hasPolicyState(values: ReadonlyMap<string, number>): boolean {
    const modelNames = new Set([...values.keys()].map((name) => this.modelJointName(name)));
    return this.asset.jointNames.every((name) => modelNames.has(this.modelJointName(name)));
  }

  positions(values: ReadonlyMap<string, number>): Map<string, Matrix4> {
    const normalized = new Map<string, number>();
    for (const [name, position] of values) {
      normalized.set(this.modelJointName(name), this.modelJointAngle(name, position));
    }
    const transforms = new Map<string, Matrix4>();
    const resolved = new Map<string, number>();
    const value = (name: string, active = new Set<string>()): number => {
      if (active.has(name)) throw new Error("Cyclic mimic joint");
      if (resolved.has(name)) return resolved.get(name)!;
      const joint = this.byName.get(name);
      const result = joint?.mimic
        ? joint.mimic.multiplier * value(joint.mimic.joint, new Set([...active, name])) + joint.mimic.offset
        : normalized.get(name) ?? 0;
      resolved.set(name, result);
      return result;
    };
    for (const joint of this.joints) {
      if (!transforms.has(joint.parent)) transforms.set(joint.parent, new Matrix4());
      const local = this.origins.get(joint.name)!.clone();
      const angle = value(joint.name);
      if (joint.type === "revolute" || joint.type === "continuous") {
        local.multiply(new Matrix4().makeRotationAxis(new Vector3(...joint.axis).normalize(), angle));
      } else if (joint.type === "prismatic") {
        local.multiply(new Matrix4().makeTranslation(...joint.axis.map((x) => x * angle) as XYZ));
      }
      transforms.set(joint.child, transforms.get(joint.parent)!.clone().multiply(local));
    }
    return transforms;
  }

  ee(transforms: Map<string, Matrix4>): EEPair {
    return EE_LINKS.map((name) => {
      const transform = transforms.get(name);
      if (!transform) throw new Error("URDF EE frame missing: " + name);
      return new Vector3().setFromMatrixPosition(transform).toArray();
    }) as EEPair;
  }

  action(values: unknown, names: readonly string[] = this.asset.jointNames): EEPair | undefined {
    if (!Array.isArray(values) || values.length !== names.length || names.length !== 38 ||
      values.some((v) => typeof v !== "number" || !Number.isFinite(v))) return undefined;
    const mapped = new Map(names.map((name, i) => [name, values[i] as number]));
    if (!this.hasPolicyState(mapped)) return undefined;
    return this.ee(this.positions(mapped));
  }
}

// AnchorReplay's local X points forward along the work surface. The GLB's local X is its 900 mm width.
const deskModelToAnchor = new Matrix4().makeRotationZ(Math.PI / 2);
export function deskPoseFromAnchor(anchor: number[][]): Matrix4 {
  const pose = new Matrix4().fromArray(anchor.flat()).transpose().multiply(deskModelToAnchor);
  // Slide the rear rim horizontally up to the misumi_flame upright. Its CAD
  // section at tabletop height spans x [-50, 50], y [0, 100] mm.
  const width = new Vector3().setFromMatrixColumn(pose, 0);
  const forward = new Vector3(width.y, -width.x, 0).normalize();
  const pillarFront = 0.05 * Math.abs(forward.x) + Math.max(0, 0.10 * forward.y);
  const rimTop = new Vector3(0, 0.30, 0).applyMatrix4(pose);
  const rimBottom = new Vector3(0, 0.30, -0.025).applyMatrix4(pose);
  const shift = pillarFront - Math.min(forward.dot(rimTop), forward.dot(rimBottom));
  return pose.setPosition(new Vector3().setFromMatrixPosition(pose).addScaledVector(forward, shift));
}

// Robot coordinates: aim toward the hands above the mat, viewed from the front right.
const focusFromTableCenter = new Vector3(-0.07, -0.10, 0.12);
const tabletopViewDirection = new Vector3(1, -1, 0.68).normalize();

export function tabletopView(deskPose: Matrix4 | undefined, aspect: number) {
  const target = deskPose
    ? new Vector3().setFromMatrixPosition(deskPose)
    : new Vector3(0.43, 0.04, -0.445);
  target.add(focusFromTableCenter);
  // Preserve the reference framing on wide panels and leave room for both hands on narrow ones.
  const distance = 1.52 * Math.max(1, 1.45 / aspect);
  return { target, position: target.clone().addScaledVector(tabletopViewDirection, distance) };
}
