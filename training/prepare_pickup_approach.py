"""Prepare dedicated approach demonstrations with the same masks and depth landmark as inference."""
from pathlib import Path
import sys

import numpy as np
import torch
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM, CHASEN_IN_PALM, FINAL_GRASP_XYZ
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder

from kata.detection import NoTarget
from kata.grasp_observation import GraspMasks
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.pickup import depth_geometry, locate_pickup, pickup_spec
from kata.recorded_grasps import aligned, checked, digest, read_grasp_take
from kata.trajectory.grasp_path import unpack_grasp_masks, wrist_mask_encoder
from prepare_kettle_grasp_position import RECORDINGS, window_data
from prepare_utensil_grasp import pairs_before
from train_cup_grasp_position import SOURCE, SPLITS, WORK


def wrist_detector(config, name):
    if name == "chasen":
        return GraspMasks(None, {})
    from segmenter import WristMasks
    root = Path("/reference/visual_servo_dp")
    identity = read(root / "refinement.json")
    checked(root / "cup_hand/weights/best.pt", identity["detector_sha256"])
    checked(root / "camera.json", config["camera_sha256"])
    return GraspMasks(WristMasks(), identity)


def split_episodes(episodes):
    if len(set(episodes)) != 30:
        raise ValueError("Expected the 30 distinct dedicated demonstrations")
    ids = np.random.default_rng(42).permutation(sorted(set(episodes))).tolist()
    return {split: sorted(group) for split, group in zip(SPLITS, (ids[:20], ids[20:25], ids[25:]))}


def observation_pairs(frames, depth_ns, goal_ns):
    pairs = pairs_before(frames, depth_ns, goal_ns)
    if not len(pairs):
        raise ValueError("No wrist pair after the pre-approach depth observation")
    # Use at most one actual exposure at each 10 Hz control tick.
    ticks = np.arange(pairs[0, 1], goal_ns + 1, 100_000_000, dtype=np.int64)
    latest = pairs[:, 1]
    hi = latest.searchsorted(ticks).clip(0, len(latest)-1)
    lo = (hi-1).clip(0)
    nearest = np.where(abs(latest[lo]-ticks) <= abs(latest[hi]-ticks), lo, hi)
    return pairs[np.unique(nearest[abs(latest[nearest]-ticks) <= 50_000_000])]


@torch.inference_mode()
def prepare(name):
    spec = pickup_spec(name)
    target = spec["target"]
    config = read(SOURCE / "library/profiles/sadocomplete.json")
    folder = RECORDINGS / spec["session"]
    session = read(folder / "manifest.json")
    if (not session["clean_shutdown"] or session["drops"] or session["drop_ranges"]
            or session["robot"]["policy_joint_names"] != list(KAINA_POLICY_JOINT_NAMES)
            or session["robot"]["command_joint_names"] != list(KAINA_COMMAND_NAMES)):
        raise ValueError("Incomplete recording or mismatched joint contract")
    assigned = split_episodes([s["episode_index"] for s in session["segments"]])
    dest = WORK / "dataset"
    dest.mkdir(exist_ok=False)
    geo_file = depth_geometry(spec)
    geo = read(geo_file)
    checked(Path("/reference/d435_mount.json"), geo["mount_sha256"])
    mount = camera_mount(geo, Path("/reference"))
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    codec = Ros2CdrCodec()
    mask = wrist_detector(config, target)
    mask.prepare(config, target)
    checked(Path("/encoder/policy.pt"), config["encoder_sha256"])
    visual, enc_cfg = load_umi_encoder(Path("/encoder"), "cuda")
    encode = wrist_mask_encoder(visual, enc_cfg, "right")
    chunks, records = [], {}
    for split in SPLITS:
        for ep in assigned[split]:
            try:
                _, frames, measured, shot = read_grasp_take(
                    folder, ep, 0, None, config, "right", codec,
                    lambda frame: locate_pickup(frame, mount, geo, spec))
            except NoTarget as exc:
                records[str(ep)] = dict(split=split, excluded=str(exc))
                print(name, ep, split, str(exc), flush=True)
                continue
            times = np.array(sorted(measured), dtype=np.int64)
            joints = np.stack([measured[t] for t in times])
            goal_pose = solver.forward(joints[-1])[0]
            goal = goal_pose[:3, 3]
            pairs = observation_pairs(frames, shot["depth_ns"], times[-1])
            stamps, inverse = np.unique(pairs, return_inverse=True)
            index = inverse.reshape(pairs.shape)
            q, valid = aligned(stamps, times, joints)
            poses = np.stack([solver.forward(row)[0] for row in q])
            select = valid[index].all(axis=1) & (np.linalg.norm(poses[index, :3, 3]-goal, axis=-1) <= .15).all(axis=1)
            pairs, palms, q_pair = pairs[select], poses[index[select]], q[index[select]]
            if not len(pairs):
                raise ValueError(f"No synchronized approach windows for {name}/{ep}")
            features, visibility = [], []
            for pair in pairs:
                visible, packed = mask.segment(config, target, [(t, frames[t], None) for t in pair], ep)
                planes = torch.from_numpy(np.stack(unpack_grasp_masks(packed))[:, None]).cuda()
                features.append(encode(planes).cpu().numpy())
                visibility.append(visible)
            chunk = window_data(f"{folder.name}/{ep}", split, ep, pairs, palms, np.stack(features), goal, np.array(shot["center_m"]))
            chunk["joints"] = q_pair
            chunks.append(chunk)
            records[str(ep)] = dict(shot, split=split, rows=len(pairs), visible_latest=sum(visibility),
                                    grasp_ns=int(times[-1]), grasp_xyz_m=goal.tolist(), grasp_q=joints[-1].tolist())
            print(name, ep, split, len(pairs), sum(visibility), flush=True)
    data = {k: np.concatenate([row[k] for row in chunks]) for k in chunks[0]}
    split_ids = {s: np.unique(data["episodes"][data["split"] == s]).tolist() for s in SPLITS}
    counts = {s: int(np.sum(data["split"] == s)) for s in SPLITS}
    if (not all(counts.values()) or len(set(data["keys"])) != len(data["keys"])
            or not all(np.isfinite(data[k]).all() for k in ("image", "palms", "target", "fixed_object_root_m"))):
        raise ValueError("Empty split, duplicate window or nonfinite measured approach")
    np.savez_compressed(dest / "windows.npz", **data)
    train = [records[str(i)] for i in split_ids["train"]]
    offsets = np.array([np.subtract(r["grasp_xyz_m"], r["center_m"]) for r in train])
    representative = train[np.argmin(np.linalg.norm(offsets - np.median(offsets, axis=0), axis=1))]
    coord = CHASEN_IN_PALM if target == "chasen" else BOWL_IN_PALM
    write(dest / "manifest.json", dict(schema="kata-pickup-approach-v1", skill=name, target=target,
          action_target=FINAL_GRASP_XYZ, observation_pose=coord, root_frame=config["ee_frame"],
          label="final measured right palm of dedicated approach demonstration", clock="MCAP log time, ns",
          side="right", units="m", split_seed=42, assigned_split=assigned, split=split_ids, rows=counts,
          takes=records, session=folder.name, session_manifest_sha256=digest(folder / "manifest.json"),
          reference_center_m=representative["center_m"], reference_grasp_m=representative["grasp_xyz_m"],
          reference_episode=representative["episode"], encoder_sha256=config["encoder_sha256"],
          mask_sha256=config["grasps"][target]["mask_sha256"], camera_sha256=config["camera_sha256"],
          geometry_sha256=digest(geo_file), depth_rule=spec.get("cup_rim_height_m"),
          depth_detector_sha256=digest(SOURCE / ("kata/utensil_depth.py" if target == "chasen" else "compat/replay/pick_place_vision.py")),
          preparer_sha256=digest(Path(__file__)), windows_sha256=digest(dest / "windows.npz")))


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare(sys.argv[1])
