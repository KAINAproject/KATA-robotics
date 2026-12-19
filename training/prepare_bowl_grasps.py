"""Rebuild bilateral ceremony grasp labels from MCAP JointState and the current v4 FK."""
from pathlib import Path
import sys

import numpy as np
import torch
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES
from policies.reference_replay.pick_place_vision import localize_depth_cup
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM, FINAL_GRASP_XYZ
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder

from cup_path import joints_at
from kata.detection import NoTarget
from kata.grasp_geometry import bowl_kinematics
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.recorded_grasps import checked, digest, read_grasp_take
from kata.trajectory.grasp_path import unpack_grasp_masks, wrist_mask_encoder
from prepare_kettle_grasp_position import RECORDINGS, window_data
from prepare_pickup_approach import observation_pairs, wrist_detector
from train_cup_grasp_position import SOURCE, SPLITS, WORK


ANNOTATIONS = {
    "right": "sadocomplete-right-final-xyz-20261209",
    "left": "sadocomplete-left-handover-live-masks-20261210",
}


class NoMeasuredApproach(ValueError):
    """The recorded joint stream cannot support this demonstration's label or window."""


def annotations(side, meta, catalog):
    # Use the original episode IDs, including the held-out ceremony across both hands.
    # The old right wrist visibility filter dropped one CupMove episode entirely.
    shared = read(SOURCE / "assets/training-results" / ANNOTATIONS["left"] / "dataset/manifest.json")
    split = {ep: name for name, ids in shared["parent_split"].items() for ep in ids}
    if any(split[ep] != name for name, ids in meta["parent_split"].items() for ep in ids):
        raise ValueError("The prior datasets assign one recording to different splits")
    for group in catalog["splits"].values():
        for row in group:
            ep = row["episode_index"]
            # Right-hand CupMove takes use their first actual D435 exposure. Some
            # start streaming depth later than the first MCAP message.
            initial = meta["episodes"].get(row["source_key"], {}).get("depth_ns")
            yield dict(session=Path(row["source_session"]).name, episode=row["source_recording_episode_index"],
                       id=ep, split=split[ep], mcap=row["source_mcap_sha256"], first=row["start_timestamp_ns"],
                       depth_start=row["start_timestamp_ns"] if side == "left" else initial,
                       grasp_ns=row["grasp_anchor_timestamp_ns"], old_goal=row["grasp_anchor_xyz_m"],
                       bracket_ms=catalog["synchronization_policy"]["max_state_bracket_ms"],
                       label="CupMove annotated preclosure")
    for ep, take in meta["tea_takes"].items():
        yield dict(session=take["session"], episode=take["episode"], id=int(ep), split=take["split"],
                   mcap=take["source_sha256"], first=take["depth_ns"], depth_start=take["depth_ns"],
                   grasp_ns=take["grasp_ns"], old_goal=take["grasp_xyz_m"], label=take["label"], bracket_ms=50)


def prepare_take(row, config, side, localize, codec, solver, masker, encode):
    folder = RECORDINGS / row["session"]
    session = read(folder / "manifest.json")
    if (session["robot"]["policy_joint_names"] != list(KAINA_POLICY_JOINT_NAMES)
            or session["robot"]["command_joint_names"] != list(KAINA_COMMAND_NAMES)):
        raise ValueError("Joint names or order differ from capture")
    segments = [s for s in session["segments"] if s["episode_index"] == row["episode"]]
    origin = min(s["first_timestamp_ns"] for s in segments)
    start = ((row["depth_start"] or origin) - origin) / 1e9
    stop = (row["grasp_ns"] - origin) / 1e9 + row["bracket_ms"] / 1000
    _, frames, measured, shot = read_grasp_take(folder, row["episode"], start, stop, config, side, codec, localize)
    if row["mcap"] != shot["depth_mcap_sha256"]:
        raise ValueError("Labeled episode and depth source differ")
    times = np.array(sorted(measured))
    joints = np.stack([measured[t] for t in times])
    shot["session_manifest_sha256"] = digest(folder / "manifest.json")
    return measured_chunk(row, config, side, frames, shot, times, joints, solver, masker, encode)


def measured_chunk(row, config, side, frames, shot, times, joints, solver, masker, encode):
    hand = ("right", "left").index(side)
    name = side + "-cup"
    max_gap = round(row["bracket_ms"] * 1e6)
    goal_q, valid = joints_at(np.array([row["grasp_ns"]]), times, joints, max_gap)
    if not valid[0]:
        raise NoMeasuredApproach("Missing measured joints within the allowed bracket at labeled closure")
    goal = solver.forward(goal_q[0])[hand, :3, 3]
    pairs = observation_pairs(frames, max(shot["depth_ns"], row["first"]), row["grasp_ns"])
    stamps, inverse = np.unique(pairs, return_inverse=True)
    q, valid = joints_at(stamps, times, joints, max_gap)
    poses = np.stack([solver.forward(v)[hand] for v in q])
    index = inverse.reshape(pairs.shape)
    keep = (valid & (np.linalg.norm(poses[:, :3, 3] - goal, axis=-1) <= .15))[index].all(axis=1)
    pairs, index = pairs[keep], index[keep]
    if not len(pairs):
        raise NoMeasuredApproach("No synchronized approach windows within 15 cm under the current FK")
    features, visible = [], 0
    for pair in pairs:
        seen, packed = masker.segment(config, name, [(t, frames[t], None) for t in pair], row["session"])
        planes = torch.from_numpy(np.stack(unpack_grasp_masks(packed))[:, None]).cuda()
        features.append(encode(planes).cpu().numpy())
        visible += int(seen)
    key = f"{row['session']}/{row['episode']}"
    chunk = window_data(key, row["split"], row["id"], pairs, poses[index], np.stack(features),
                        goal, np.array(shot["center_m"]))
    chunk["joints"] = q[index]
    record = dict(shot, split=row["split"], label=row["label"], rows=len(pairs), visible_latest=visible,
                  grasp_ns=row["grasp_ns"], grasp_q=goal_q[0].tolist(), grasp_xyz_m=goal.tolist(),
                  prior_grasp_xyz_m=row["old_goal"], max_joint_bracket_ms=row["bracket_ms"])
    return chunk, record


@torch.inference_mode()
def prepare(side):
    prior = SOURCE / "assets/training-results" / ANNOTATIONS[side]
    meta_file = checked(prior / "dataset/manifest.json", read(prior / "training.json")["dataset_sha256"])
    meta = read(meta_file)
    catalog_file = checked(Path("/cup-data") / f"{side}_hand/manifest.json", meta["catalog_sha256"])
    config = read(SOURCE / "library/profiles/sadocomplete.json")
    geometry_file = SOURCE / "library/cup-grasp-d435.json"
    geometry = read(geometry_file)
    checked(Path("/reference/d435_mount.json"), geometry["mount_sha256"])
    mount = camera_mount(geometry, Path("/reference"))
    def localize(frame):
        poses, quality = localize_depth_cup(frame, mount, geometry["planning"], handover=side == "left")
        anchor = "handover_cup" if side == "left" else "right_cup"
        return poses[anchor][:3, 3], quality[anchor]
    target = side + "-cup"
    mask = wrist_detector(config, target)
    mask.prepare(config, target)
    checked(Path("/encoder/policy.pt"), config["encoder_sha256"])
    visual, enc_cfg = load_umi_encoder(Path("/encoder"), "cuda")
    encode = wrist_mask_encoder(visual, enc_cfg, side)
    codec, solver = Ros2CdrCodec(), TablePinocchioIK(np.eye(4), config["ik"])
    dest = WORK / "dataset"
    if (dest / "manifest.json").exists() or (WORK / "goal.pt").exists():
        raise FileExistsError("Use a new training run")
    dest.mkdir(exist_ok=True)
    chunks, takes = [], {}
    for row in annotations(side, meta, read(catalog_file)):
        try:
            chunk, record = prepare_take(row, config, side, localize, codec, solver, mask, encode)
        except (NoTarget, NoMeasuredApproach) as exc:
            takes[str(row["id"])] = dict(row, excluded=str(exc))
            print(target, row["session"], row["episode"], "excluded:", exc, flush=True)
            continue
        chunks.append(chunk)
        takes[str(row["id"])] = record
        print(target, row["session"], row["episode"], row["split"], len(chunk["keys"]), flush=True)
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    split = {s: np.unique(data["episodes"][data["split"] == s]).tolist() for s in SPLITS}
    rows = {s: int((data["split"] == s).sum()) for s in SPLITS}
    if not all(rows.values()) or len(np.unique(data["keys"])) != len(data["keys"]):
        raise ValueError("Missing split or duplicate exposure")
    np.savez_compressed(dest / "windows.npz", **data)
    write(dest / "manifest.json", dict(schema="kata-bowl-grasp-v2", target=target, side=side,
          action_target=FINAL_GRASP_XYZ, observation_pose=BOWL_IN_PALM, root_frame=config["ee_frame"],
          kinematics=bowl_kinematics(), joint_order=list(KAINA_POLICY_JOINT_NAMES), units="m", rows=rows,
          split=split, takes=takes, geometry_sha256=digest(geometry_file), encoder_sha256=config["encoder_sha256"],
          camera_sha256=config["camera_sha256"], mask_sha256=config["grasps"][target]["mask_sha256"],
          annotation_run=ANNOTATIONS[side], annotation_sha256=digest(meta_file), cup_catalog_sha256=digest(catalog_file),
          preparer_sha256=digest(Path(__file__)), windows_sha256=digest(dest / "windows.npz")))


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare(sys.argv[1])
