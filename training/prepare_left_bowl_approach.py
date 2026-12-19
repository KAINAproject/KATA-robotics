"""Prepare the separately recorded left approach clips whose bowl shape was not labeled."""
from pathlib import Path

import numpy as np
import torch
from rosbags.rosbag2 import Reader
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES
from policies.reference_replay.pick_place_vision import depth_bowl_surface, depth_height_image
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM, FINAL_GRASP_XYZ
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder

from kata.grasp_geometry import bowl_kinematics
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.recorded_grasps import checked, digest
from kata.trajectory.grasp_path import wrist_mask_encoder
from live_left_cup import frames_for_episode, recording
from prepare_bowl_grasps import measured_chunk
from prepare_pickup_approach import wrist_detector
from train_cup_grasp_position import SOURCE, SPLITS, WORK


def initial_depth(folder, geometry, mount, codec):
    import json
    with Reader(folder) as bag:
        channels = {c.topic: c for c in bag.connections}
        depth = channels["/camera/center/depth/image_raw"]
        meta = channels["/kaina/camera/frame_metadata"]
        _, when, raw = next(bag.messages([depth]))
        metadata = (json.loads(codec.typestore.deserialize_cdr(b, ch.msgtype).data)
                    for ch, _, b in bag.messages([meta], start=when, stop=when+1))
        info, = [row for row in metadata if row["camera"] == "d435"]
        msg = codec.typestore.deserialize_cdr(raw, depth.msgtype)
    if msg.encoding.lower() != "16uc1" or msg.is_bigendian:
        raise ValueError("Expected aligned Z16 from the recorded D435")
    images = depth_height_image(dict(info, depth_z16=msg.data, depth_stride=msg.step), mount, geometry["planning"])
    # These single-bowl clips place the bowl across the mat, before the left hand approaches.
    planning = geometry["planning"]
    workspace_y = [corner[1] for corner in planning["workspace_xy_m"]]
    center, _, mask = depth_bowl_surface(images, info["calibration"]["color_intrinsics"]["fx"], planning, workspace_y)
    return dict(depth_ns=when, center_m=center.tolist(), rim_height_m=float(np.quantile(images[5][mask], .98)))


@torch.inference_mode()
def prepare():
    config = read(SOURCE / "library/profiles/sadocomplete.json")
    index = SOURCE / "assets/training-results/left-cup-approach-20261209-0930/left/dataset/manifest.json"
    meta = read(index)
    geo_file = SOURCE / "library/cup-grasp-d435.json"
    geo = read(geo_file)
    checked(Path("/reference/d435_mount.json"), geo["mount_sha256"])
    mount = camera_mount(geo, Path("/reference"))
    mask = wrist_detector(config, "left-cup")
    mask.prepare(config, "left-cup")
    checked(Path("/encoder/policy.pt"), config["encoder_sha256"])
    visual, enc_cfg = load_umi_encoder(Path("/encoder"), "cuda")
    encode = wrist_mask_encoder(visual, enc_cfg, "left")
    solver, codec = TablePinocchioIK(np.eye(4), config["ik"]), Ros2CdrCodec()
    chunks, takes = [], {}
    dest = WORK / "dataset"
    if (dest / "manifest.json").exists():
        raise FileExistsError("Use a new run for the left approach clips")
    dest.mkdir(exist_ok=True)
    for ref in meta["sources"]:
        run = ref["run_id"]
        path = checked(Path("/runs") / ref["source_mcap"], ref["sha256"])
        _, times, joints, stamps, jpegs = recording(run, codec, config["cameras"]["wrist"])
        start, end, finish, _ = frames_for_episode(times, joints, stamps, solver)
        if int(finish) != ref["target_pose_ns"] or ref["episode"] not in meta["split"][ref["split"]]:
            raise ValueError("Measured end or episode assignment differs")
        shot = initial_depth(path.parent, geo, mount, codec)
        shot.update(session=run, episode=ref["episode"], mcap_sha256=ref["sha256"],
                    source_mcap=ref["source_mcap"], bowl_shape="unlabeled")
        row = dict(session=run, id=ref["episode"], episode=ref["episode"], split=ref["split"],
                   first=int(start), grasp_ns=int(finish), bracket_ms=meta["max_joint_bracket_ms"],
                   old_goal=np.array(ref["target_pose_m"])[:3, 3].tolist(),
                   label="last synchronized measured left palm of approach clip")
        frames = {t: jpg for t, jpg in zip(stamps, jpegs, strict=True) if t <= end}
        chunk, take = measured_chunk(row, config, "left", frames, shot, times, joints, solver, mask, encode)
        takes[str(row["id"])] = take
        chunks.append(chunk)
        print(run, row["split"], len(chunk["keys"]), flush=True)
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    rows = {s: int((data["split"] == s).sum()) for s in SPLITS}
    for s in SPLITS:
        if np.unique(data["episodes"][data["split"] == s]).tolist() != meta["split"][s]:
            raise ValueError("Left approach split differs from the original recordings")
    np.savez_compressed(dest / "windows.npz", **data)
    write(dest / "manifest.json", dict(schema="kata-left-bowl-approach-v1", target="left-cup", side="left",
          skill="left-bowl-approach", action_target=FINAL_GRASP_XYZ, observation_pose=BOWL_IN_PALM,
          root_frame=config["ee_frame"], kinematics=bowl_kinematics(), joint_order=list(KAINA_POLICY_JOINT_NAMES),
          units="m", rows=rows, split=meta["split"], takes=takes, geometry_sha256=digest(geo_file),
          encoder_sha256=config["encoder_sha256"], camera_sha256=config["camera_sha256"],
          mask_sha256=config["grasps"]["left-cup"]["mask_sha256"], annotation_sha256=digest(index),
          preparer_sha256=digest(Path(__file__)), windows_sha256=digest(dest / "windows.npz")))


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare()
