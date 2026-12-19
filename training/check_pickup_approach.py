"""Replay unseen approaches from original RGB-D, wrist JPEGs and measured joints through serving and IK."""
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from policies.reference_replay.pinocchio_ik import IKError, TablePinocchioIK
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder

from kata import taught
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.pickup import approach_orientation, depth_geometry, locate_pickup, pickup_model, pickup_spec
from kata.recorded_grasps import aligned, checked, digest, read_grasp_take
from kata.trajectory.grasp_path import GraspPolicies, final_position_goal, solve_grasp_goal
from prepare_pickup_approach import RECORDINGS, SOURCE, WORK, wrist_detector


def replay_example(depth, pairs, joints, frames):
    stamps = np.unique(pairs)
    jpegs = [frames[t] for t in stamps]
    np.savez_compressed(WORK / "replay.npz", depth_z16=depth, pairs_ns=pairs, joints=joints, stamps=stamps,
                        jpegs=np.frombuffer(b"".join(jpegs), np.uint8), offsets=np.cumsum([0]+[len(j) for j in jpegs]))
    return digest(WORK / "replay.npz")


@torch.inference_mode()
def check():
    training = read(WORK / "training.json")
    meta = read(checked(WORK / "dataset/manifest.json", training["dataset_sha256"]))
    name = meta["skill"]
    spec = pickup_spec(name)
    target = meta["target"]
    config = read(SOURCE / "library/profiles/sadocomplete.json")
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    sha = training["checkpoint_sha256"]
    checkpoint = checked(WORK / "goal.pt", sha)
    model = {k: meta[k] for k in ("skill", "session", "target", "action_target", "observation_pose", "root_frame",
                                  "encoder_sha256", "mask_sha256", "camera_sha256", "depth_rule", "geometry_sha256")}
    model.update(checkpoint_file=f"pickup-{name}-{sha[:12]}-goal.pt", checkpoint_sha256=sha,
                 command_duration_s=1., tracking_tolerance_m=.030, max_prediction_age_ms=900,
                 dataset_sha256=training["dataset_sha256"], training_sha256=digest(WORK/"training.json"))
    model["orientations"] = []
    for ep in meta["split"]["train"]:
        take = meta["takes"][str(ep)]
        rotation = solver.forward(np.array(take["grasp_q"]))[0, :3, :3]
        model["orientations"].append(dict(episode=ep, center_m=take["center_m"],
                                         quaternion_xyzw=Rotation.from_matrix(rotation).as_quat().tolist()))
    config, _ = pickup_model(config, name, model)
    mask = wrist_detector(config, target)
    mask.prepare(config, target)
    checked(Path("/encoder/policy.pt"), meta["encoder_sha256"])
    visual, enc_cfg = load_umi_encoder(Path("/encoder"), "cuda")
    runtime = GraspPolicies(visual, enc_cfg, meta["encoder_sha256"])
    with patch.object(taught, "grasp_checkpoint", return_value=checkpoint):
        runtime.prepare(config, target)
    folder = RECORDINGS / model["session"]
    session = read(checked(folder / "manifest.json", meta["session_manifest_sha256"]))
    geometry = read(checked(depth_geometry(spec), meta["geometry_sha256"]))
    mount = camera_mount(geometry, Path("/reference"))
    codec = Ros2CdrCodec()
    with np.load(checked(WORK / "dataset/windows.npz", meta["windows_sha256"])) as data:
        test = data["split"] == "test"
        pairs, ids, truth, keys = [data[k][test] for k in ("timestamps_ns", "episodes", "target", "keys")]
    with np.load(checked(WORK / "heldout.npz", training["heldout_sha256"])) as data:
        np.testing.assert_array_equal(data["keys"], keys)
        expected = data["final_xyz"][0]
    if sorted(set(ids)) != meta["split"]["test"] or len(ids) != training["rows"]["test"]:
        raise ValueError("Held-out episodes differ from the training report")
    timings, errors, parity, ik_error, failures = [], [], [], [], {}
    for ep in meta["split"]["test"]:
        depth = []
        def locate(frame):
            plane = np.ndarray((frame["height"],frame["width"]), dtype="<u2", buffer=frame["depth_z16"],
                               strides=(frame["depth_stride"],2))
            depth.append(plane.copy())
            return locate_pickup(frame, mount, geometry, spec)
        _, frames, measured, shot = read_grasp_take(folder, ep, 0, None, config, "right", codec, locate)
        take = meta["takes"][str(ep)]
        if shot["depth_ns"] != take["depth_ns"] or shot["mcaps"] != take["mcaps"]:
            raise ValueError("Depth or episode provenance differs")
        np.testing.assert_allclose(shot["center_m"], take["center_m"], atol=1e-6)
        which = np.flatnonzero(ids == ep)
        times = np.array(sorted(measured))
        joints = np.stack([measured[t] for t in times])
        q, good = aligned(pairs[which].ravel(), times, joints)
        if not good.all():
            raise ValueError("Missing measured joints at wrist exposure")
        q = q.reshape(-1, 2, 38)
        if ep == meta["split"]["test"][0]:
            example_sha = replay_example(depth[0], pairs[which], q, frames)
            model["replay"] = dict(file=f"pickup-{name}-{example_sha[:12]}-replay.npz", sha256=example_sha,
                                   episode=ep, depth_ns=shot["depth_ns"], calibration=session["cameras"]["d435"]["calibration"],
                                   mcap_sha256=shot["depth_mcap_sha256"])
        orientation = approach_orientation(model, shot["center_m"])
        key = "bowl" if target == "right-cup" else target
        anchor = dict(target=key, landmark="bowl_center" if key=="bowl" else "whisk_upper_center",
                      camera="d435", source="fixed_depth", frame=config["ee_frame"], monotonic_ns=shot["depth_ns"],
                      side="right", sequence=1, session_id=session["session_id"], xyz_m=shot["center_m"])
        for i, q_pair in zip(which, q):
            t = pairs[i]
            start = perf_counter()
            visible, packed = mask.segment(config, target, [(s,frames[s],None) for s in t], ep)
            obs = dict(target=target, side="right", masks=packed, target_visible=visible, mask_sha256=meta["mask_sha256"],
                       stamps=t.tolist(), **{key:anchor})
            palms = np.stack([solver.forward(row)[0] for row in q_pair])
            point = runtime.predict(config, target, obs, palms)
            timings.append(1000*(perf_counter()-start))
            parity.append(1000*np.linalg.norm(point[0]-expected[i]))
            errors.append(1000*np.linalg.norm(point[0]-truth[i]))
            goal = final_position_goal(palms[-1], point, orientation)
            try:
                command = solve_grasp_goal(solver, q_pair[-1], q_pair[-1], 0, goal, None)
            except IKError as exc:
                failures[str(keys[i])] = str(exc)
                continue
            np.testing.assert_array_equal(command[7:], q_pair[-1,7:])
            ik_error.append(1000*np.linalg.norm(solver.forward(command)[0,:3,3]-goal[:3,3]))
    if max(parity) >= 2. or not ik_error or max(ik_error) > 1000*config["ik"]["position_tolerance_m"]:
        raise ValueError(f"Recorded inference or IK differs from the training contract: {max(parity):.2f} mm")
    report = dict(skill=name, checkpoint_sha256=sha, test_episodes=meta["split"]["test"], windows=len(errors),
                  ik_solved=len(ik_error), ik_rejections=failures, ik_max_mm=float(max(ik_error)),
                  runtime_offline_max_mm=float(max(parity)), error_p50_mm=float(np.median(errors)),
                  error_p95_mm=float(np.percentile(errors,95)), mask_dp_p95_ms=float(np.percentile(timings,95)))
    write(WORK / "runtime-replay.json", report)
    model["runtime_replay_sha256"] = digest(WORK / "runtime-replay.json")
    write(WORK / "deployment.json", model)
    print({k:v for k,v in report.items() if k != "ik_rejections"}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    check()
