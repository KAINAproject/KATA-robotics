"""Audit a completed sadocomplete dry-run against its recording and original eager DP adapter."""
import json
from pathlib import Path
import sys

import cv2
from geometry import Camera
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from kata import taught
from kata.grasp_geometry import grasp_window
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from policies.wrist_dp.native_contract import prepare_jpeg_bytes
from policies.wrist_dp.native_model import load_policy, model_inputs, predict_actions
from policies.wrist_dp.yakancatch_left_path import load_path, predict_path
from training.wrist_dp.cache_cupmovev3_umi_servo import ENCODER
from training.wrist_dp.grasp_mask import KettleMask


def recorded_tool_masks(camera, name, spec, case, indices, hand):
    model = KettleMask().cuda().eval()
    path = taught.checked(taught.ROOT / (name + "-mask.pt"), spec["mask_sha256"])
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
    images = []
    for index in indices:
        start, end = case["offsets"][index:index+2]
        bgr = camera.decode(case["jpegs"][start:end].tobytes(), hand)
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    rgb = torch.from_numpy(np.stack(images)).cuda().permute(0,3,1,2)
    with torch.autocast("cuda", dtype=torch.float16):
        return (model(rgb) > 0).cpu().numpy()


def audit_cup(directory, step, name, config, results, solver):
    spec = config["grasps"][name]
    side = spec["side"]
    hand = ("right", "left").index(side)
    stats = results[step-1]
    first, last = spec["start_frame"], spec["end_frame"]
    settings = config["cup_pick"]
    # Completed runs keep their own profile and their original 20-point chunk format.
    single_step = "prediction_steps" in settings
    stride = 1 if single_step else settings["replan_frames"]
    horizon = settings["prediction_steps"] if single_step else 20
    assert stats["first_frame"] == results[step-2]["last_frame"] == first
    assert stats["last_frame"] == results[step]["first_frame"] == last
    assert stats["side"] == side and stats["checkpoint_sha256"] == spec["checkpoint_sha256"]
    assert stats["horizon"] == horizon and stats["predictions"] == len(range(first,last,stride))
    receipt = stats["outputs"]["last_motion_receipt"]
    following = json.loads((directory/f"step-{step+1}/request.json").read_bytes())
    assert following["inputs"]["last_motion_receipt"] == receipt
    with np.load(taught.checked(directory/f"step-{step}/predictions.npz", stats["predictions_sha256"])) as data:
        raw, goals, issued = data["joint_predictions"], data["root_poses"], data["commands"]
        frames, stamps = data["frames"], data["stamps_ns"]
        targets = data["target_commands"] if single_step else issued
        if single_step:
            anchors = data["prediction_anchor_joints"]
            assert anchors.shape == (len(frames),38) and np.isfinite(anchors).all()
            assert data["inference_ms"].shape == (len(frames),) and np.all(data["inference_ms"] > 0)
    np.testing.assert_array_equal(frames, np.arange(first,last,stride))
    np.testing.assert_array_equal(issued[-1],receipt["command"])
    assert raw.shape == (len(frames),horizon,38) and np.isfinite(raw).all()
    assert goals.shape == (len(frames),horizon,4,4) and issued.shape == targets.shape == (len(frames),38)
    assert np.all(np.diff(stamps[:,1])>0) and np.all((np.diff(stamps)>=75e6) & (np.diff(stamps)<=125e6))
    cmds = taught.asset(config,"trajectory.npz")["commands"]
    other = np.r_[7:38] if hand == 0 else np.r_[0:19,26:38]
    for f,q,path in zip(frames,targets,goals,strict=True):
        count = min(stride,last-f)
        np.testing.assert_array_equal(q[other], cmds[f+count,other])
        goal = path[0 if single_step else count]
        actual = solver.forward(q)[hand]
        assert np.linalg.norm(actual[:3,3] - goal[:3,3]) <= config["ik"]["position_tolerance_m"]
        assert Rotation.from_matrix(actual[:3,:3].T @ goal[:3,:3]).magnitude() <= config["ik"]["rotation_tolerance_rad"]

    # Recreate the middle prediction from native JPEGs and interpolated measurements in the original episode.
    tick = len(frames)//2
    source = taught.arrays("cup-pick/observations.npz",config["cup_pick"]["observation_sha256"])
    folder = taught.ROOT/"cup-pick"/side
    taught.checked(folder/"policy.pt",spec["checkpoint_sha256"])
    model, meta = load_policy(folder)
    images, joints = [], []
    for stamp in stamps[tick]:
        stereo = []
        for camera in ("wrist_left","wrist_right"):
            i = np.argmin(abs(source[camera+"_ns"]-stamp))
            assert abs(source[camera+"_ns"][i]-stamp) <= 50_000_000
            a,b = source[camera+"_offsets"][i:i+2]
            stereo.append(prepare_jpeg_bytes(source[camera+"_jpegs"][a:b].tobytes(),meta["preprocessing"]))
        images.append(stereo)
        jt = source["joint_ns"]
        hi = np.searchsorted(jt,stamp)
        ratio = (stamp-jt[hi-1])/(jt[hi]-jt[hi-1])
        joints.append(source["joints"][hi-1]*(1-ratio) + source["joints"][hi]*ratio)
    obs = model_inputs(torch.tensor(np.array(joints)[None],dtype=torch.float32),torch.from_numpy(np.array(images)[None]),"cuda")
    noise = torch.randn((1,24,38),device="cuda",generator=torch.Generator(device="cuda").manual_seed(config["cup_pick"]["seed"]))
    if single_step:
        model.n_action_steps = 1 + horizon
        model.horizon = 4 * ((model.n_obs_steps - 1 + model.n_action_steps + 3) // 4)
        noise = noise[:, :model.horizon].contiguous()
    model.num_inference_steps = settings["ddim_steps"]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        independent = predict_actions(model,obs,noise)[0].float().cpu().numpy()
    if single_step:
        np.testing.assert_allclose(anchors[tick], independent[0], rtol=0, atol=1e-5)
    np.testing.assert_allclose(raw[tick],independent[1:] if single_step else independent,rtol=0,atol=1e-5)
    measured = solver.forward(joints[-1])[hand]
    path = np.stack([solver.forward(q)[hand] for q in independent])
    if single_step:
        assert frames[tick]-first >= settings["entry_blend_frames"]
        np.testing.assert_allclose(goals[tick], measured @ np.linalg.inv(path[0]) @ path[1:], atol=1e-7)
    else:
        np.testing.assert_allclose(goals[tick,0],measured,atol=1e-7)
    np.testing.assert_allclose(goals[tick,-1],measured@np.linalg.inv(path[0])@path[-1],atol=1e-7)
    print(f"{name}: {len(frames)} real predictions, stereo replay and FK/IK handoff verified",flush=True)


@torch.inference_mode()
def main(directory):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    def read(path):
        return json.loads(path.read_bytes())

    state = read(directory / "state.json")
    assert state["task"] == "sadocomplete" and state["mode"] == "recorded" and state["state"] == "complete"
    assert state["io"]["robot_commands_sent"] is False and not state["io"]["fault"]
    config = read(directory / "profiles/sadocomplete.json")
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    camera = Camera()
    results = state["results"]
    calls = [json.loads(line) for line in (directory / "skill-calls.jsonl").read_text().splitlines()]
    direct = [call for call in calls if call["parent"] is None and call["event"] == "call" and call["step"] > 0]
    plan_file = directory / "task-plan.json"
    selected = {f"grasp-{name}-dp" for name in config["grasps"]}
    if plan_file.exists():
        plan = read(plan_file)
        selected = {a["refinement"]["skill"] for a in plan["actions"] if a["refinement"]}
        assert [s["skill"] for s in plan["steps"]] == [c["skill"] for c in direct]
        assert len(results) == len(direct)
        cursor = 0
        for i, step in enumerate(plan["steps"][2:-1], 2):
            motion = results[i]
            assert motion["first_frame"] == cursor < motion["last_frame"]
            if step["skill"] == "replay-taught-section":
                assert (cursor, motion["last_frame"]) == (step["args"]["first_frame"], step["args"]["last_frame"])
            else:
                assert step["skill"] in selected
            inputs = read(directory/f"step-{i+1}/request.json")["inputs"]
            assert inputs["last_motion_receipt"] == results[i-1]["outputs"]["last_motion_receipt"]
            cursor = motion["last_frame"]
        assert cursor == plan["teaching"]["frames"]-1 and results[-1]["phase"] == "return"
    for name in ("right-cup","left-cup"):
        if f"grasp-{name}-dp" in selected and config["grasps"][name]["policy"] == "cup_pick":
            step, = [e["step"] for e in direct if e["skill"]==f"grasp-{name}-dp"]
            audit_cup(directory,step,name,config,results,solver)
    path_grasps = [name for name,spec in config["grasps"].items()
                   if f"grasp-{name}-dp" in selected and spec["policy"] != "cup_pick"]
    if path_grasps:
        visual, settings = load_umi_encoder(ENCODER, "cuda")
    for name in path_grasps:
        spec = grasp_window(config, name, taught.ROOT)
        guided = "grasp_control" in config
        side = spec["side"]
        hand = ("right", "left").index(side)
        step, = [e["step"] for e in direct if e["skill"]==f"grasp-{name}-dp"]
        folder = directory / f"step-{step}"
        stats = results[step-1]
        assert stats["side"] == side and stats["checkpoint_sha256"] == spec["checkpoint_sha256"]
        assert stats["first_frame"] == results[step-2]["last_frame"] == spec["start_frame"]
        assert stats["last_frame"] == results[step]["first_frame"] == spec["end_frame"]
        assert (read(directory/f"step-{step+1}"/"request.json")["inputs"]["last_motion_receipt"]
                == stats["outputs"]["last_motion_receipt"])
        with np.load(taught.checked(folder/"predictions.npz",stats["predictions_sha256"])) as data:
            local, root = data["palm_local"], data["root_poses"]
            stamps, commands = data["stamps_ns"], data["commands"]
            frames = data["frames"] if guided or spec["policy"] == "cup_path" else np.arange(spec["start_frame"],spec["end_frame"])
            if guided or spec["policy"] == "cup_path":
                applied, targets = data["applied_goals"], data["target_commands"]
            if guided:
                logged_xyz, logged_deltas = data["measured_xyz_m"], data["translation_m"]
                logged_distances, logged_converged = data["distance_m"], data["converged"]
                measured_stamps, measured_xyz = data["settling_stamps_ns"], data["settling_xyz_m"]
                offsets = data["settling_offsets"]
        n = stats["predictions"]
        if spec.get("action_target") == "final_grasp_xyz_in_latest_palm":
            from kata.trajectory.grasp_path import GraspPolicies, measured_grasp_pose
            case = taught.arrays(spec["wrist_path"],spec["wrist_sha256"])
            indices = np.searchsorted(case["stamps"],stamps)
            np.testing.assert_array_equal(case["stamps"][indices],stamps)
            assert local.shape==(n,1,3) and root.shape==(n,1,4,4) and stats["termination"]["converged"]
            latest = np.stack([solver.forward(q)[hand] for q in case["joints"][indices[:,1]]])
            xyz = np.einsum("nij,nj->ni",latest[:,:3,:3],local[:,0])+latest[:,:3,3]
            np.testing.assert_allclose(root[:,0,:3,3],xyz,atol=1e-7)
            attitude = measured_grasp_pose(config,spec,solver,hand)[:3,:3]
            np.testing.assert_allclose(root[:,0,:3,:3],np.broadcast_to(attitude,(n,3,3)),atol=1e-7)
            actual = np.stack([solver.forward(q)[hand] for q in targets])
            assert np.max(np.linalg.norm(actual[:,:3,3]-applied[:,:3,3],axis=1))<=config["ik"]["position_tolerance_m"]
            shot = stats["fixed_"+name]
            assert shot["monotonic_ns"] < stamps[0,0] and shot["landmark"]==spec["recorded_depth"]["landmark"]
            tick = n//2
            masks = recorded_tool_masks(camera, name, spec, case, indices[tick], hand)
            palms = np.stack([solver.forward(q)[hand] for q in case["joints"][indices[tick]]])
            policies = GraspPolicies(visual,settings,config["encoder_sha256"])
            centers = np.repeat([shot["xyz_m"]], len(masks), axis=0)
            np.testing.assert_allclose(policies.predict_masks(config,name,masks,palms,bowl_xyz=centers),local[tick],atol=.002)
            np.testing.assert_array_equal(commands[-1],stats["outputs"]["last_motion_receipt"]["command"])
            continue
        movement_count = n-1 if guided else n
        np.testing.assert_array_equal(frames, np.arange(spec["start_frame"],spec["start_frame"]+n))
        assert local.shape == (n,10,6) and commands.shape == (movement_count,38) and root.shape == (n,10,4,4)
        assert np.all(np.diff(stamps[:,1])>0) and np.all((np.diff(stamps) >= 75e6) & (np.diff(stamps) <= 125e6))
        np.testing.assert_array_equal(commands[-1], stats["outputs"]["last_motion_receipt"]["command"])
        if guided:
            case = taught.arrays(spec["wrist_path"],spec["wrist_sha256"])
        elif spec["policy"] == "cup_path":
            raw = taught.arrays("cup-pick/observations.npz",config["cup_pick"]["observation_sha256"])
            cam = "wrist_" + side
            ts = raw[cam+"_ns"]
            origin = int(raw["origin_ns"])
            joints_ts = raw["joint_ns"]
            q = np.column_stack([np.interp(ts-origin,joints_ts-origin,col) for col in raw["joints"].T])
            hi = np.searchsorted(joints_ts,ts).clip(1,len(joints_ts)-1)
            gap = joints_ts[hi]-joints_ts[hi-1] > 50_000_000
            nearest = np.where(ts-joints_ts[hi-1] <= joints_ts[hi]-ts, hi-1, hi)
            q[gap] = raw["joints"][nearest[gap]]
            case = dict(stamps=ts,joints=q,offsets=raw[cam+"_offsets"],jpegs=raw[cam+"_jpegs"])
        else:
            case = taught.asset(config, name+"-wrist.npz")
        if guided or spec["policy"] == "cup_path":
            blend = config["cup_pick"]["entry_blend_frames"] if spec["policy"] == "cup_path" else 0
            np.testing.assert_allclose(root[blend:movement_count,0],applied[blend:],atol=1e-7)
            assert stats["horizon"] == 10 and len(applied) == len(targets) == movement_count
            other = np.r_[7:38] if hand == 0 else np.r_[0:19,26:38]
            teaching = taught.asset(config, "trajectory.npz")["commands"]
            idx = np.minimum(frames[:movement_count]+1,spec.get("preclosure_frame",spec["end_frame"]))
            np.testing.assert_array_equal(targets[:,other], teaching[idx][:,other])
            actual = np.stack([solver.forward(cmd)[hand] for cmd in targets])
            assert max(np.linalg.norm(actual[:,:3,3]-applied[:,:3,3],axis=-1)) <= config["ik"]["position_tolerance_m"]
            delta = Rotation.from_matrix(actual[:,:3,:3].transpose(0,2,1) @ applied[:,:3,:3])
            assert max(delta.magnitude()) <= config["ik"]["rotation_tolerance_rad"]
        indices = np.searchsorted(case["stamps"], stamps)
        np.testing.assert_array_equal(case["stamps"][indices], stamps)
        latest = np.stack([solver.forward(q)[hand] for q in case["joints"][indices[:,1]]])
        if guided:
            rules = config["grasp_control"]
            xyz = latest[:,:3,3]
            errors = np.linalg.norm(xyz-spec["grasp_xyz_m"],axis=1)
            corrections = np.linalg.norm(local[:,0,:3].astype(float),axis=1)
            np.testing.assert_allclose(logged_xyz, xyz, atol=1e-8)
            np.testing.assert_allclose(logged_deltas, corrections, atol=1e-8)
            np.testing.assert_allclose(logged_distances, errors, atol=1e-8)
            assert offsets.shape == (n+1,) and offsets[0] == 0 and offsets[-1] == len(measured_stamps)
            assert np.all(np.diff(offsets) >= 1) and np.all(np.diff(measured_stamps) > 0)
            clock = stamps[:,1]
            np.testing.assert_array_equal(measured_stamps[offsets[1:]-1], clock)
            raw_idx = np.searchsorted(case["stamps"],measured_stamps)
            np.testing.assert_array_equal(case["stamps"][raw_idx],measured_stamps)
            recorded_poses = np.stack([solver.forward(q)[hand] for q in case["joints"][raw_idx]])
            recorded_xyz = recorded_poses[:,:3,3]
            np.testing.assert_allclose(recorded_xyz,measured_xyz,atol=1e-8)
            exits = []
            for tick,stop_offset in enumerate(offsets[1:]):
                end = stop_offset-1
                if end < 2:
                    continue
                # The shortest admissible recent measured window also has the smallest diameter.
                begin = min(end-2, np.searchsorted(measured_stamps,clock[tick]-round(rules["settled_seconds"]*1e9),side="right")-1)
                if begin < 0:
                    continue
                window = recorded_xyz[begin:end+1]
                rotation = recorded_poses[begin:end+1,:3,:3]
                angles = Rotation.from_matrix((rotation[:,None] @ rotation[None,:].swapaxes(-1,-2)).reshape(-1,3,3))
                if (np.max(np.diff(measured_stamps[begin:end+1])) <= round(2e9/config["reference"]["fps"])
                        and angles.magnitude().max() <= np.deg2rad(1)
                        and np.max(np.linalg.norm(window[:,None]-window[None,:],axis=2)) <= rules["settled_spread_m"]):
                    exits.append(tick)
            assert exits == [n-1] and np.flatnonzero(logged_converged).tolist() == exits
            stop = stats["termination"]
            assert stop["reason"] == "stationary" and stop["observed_ns"] == int(clock[-1])
            assert stop["observed_frame"] == int(frames[-1]) and stop["rejoin_frame"] == spec["grasp_frame"]
        relative = np.linalg.inv(latest)[:,None] @ root
        np.testing.assert_allclose(relative[:,:,:3,3], local[:,:,:3], atol=1e-7)
        rot = Rotation.from_rotvec(local[:,:,3:].reshape(-1,3)).as_matrix().reshape(n,10,3,3)
        np.testing.assert_allclose(relative[:,:,:3,:3], rot, atol=1e-6)

        # Recompute one full path from raw MCAP JPEGs with the saved training adapter.
        tick = n//2
        if spec["policy"] == "cup_path":
            from segmenter import WristMasks
            from kata.cup_grasp_mask import cup_masks
            bounds = [case["offsets"][i:i+2] for i in indices[tick]]
            masks = cup_masks(WristMasks(),[case["jpegs"][a:b].tobytes() for a,b in bounds],hand)
        else:
            masks = recorded_tool_masks(camera, name, spec, case, indices[tick], hand)
        assert masks[-1].any()
        camera_key = "wrist_"+side
        encoder = nn.Sequential(visual.key_transform_map[camera_key], visual.key_model_map[camera_key])
        model = load_path(taught.ROOT/(name+"-path.pt"))
        palms = np.stack([solver.forward(q)[hand] for q in case["joints"][indices[tick]]])
        eager = predict_path(model, encoder, settings, np.stack(masks), palms)
        position = np.linalg.norm(eager[:,:3]-local[tick,:,:3],axis=1).max()
        rotation = (Rotation.from_rotvec(eager[:,3:]).inv()*Rotation.from_rotvec(local[tick,:,3:])).magnitude().max()
        assert position <= config["ik"]["position_tolerance_m"] and rotation <= config["ik"]["rotation_tolerance_rad"]
        ticks = [c["monotonic_ns"] for c in calls if c["step"]==step and c["event"]=="call" and c["skill"]=="observe-grasp-wrist"]
        assert len(ticks) == n
        print(f"{name} {side} {n} paths, median update {np.median(np.diff(ticks)[1:])/1e6:.1f} ms, "
              f"eager max difference {position*1000:.3f} mm / {np.rad2deg(rotation):.3f} deg")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
