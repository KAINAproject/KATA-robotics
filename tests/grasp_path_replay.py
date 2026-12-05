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
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from policies.wrist_dp.native_contract import prepare_jpeg_bytes
from policies.wrist_dp.native_model import load_policy, model_inputs, predict_actions
from policies.wrist_dp.yakancatch_left_path import load_path, predict_path
from training.wrist_dp.cache_cupmovev3_umi_servo import ENCODER
from training.wrist_dp.grasp_mask import KettleMask


def audit_cup(directory, step, name, config, results, solver):
    spec = config["grasps"][name]
    side = spec["side"]
    hand = ("right", "left").index(side)
    stats = results[step-1]
    first, last = spec["start_frame"], spec["end_frame"]
    stride = config["cup_pick"]["replan_frames"]
    assert stats["first_frame"] == results[step-2]["last_frame"] == first
    assert stats["last_frame"] == results[step]["first_frame"] == last
    assert stats["side"] == side and stats["checkpoint_sha256"] == spec["checkpoint_sha256"]
    assert stats["horizon"] == 20 and stats["predictions"] == len(range(first,last,stride))
    receipt = stats["outputs"]["last_motion_receipt"]
    following = json.loads((directory/f"step-{step+1}/request.json").read_bytes())
    assert following["inputs"]["last_motion_receipt"] == receipt
    with np.load(taught.checked(directory/f"step-{step}/predictions.npz", stats["predictions_sha256"])) as data:
        raw, goals, issued = data["joint_predictions"], data["root_poses"], data["commands"]
        frames, stamps = data["frames"], data["stamps_ns"]
    np.testing.assert_array_equal(frames, np.arange(first,last,stride))
    np.testing.assert_array_equal(issued[-1],receipt["command"])
    assert raw.shape == (len(frames),20,38) and np.isfinite(raw).all()
    assert np.all(np.diff(stamps[:,1])>0) and np.all((np.diff(stamps)>=75e6) & (np.diff(stamps)<=125e6))
    cmds = taught.asset(config,"trajectory.npz")["commands"]
    other = np.r_[7:38] if hand == 0 else np.r_[0:19,26:38]
    for f,q,path in zip(frames,issued,goals,strict=True):
        count = min(stride,last-f)
        np.testing.assert_array_equal(q[other], cmds[f+count,other])
        assert np.linalg.norm(solver.forward(q)[hand,:3,3] - path[count,:3,3]) <= config["ik"]["position_tolerance_m"]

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
    model.num_inference_steps = config["cup_pick"]["ddim_steps"]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        independent = predict_actions(model,obs,noise)[0].float().cpu().numpy()
    np.testing.assert_allclose(raw[tick],independent,rtol=0,atol=1e-5)
    measured = solver.forward(joints[-1])[hand]
    path = np.stack([solver.forward(q)[hand] for q in independent])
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
    visual, settings = load_umi_encoder(ENCODER, "cuda")
    results = state["results"]
    calls = [json.loads(line) for line in (directory / "skill-calls.jsonl").read_text().splitlines()]
    for name in ("right-cup","left-cup"):
        if name in config["grasps"]:
            step, = [e["step"] for e in calls if e["parent"] is None and e["event"]=="call" and e["skill"]==f"grasp-{name}-dp"]
            audit_cup(directory,step,name,config,results,solver)
    for name in ("kettle", "chakin"):
        spec = config["grasps"][name]
        side = spec["side"]
        hand = ("right", "left").index(side)
        step, = [e["step"] for e in calls if e["parent"] is None and e["event"]=="call" and e["skill"]==f"grasp-{name}-dp"]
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
        n = stats["last_frame"] - stats["first_frame"]
        assert local.shape == (n,10,6) and commands.shape == (n,38) and root.shape == (n,10,4,4)
        assert np.all(np.diff(stamps[:,1])>0) and np.all((np.diff(stamps) >= 75e6) & (np.diff(stamps) <= 125e6))
        np.testing.assert_array_equal(commands[-1], stats["outputs"]["last_motion_receipt"]["command"])
        case = taught.asset(config, name+"-wrist.npz")
        indices = np.searchsorted(case["stamps"], stamps)
        np.testing.assert_array_equal(case["stamps"][indices], stamps)
        latest = np.stack([solver.forward(q)[hand] for q in case["joints"][indices[:,1]]])
        relative = np.linalg.inv(latest)[:,None] @ root
        np.testing.assert_allclose(relative[:,:,:3,3], local[:,:,:3], atol=1e-7)
        rot = Rotation.from_rotvec(local[:,:,3:].reshape(-1,3)).as_matrix().reshape(n,10,3,3)
        np.testing.assert_allclose(relative[:,:,:3,:3], rot, atol=1e-6)

        # Recompute one full path from raw MCAP JPEGs with the saved training adapter.
        tick = n//2
        mask_model = KettleMask().cuda().eval()
        mask_model.load_state_dict(torch.load(taught.ROOT/(name+"-mask.pt"), weights_only=True, map_location="cpu")["model"])
        masks = []
        for i in indices[tick]:
            a, b = case["offsets"][i:i+2]
            bgr = camera.decode(case["jpegs"][a:b].tobytes(), hand)
            rgb = torch.from_numpy(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).cuda().permute(2,0,1)[None]
            with torch.autocast("cuda", dtype=torch.float16):
                masks.append((mask_model(rgb)[0] > 0).cpu().numpy())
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
