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
from policies.wrist_dp.yakancatch_left_path import load_path, predict_path
from training.wrist_dp.cache_cupmovev3_umi_servo import ENCODER
from training.wrist_dp.grasp_mask import KettleMask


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
