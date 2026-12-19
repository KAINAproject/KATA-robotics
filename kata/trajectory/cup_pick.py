"""Run the side-specific native stereo Cup Pick DPs in a complete teaching episode."""
from time import monotonic_ns

import numpy as np
import torch
from policies.reference_replay.pick_place_phases import interpolate_pose
from policies.reference_replay.pinocchio_ik import ARM_INDICES, TablePinocchioIK
from policies.wrist_dp.native_contract import decode_native_jpeg
from policies.wrist_dp.native_model import load_policy, model_inputs, predict_actions

from kata import taught
from kata.detection import ObservationUnavailable
from kata.modules import step_dir
from kata.motion_client import RemoteMotion
from . import preview, taught_replay
from .artifacts import boundary_result, save_arrays


class CupPickPolicies:
    def __init__(self):
        self.models = {}

    @torch.inference_mode()
    def prepare(self, config, spec):
        settings = config["cup_pick"]
        key = (spec["side"], spec["checkpoint_sha256"], spec["metadata_sha256"], settings["ddim_steps"], settings["seed"])
        if key not in self.models:
            folder = taught.ROOT / "cup-pick" / spec["side"]
            taught.checked(folder / "wrist_dp.json", spec["metadata_sha256"])
            taught.checked(folder / "policy.pt", spec["checkpoint_sha256"])
            model, meta = load_policy(folder)
            io = meta["input_contract"]
            if (meta["training_side"] != spec["side"] or io["n_action_steps"] != 20 or io["fps"] != config["reference"]["fps"]
                    or meta["spatial_contract"]["inference_entry_radius_m"] != settings["entry_radius_m"]
                    or not 1 <= settings["ddim_steps"] <= model.noise_scheduler.config.num_train_timesteps):
                raise ValueError("Wrong side, cadence or action contract for Cup Pick DP")
            model.num_inference_steps = settings["ddim_steps"]
            rng = torch.Generator(device="cuda").manual_seed(settings["seed"])
            noise = torch.randn((1,io["horizon"],38), generator=rng, device="cuda")
            images = torch.zeros((1,2,2,*io["image_size_hw"],3), dtype=torch.uint8)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predict_actions(model, model_inputs(torch.zeros(1,2,38), images, "cuda"), noise)
            torch.cuda.synchronize()
            self.models[key] = model, meta, noise
        return self.models[key]

    @torch.inference_mode()
    def predict(self, config, spec, observation):
        model, meta, noise = self.prepare(config, spec)
        joints = np.asarray(observation["joints"], dtype=np.float32)
        rows = observation["images"]
        if joints.shape != (2,38) or not np.isfinite(joints).all() or len(rows) != 2 or any(len(row)!=2 for row in rows):
            raise ValueError("Cup Pick DP requires two stereo wrist images and measured joint states per history")
        images = np.stack([[decode_native_jpeg(jpeg, meta["preprocessing"]) for jpeg in row] for row in rows])
        obs = model_inputs(torch.from_numpy(joints[None]), torch.from_numpy(images[None]), "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actions = predict_actions(model, obs, noise)[0].float().cpu().numpy()
        if actions.shape != (20,38) or not np.isfinite(actions).all():
            raise ValueError("Cup Pick DP returned an invalid joint trajectory")
        return actions


def grasp(job, config, name, predict, stop):
    spec, settings = config["grasps"][name], config["cup_pick"]
    side, first, last = spec["side"], spec["start_frame"], spec["end_frame"]
    hand = ("right", "left").index(side)
    arm = ARM_INDICES[hand]
    _, commands, times, nominal = taught_replay.load(job, config)
    current = taught_replay.start_command(job, first)
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    motion = RemoteMotion.for_skill(job, stop)
    after = 0 if job["mode"] == "recorded" else job["inputs"]["last_motion_receipt"]["sent_ns"]
    stride = settings["replan_frames"]
    if not 1 <= stride < 20:
        raise ValueError("Cup Pick update interval exceeds the model horizon")
    predictions, paths, stamps, receipts, frames = [], [], [], [], []
    for frame in range(first, last, stride):
        motion.check()
        observed = job.ask("observe-cup-wrists", target=name, frame=frame, after_ns=after)
        older, latest = observed["stamps"]
        if (observed["target"] != name or observed["side"] != side or latest != observed["observed_ns"]
                or latest <= after or not 75_000_000 <= latest-older <= 125_000_000):
            raise ValueError("Cup Pick requires fresh observations from the requested grasp")
        after = latest
        palm = solver.forward(np.asarray(observed["joints"][-1]))[hand]
        if frame == first and np.linalg.norm(palm[:3,3] - nominal[last,hand,:3,3]) > settings["entry_radius_m"]:
            raise ValueError("茶碗の把持開始位置がDPの接近範囲外です")
        actions = predict(config, spec, observed)
        count = min(stride, last-frame)
        chunk = commands[frame:frame+count+1].copy()
        chunk[0] = current
        # The native model predicts absolute training joint poses. Apply its relative palm path at the actual grasp.
        raw = np.stack([solver.forward(q)[hand] for q in actions])
        relative = np.linalg.inv(raw[0]) @ raw
        goals = palm @ relative
        entry = solver.forward(current)[hand]
        for i in range(1,count+1):
            blend = min(i/settings["entry_blend_frames"], 1.)
            base = interpolate_pose(entry, palm, blend*blend*(3-2*blend))
            target = base @ relative[i]
            seed = chunk[i].copy()
            seed[arm] = chunk[i-1,arm]
            chunk[i], _ = solver.solve(target, commands[frame+i], seed, hand)
            goals[i] = target
        if not np.isfinite(chunk).all() or np.max(np.abs(chunk)) > 3.14:
            raise ValueError("Cup Pick joint command is outside the robot command contract")
        if job["mode"] == "live" and monotonic_ns()-after > config["cameras"]["max_age_ms"]*1_000_000:
            raise ObservationUnavailable("茶碗の把持指令の計算中に観測の有効時間を超えました")
        preview.prediction(job, side, goals[:last-frame+1,:3,3], after, reference_frame=frame)
        motion.segment(name + "_grasp_dp", chunk, times[frame:frame+count+1], first_frame=frame)
        current = motion.last_command
        predictions.append(actions)
        paths.append(goals)
        receipts.append(current)
        frames.append(frame)
        stamps.append(observed["stamps"])
    if job["mode"] == "live":
        from .grasp_path import settled_grasp_command
        tolerance = config.get("grasp_control", {}).get("settled_radius_m", .005)
        if settled_grasp_command(motion, solver, hand, after, config, goals[count, :3, 3], tolerance) is None:
            raise ObservationUnavailable("茶碗への接近後に掌の静止を確認できませんでした")
    checksum = save_arrays(step_dir(job)/"predictions.npz", joint_predictions=predictions, root_poses=paths, frames=frames,
                           stamps_ns=stamps, commands=receipts)
    return dict(target=name, side=side, predictions=len(frames), horizon=20, checkpoint_sha256=spec["checkpoint_sha256"],
                predictions_sha256=checksum, **boundary_result(job, motion, first, last, "last_motion"))
