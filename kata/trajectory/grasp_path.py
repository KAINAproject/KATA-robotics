"""Replan a one-second palm-local path during a taught pre-grasp window."""
import base64
from itertools import count
from time import monotonic, monotonic_ns
import zlib

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from policies.reference_replay.pick_place_phases import interpolate_pose
from policies.reference_replay.pinocchio_ik import ARM_INDICES, TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import anchor_grasp_io
from policies.wrist_dp.ee_mask_resnet import precision_context
from policies.wrist_dp.yakancatch_left_path import load_path, palm_state

from kata import taught
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import GraspConvergence, grasp_window
from kata.modules import step_dir, write
from kata.motion_client import RemoteMotion
from . import preview, taught_replay
from .artifacts import boundary_result, save_arrays


class CapturedPath:
    """Keep the fixed 2-frame encoder and eight DDIM steps on the inference worker."""
    def __init__(self, model, visual, encoder_config):
        camera = "wrist_" + model.grasp_side
        transform = visual.key_transform_map[camera]
        if type(transform[-1]).__name__ != "ImageNetNormalization":
            raise ValueError("Unexpected pretrained wrist normalization")
        preprocess = nn.Sequential(*list(transform.children())[:-1])
        backbone = visual.key_model_map[camera]
        self.model = model
        self.mean = torch.tensor([.485,.456,.406], device="cuda").view(1,3,1,1)
        self.std = torch.tensor([.229,.224,.225], device="cuda").view(1,3,1,1)
        self.masks = torch.zeros((2,1,224,392), device="cuda", dtype=torch.uint8)
        self.state = torch.zeros((1,2,9), device="cuda")
        self.noise = torch.randn((1,10,6), generator=torch.Generator().manual_seed(156)).cuda()

        def compute():
            plane = F.interpolate(self.masks.float(), size=(512,512), mode="nearest")
            rgb = plane.expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
            with precision_context(encoder_config):
                features = backbone((preprocess(rgb)-self.mean)/self.std)
            return self.model.sample_with_noise(features.float()[None], self.state, self.noise)[0]

        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                compute()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = compute()

    def predict(self, masks, palms):
        with torch.cuda.stream(self.stream):
            self.masks.copy_(torch.from_numpy(np.stack(masks)[:, None]))
            self.state.copy_(torch.from_numpy(palm_state(palms)[None]))
            self.graph.replay()
            return self.output.cpu().numpy()


class GraspPolicies:
    def __init__(self, visual, encoder_config, encoder_sha256):
        self.visual = visual
        self.encoder_config = encoder_config
        self.encoder_sha256 = encoder_sha256
        self.models = {}

    @torch.inference_mode()
    def prepare(self, config, name):
        spec = config["grasps"][name]
        if config["encoder_sha256"] != self.encoder_sha256:
            raise ValueError("Grasp encoder identity differs")
        key = (name, spec["checkpoint_sha256"])
        if key not in self.models:
            path = taught.checked(taught.ROOT / (name + "-path.pt"), spec["checkpoint_sha256"])
            model = load_path(path)
            if model.grasp_side != spec["side"] or model.horizon != anchor_grasp_io(spec["side"])["output_shape"][0]:
                raise ValueError("Wrong grasp side or prediction horizon")
            self.models[key] = CapturedPath(model, self.visual, self.encoder_config)
        return self.models[key]

    @torch.inference_mode()
    def predict(self, config, name, observation, palms):
        spec = config["grasps"][name]
        if (observation["target"] != name or observation["side"] != spec["side"]
                or observation["mask_sha256"] != spec["mask_sha256"]):
            raise ValueError("Grasp target, camera or mask identity differs")
        stamps = observation["stamps"]
        if len(stamps) != 2 or not 75_000_000 <= stamps[1]-stamps[0] <= 125_000_000:
            raise ValueError("Expected two grasp observations 75–125 ms apart")
        masks = []
        for encoded in observation["masks"]:
            decoder = zlib.decompressobj()
            packed = decoder.decompress(base64.b64decode(encoded, validate=True), 224*392//8 + 1)
            if len(packed) != 224*392//8 or not decoder.eof or decoder.unused_data:
                raise ValueError("Invalid grasp mask length")
            masks.append(np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(224,392))
        if len(masks) != 2 or not masks[-1].any():
            raise ValueError("Cannot predict a grasp without the current object mask")
        return self.predict_masks(config, name, masks, palms)

    @torch.inference_mode()
    def predict_masks(self, config, name, masks, palms):
        """Predict from two rectified binary masks on the model owner's CUDA stream."""
        path = self.prepare(config, name).predict(masks, palms)
        if path.shape != (10,6) or not np.isfinite(path).all():
            raise ValueError("Expected ten finite palm-local XYZ/rotation-vector waypoints")
        return path


def root_path(palm, waypoints):
    delta = np.broadcast_to(np.eye(4), (len(waypoints), 4, 4)).copy()
    delta[:, :3, 3] = waypoints[:, :3]
    delta[:, :3, :3] = Rotation.from_rotvec(waypoints[:, 3:]).as_matrix()
    return palm @ delta


def grasp_waypoint(solver, reference, current, hand, palm, predicted, *, cup, entry_offset, tick):
    """Apply the first palm-local prediction with the same entry blend and IK on every backend."""
    base = palm
    if cup and tick < cup["entry_blend_frames"]:
        t = (tick+1) / cup["entry_blend_frames"]
        base = interpolate_pose(entry_offset @ palm, palm, t*t*(3-2*t))
    goal = root_path(base, predicted[:1])[0]
    seed = reference.copy()
    seed[ARM_INDICES[hand]] = current[ARM_INDICES[hand]]
    command, _ = solver.solve(goal, reference, seed, hand)
    if cup and (not np.isfinite(command).all() or np.max(abs(command)) > 3.14):
        raise ValueError("Cup joint command is outside the robot command contract")
    return command, goal


def grasp(job, config, name, predict, stop):
    spec = grasp_window(config, name, taught.ROOT)
    side = spec["side"]
    hand = ("right", "left").index(side)
    first, rejoin = spec["start_frame"], spec["end_frame"]
    preclosure = spec.get("preclosure_frame", rejoin)
    rules = config.get("grasp_control")
    gate = GraspConvergence(rules, spec["grasp_xyz_m"], config["reference"]["fps"]) if rules else None
    _, commands, _, nominal = taught_replay.load(job, config)
    cup = config["cup_pick"] if spec["policy"] == "cup_path" else None
    current = taught_replay.start_command(job, first)
    motion = RemoteMotion.for_skill(job, stop)
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    after = 0 if job["mode"] == "recorded" else job["inputs"]["last_motion_receipt"]["sent_ns"]
    path_rows, rooted, stamps, issued = [], [], [], []
    targets, applied, inference_ms, measured_xyz = [], [], [], []
    checks, sample_stamps, sample_xyz, sample_offsets = [], [], [], [0]
    slot = monotonic()
    period = 1/config["reference"]["fps"]
    pending = None
    for frame in count(first):
        if gate is None and frame >= rejoin:
            break
        if gate and job["mode"] == "recorded" and frame > spec["recorded_until_frame"]:
            break
        stop.wait(max(0., slot-monotonic()))
        motion.check()
        observed = job.ask("observe-grasp-wrist", target=name, frame=frame, after_ns=after)
        if observed["observed_ns"] <= after or observed["stamps"][-1] != observed["observed_ns"]:
            raise ValueError("Grasp observation was already consumed")
        after = observed["observed_ns"]
        palms = np.stack([solver.forward(np.asarray(q))[hand] for q in observed["joints"]])
        if cup and frame == first:
            if not gate and np.linalg.norm(palms[-1,:3,3] - nominal[rejoin,hand,:3,3]) > cup["entry_radius_m"]:
                raise ValueError("茶碗の把持開始位置がDPの接近範囲外です")
            entry_offset = solver.forward(current)[hand] @ np.linalg.inv(palms[-1])
        started = monotonic()
        predicted = predict(config, name, observed, palms)
        inference_ms.append((monotonic() - started) * 1000)
        goals = root_path(palms[-1], predicted)
        path_rows.append(predicted)
        rooted.append(goals)
        stamps.append(observed["stamps"])
        xyz = palms[-1, :3, 3]
        measured_xyz.append(xyz)
        if job["mode"] == "live" and monotonic_ns()-after > config["cameras"]["max_age_ms"]*1_000_000:
            raise ObservationUnavailable("把持推論中に手首観測の有効時間を超えました")
        if gate:
            for stamp, joints in observed["settling_joints"] if frame > first else ():
                if stamp >= after:
                    raise ValueError("Settling measurement exceeds the evaluated wrist frame")
                position = solver.forward(np.asarray(joints))[hand,:3,3]
                gate.observe(stamp, position)
                sample_stamps.append(stamp)
                sample_xyz.append(position)
            check = gate.update(after, xyz, predicted[0])
            sample_stamps.append(after)
            sample_xyz.append(xyz)
            sample_offsets.append(len(sample_stamps))
            checks.append(check)
            if check["converged"]:
                break

        # Keep the fingers at the taught pre-grasp command until convergence.
        reference = commands[min(frame+1, preclosure)]
        command, goal = grasp_waypoint(solver, reference, current, hand, palms[-1], predicted,
                                      cup=cup, entry_offset=entry_offset if cup else None, tick=frame-first)
        if pending is not None:
            receipt = motion.waypoint_receipt(pending, cut=True)
            current = np.array(receipt["command"])
            issued.append(current)
        if job["mode"] == "live" and monotonic_ns()-after > config["cameras"]["max_age_ms"]*1_000_000:
            raise ObservationUnavailable("把持指令の計算中に手首観測の有効時間を超えました")
        pending = motion.begin_waypoint(name + "_grasp_dp", current, command, period)
        current = command
        shown_frame = min(frame, rejoin-1)
        shown = goals[:rejoin-shown_frame] if cup else goals
        preview.prediction(job, side, np.vstack([xyz, shown[:, :3, 3]]), after, reference_frame=shown_frame)
        targets.append(command)
        applied.append(goal)
        now = monotonic()
        slot = now + period if frame == first else max(slot + period, now)

    motion.last_receipt = motion.waypoint_receipt(pending, cut=True) if gate else motion.waypoint_receipt(pending)
    issued.append(motion.last_receipt["command"])
    diagnostics = {}
    extra = {}
    if gate:
        for key in ("translation_m", "distance_m", "samples", "dwell_ns", "converged"):
            diagnostics[key] = [row[key] for row in checks]
        diagnostics.update(measured_xyz_m=measured_xyz, settling_stamps_ns=sample_stamps,
                           settling_xyz_m=sample_xyz, settling_offsets=sample_offsets)
        check = checks[-1]
        termination = dict(reason="converged" if check["converged"] else "grasp_not_converged",
                           grasp_frame=spec["grasp_frame"], grasp_xyz_m=spec["grasp_xyz_m"],
                           observed_frame=first+len(stamps)-1, observed_ns=after, rejoin_frame=rejoin,
                           rotation_rad=float(np.linalg.norm(path_rows[-1][0,3:])), **check)
        extra["termination"] = termination
    directory = step_dir(job)
    digest = save_arrays(directory / "predictions.npz", palm_local=path_rows, root_poses=rooted,
                         stamps_ns=stamps, commands=issued, target_commands=targets, applied_goals=applied,
                         frames=np.arange(first, first+len(stamps)), inference_ms=inference_ms, **diagnostics)
    if gate:
        write(directory / "convergence.json", dict(**termination, predictions_sha256=digest))
        if not check["converged"]:
            raise GraspNotConverged(f"{name}の教示観測が終わるまでに把持位置で収束しませんでした")
    return dict(target=name, side=side, predictions=len(stamps), horizon=10, checkpoint_sha256=spec["checkpoint_sha256"],
                predictions_sha256=digest, **extra, **boundary_result(job, motion, first, rejoin, "last_motion"))
