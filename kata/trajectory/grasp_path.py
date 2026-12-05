"""Replan a one-second palm-local path during a taught pre-grasp window."""
import base64
from time import monotonic, monotonic_ns
from uuid import uuid4
import zlib

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from policies.reference_replay.pinocchio_ik import ARM_INDICES, TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import anchor_grasp_io
from policies.wrist_dp.ee_mask_resnet import precision_context
from policies.wrist_dp.yakancatch_left_path import load_path, palm_state

from kata import taught
from kata.detection import ObservationUnavailable
from kata.modules import step_dir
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
        path = self.prepare(config, name).predict(masks, palms)
        if path.shape != (10,6) or not np.isfinite(path).all():
            raise ValueError("Expected ten finite palm-local XYZ/rotation-vector waypoints")
        return path


def root_path(palm, waypoints):
    delta = np.broadcast_to(np.eye(4), (len(waypoints), 4, 4)).copy()
    delta[:, :3, 3] = waypoints[:, :3]
    delta[:, :3, :3] = Rotation.from_rotvec(waypoints[:, 3:]).as_matrix()
    return palm @ delta


def segment_receipt(job, motion, segment_id, *, cut):
    route = "cut-motion" if cut else "read-motion"
    while True:
        motion.check()
        state = job.ask(route, segment_id=segment_id, wait=.025)
        if state["done"]:
            return state
        if cut:
            # The first 50 Hz tick may still be claiming a just-submitted segment.
            motion.stop.wait(.005)


def grasp(job, config, name, predict, stop):
    spec = config["grasps"][name]
    side = spec["side"]
    hand = ("right", "left").index(side)
    first, last = spec["start_frame"], spec["end_frame"]
    _, commands, _, _ = taught_replay.load(job, config)
    current = taught_replay.start_command(job, first)
    motion = RemoteMotion.for_skill(job, stop)
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    after = 0 if job["mode"] == "recorded" else job["inputs"]["last_motion_receipt"]["sent_ns"]
    path_rows, rooted, stamps, issued = [], [], [], []
    slot = monotonic()
    period = 1/config["reference"]["fps"]
    pending = None
    for frame in range(first, last):
        stop.wait(max(0., slot-monotonic()))
        motion.check()
        observed = job.ask("observe-grasp-wrist", target=name, frame=frame, after_ns=after)
        if observed["observed_ns"] <= after or observed["stamps"][-1] != observed["observed_ns"]:
            raise ValueError("Grasp observation was already consumed")
        after = observed["observed_ns"]
        palms = np.stack([solver.forward(np.asarray(q))[hand] for q in observed["joints"]])
        predicted = predict(config, name, observed, palms)
        goals = root_path(palms[-1], predicted)
        reference = commands[frame+1]
        seed = reference.copy()
        seed[ARM_INDICES[hand]] = current[ARM_INDICES[hand]]
        command, _ = solver.solve(goals[0], reference, seed, hand)
        # Inference overlaps the preceding 100 ms interpolation in Robot I/O.
        if pending is not None:
            receipt = segment_receipt(job, motion, pending, cut=True)
            current = np.array(receipt["command"])
            issued.append(current)
        if job["mode"] == "live" and monotonic_ns()-after > config["cameras"]["max_age_ms"]*1_000_000:
            raise ObservationUnavailable("把持指令の計算中に手首観測の有効時間を超えました")
        pending = str(uuid4())
        job.ask("begin-motion", segment_id=pending, label=name + "_grasp_dp",
                times=[0.,period], commands=[current.tolist(),command.tolist()])
        current = command
        preview.prediction(job, side, np.vstack([palms[-1, :3, 3], goals[:, :3, 3]]),
                           observed["observed_ns"], reference_frame=frame)
        path_rows.append(predicted)
        rooted.append(goals)
        stamps.append(observed["stamps"])
        now = monotonic()
        slot = now + period if frame == first else max(slot + period, now)
    motion.last_receipt = segment_receipt(job, motion, pending, cut=False)
    issued.append(motion.last_receipt["command"])
    digest = save_arrays(step_dir(job) / "predictions.npz", palm_local=path_rows, root_poses=rooted,
                         stamps_ns=stamps, commands=issued)
    return dict(target=name, side=side, predictions=len(stamps), horizon=10, checkpoint_sha256=spec["checkpoint_sha256"],
                predictions_sha256=digest, **boundary_result(job, motion, first, last, "last_motion"))
