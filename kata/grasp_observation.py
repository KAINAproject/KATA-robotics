"""Object masks and time-aligned measured joints for the grasping wrist only."""
import base64
from collections import OrderedDict
import zlib
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from geometry import Camera
from training.wrist_dp.grasp_mask import KettleMask

from . import taught
from .grasp_geometry import grasp_window
from .cup_grasp_mask import cup_masks
from .detection import NoTarget, ObservationUnavailable, find_target
from .observations import joint_at, recent_wrist_frames, recorded_cup_history


def pair_before(stamps, latest):
    earlier = int(np.argmin(np.abs(stamps[:latest+1] - (stamps[latest]-100_000_000))))
    if 75_000_000 <= stamps[latest]-stamps[earlier] <= 125_000_000:
        return earlier, latest
    return None


def recorded_pair(config, name, frame, after, spec):
    case = (taught.arrays(spec["wrist_path"], spec["wrist_sha256"])
            if "wrist_path" in spec else taught.asset(config, name + "-wrist.npz"))
    stamps, offsets = case["stamps"], case["offsets"]
    info = taught.bundle(config)
    expected = info["origin_ns"] + frame * (10**9 // info["fps"])
    choices = np.flatnonzero((stamps > after) & (stamps >= expected-50_000_000) & (stamps <= expected+350_000_000))
    for latest in sorted(choices, key=lambda i: abs(int(stamps[i])-expected)):
        pair = pair_before(stamps, latest)
        if pair:
            return [(int(stamps[i]), case["jpegs"][offsets[i]:offsets[i+1]].tobytes(), case["joints"][i]) for i in pair]
    raise ObservationUnavailable("教示の手首画像と関節実測の組がありません")


def live_pair(config, side, job, after, stop):
    deadline = time.monotonic() + config["cameras"]["wait_seconds"]
    while not stop.is_set():
        try:
            frames = recent_wrist_frames(config["cameras"], side, after-150_000_000, limit=16)
        except FileNotFoundError:
            frames = []
        if frames:
            frames.reverse()
            stamps = np.array([meta["monotonic_ns"] for meta, _ in frames])
            joints = [(t, np.asarray(q)) for t,q in job.ask("read-joints", history=True)["history"]]
            for i in reversed(np.flatnonzero(stamps > after)):
                pair = pair_before(stamps, i)
                if pair:
                    measured = [joint_at(int(stamps[j]), joints) for j in pair]
                    if all(q is not None and abs(q[0]-stamps[j]) <= 50_000_000 for j,q in zip(pair, measured)):
                        return [(int(stamps[j]), frames[j][1], q[1]) for j,q in zip(pair, measured)], joints
        if time.monotonic() >= deadline:
            raise ObservationUnavailable("把持側の手首画像と関節実測を同期できませんでした")
        stop.wait(.008)
    raise InterruptedError("手首観測を停止しました")


class GraspMasks:
    def __init__(self, cup_detector, cup_identity):
        self.cup_detector = cup_detector
        self.cup_identity = cup_identity
        self.models = {}
        self.masks = OrderedDict()
        self.camera = None

    @torch.inference_mode()
    def prepare(self, config, name):
        spec = config["grasps"][name]
        if spec["policy"] == "cup_path":
            if (spec["mask_sha256"] != self.cup_identity["detector_sha256"] or
                    config["camera_sha256"] != self.cup_identity["camera_sha256"]):
                raise ValueError("Tea bowl detector or wrist camera differs from training")
            return
        if self.camera is None:
            taught.checked(Path("/reference/visual_servo_dp/camera.json"), config["camera_sha256"])
            self.camera = Camera()
        key = (name, spec["mask_sha256"])
        if key not in self.models:
            path = taught.checked(taught.ROOT / (name + "-mask.pt"), spec["mask_sha256"])
            model = KettleMask().to(device="cuda", memory_format=torch.channels_last).eval()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
            with torch.autocast("cuda", dtype=torch.float16):
                for count in (1, 2):
                    model(torch.zeros((count,3,224,392), dtype=torch.uint8, device="cuda").contiguous(memory_format=torch.channels_last))
            torch.cuda.synchronize()
            self.models[key] = model
        return key

    @torch.inference_mode()
    def segment(self, config, name, pair, session):
        spec = config["grasps"][name]
        key = (name, spec["mask_sha256"])
        hand = ("right", "left").index(spec["side"])
        keys = [(key, session, stamp) for stamp, _, _ in pair]
        needed = [(k, row[1]) for k,row in zip(keys, pair) if k not in self.masks]
        if needed:
            if spec["policy"] == "cup_path":
                masks = cup_masks(self.cup_detector, [jpeg for _, jpeg in needed], hand)
            else:
                images = np.stack([cv2.cvtColor(self.camera.decode(jpeg, hand), cv2.COLOR_BGR2RGB) for _,jpeg in needed])
                rgb = torch.from_numpy(images).cuda().permute(0,3,1,2)
                with torch.autocast("cuda", dtype=torch.float16):
                    masks = (self.models[key](rgb) > 0).cpu().numpy()
            for (k, _), mask in zip(needed, masks):
                packed = zlib.compress(np.packbits(mask).tobytes(), 1)
                self.masks[k] = bool(mask.any()), base64.b64encode(packed).decode()
        visible = self.masks[keys[-1]][0]
        result = [self.masks[k][1] for k in keys]
        for k in keys:
            self.masks.move_to_end(k)
        while len(self.masks) > 4:
            self.masks.popitem(last=False)
        if not visible:
            raise NoTarget(name)
        return result

    def history(self, config, job, stop, worker):
        args = job["args"]
        name, frame = args["target"], args["frame"]
        spec = grasp_window(config, name, taught.ROOT)
        guided = "wrist_path" in spec
        limit = spec["recorded_until_frame"] if guided and job["mode"] == "recorded" else None
        if (frame < spec["start_frame"] or (limit is not None and frame > limit)
                or (not guided and frame >= spec["end_frame"])):
            raise ValueError("Observation requested outside the grasp window")
        worker.submit(self.prepare, config, name).result()

        joint_history = []
        def acquire(after):
            nonlocal joint_history
            if job["mode"] == "recorded":
                if spec["policy"] == "cup_path" and not guided:
                    samples = recorded_cup_history(config, name, frame, after+1)
                    pair = [(s.monotonic_ns, s.cameras[0].jpeg, s.joints) for s in samples]
                else:
                    pair = recorded_pair(config, name, frame, after, spec)
            else:
                pair, joint_history = live_pair(config, spec["side"], job, after, stop)
            return pair[-1][0], pair
        def evaluate(pair):
            return worker.submit(self.segment, config, name, pair, job["run_id"]).result()
        label = {"kettle":"やかん（左手首）", "chakin":"茶巾（右手首）",
                 "right-cup":"茶碗（右手首）", "left-cup":"茶碗（左手首）"}[name]
        pair, masks = find_target(label, config["detection_attempts"], args["after_ns"], stop, acquire, evaluate)
        extra = {}
        if guided:
            current = pair[-1][0]
            # Return every available measured pose between policy updates. The final aligned
            # joints already travel in the image pair. No history before the handoff is needed.
            lookback_ns = round((config["grasp_control"]["settled_seconds"] + 2/config["reference"]["fps"])*1e9)
            since = max(args["after_ns"], current-lookback_ns)
            if job["mode"] == "recorded":
                case = taught.arrays(spec["wrist_path"],spec["wrist_sha256"])
                start = np.searchsorted(case["stamps"],since,side="right")
                end = np.searchsorted(case["stamps"],current)
                joint_history = zip(case["stamps"][start:end],case["joints"][start:end])
            extra["settling_joints"] = [(int(t),q.tolist()) for t,q in joint_history if since < t < current]
        return dict(target=name, side=spec["side"], mask_sha256=spec["mask_sha256"], observed_ns=pair[-1][0],
                    stamps=[row[0] for row in pair], joints=[row[2].tolist() for row in pair], masks=masks, **extra)
