"""Synchronize grasp masks, measured joints and configured scene camera images."""
import base64
from collections import OrderedDict
from contextlib import closing, nullcontext
from itertools import product
import zlib
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from geometry import Camera
from policies.common.shared_memory import SharedMemoryRgbReader
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM, OBJECT_POSITION_POSES
from training.wrist_dp.grasp_mask import KettleMask

from . import taught
from .grasp_geometry import FIXED_BOWL_SOURCES, grasp_window
from .cup_grasp_mask import cup_masks
from .detection import NoTarget, ObservationUnavailable, find_target
from .observations import SPAN_NS, joint_at, recent_wrist_frames, recorded_cup_history, rgbd_history, rgbd_slots


def pair_before(stamps, latest):
    earlier = int(np.argmin(np.abs(stamps[:latest+1] - (stamps[latest]-100_000_000))))
    if 75_000_000 <= stamps[latest]-stamps[earlier] <= 125_000_000:
        return earlier, latest
    return None


def recorded_pair(config, name, frame, after, spec):
    case = (taught.arrays(spec["wrist_path"], spec["wrist_sha256"])
            if "wrist_path" in spec else taught.asset(config, name + "-wrist.npz"))
    stamps, offsets = case["stamps"], case["offsets"]
    expected = taught.grasp_stamp(config, spec, frame)
    choices = np.flatnonzero((stamps > after) & (stamps >= expected-50_000_000) & (stamps <= expected+350_000_000))
    for latest in sorted(choices, key=lambda i: abs(int(stamps[i])-expected)):
        pair = pair_before(stamps, latest)
        if pair:
            return [(int(stamps[i]), case["jpegs"][offsets[i]:offsets[i+1]].tobytes(), case["joints"][i]) for i in pair]
    raise ObservationUnavailable("教示の手首画像と関節実測の組がありません")


def match_scene_pair(frames, wrist_stamps):
    earlier, later = ([frame for frame in frames if abs(frame.monotonic_ns - stamp) <= SPAN_NS]
                      for stamp in wrist_stamps)
    pairs = ((a, b) for a, b in product(earlier, later)
             if a.session_id == b.session_id and a.sequence < b.sequence and a.monotonic_ns < b.monotonic_ns)
    return min(pairs, default=None,
               key=lambda pair: sum(abs(frame.monotonic_ns - stamp) for frame, stamp in zip(pair, wrist_stamps)))


def causal_bowl_frames(reader, stamps):
    # Only copy RGB-D slots as far back as the earlier wrist. RGB and depth share a slot.
    pair = []
    for frame in rgbd_slots(reader, stamps[0]-SPAN_NS, limit=16):
        age = stamps[1-len(pair)] - frame["monotonic_ns"]
        if age < 0:
            continue
        if age > SPAN_NS:
            return None
        pair.append(frame)
        if len(pair) == 2:
            return pair[::-1] if pair[1]["monotonic_ns"] < pair[0]["monotonic_ns"] else None
    return None


def live_pair(config, side, job, after, stop, *, scene_reader=None, bowl_position=False, shadow=False):
    cameras = config["cameras"]
    deadline = time.monotonic() + cameras["wait_seconds"]
    while not stop.is_set():
        history = job.ask("inspect-start-joints", history=True)["history"] if shadow else None
        try:
            frames = recent_wrist_frames(cameras, side, after-150_000_000, limit=16)
        except FileNotFoundError:
            frames = []
        scene_frames = []
        if scene_reader is not None and not bowl_position and frames:
            cutoff = time.monotonic_ns() - cameras["max_age_ms"] * 1_000_000
            scene_frames = rgbd_history(scene_reader, cutoff, limit=16)
        if frames and (scene_reader is None or bowl_position or scene_frames):
            frames.reverse()
            stamps = np.array([meta["monotonic_ns"] for meta, _ in frames])
            if history is None:
                history = job.ask("read-joints", history=True)["history"]
            joints = [(t, np.asarray(q)) for t,q in history]
            for i in reversed(np.flatnonzero(stamps > after)):
                pair = pair_before(stamps, i)
                if pair:
                    measured = [joint_at(int(stamps[j]), joints) for j in pair]
                    # The bowl model was trained with a palm interpolated at each exposure.
                    skew = 0 if bowl_position else SPAN_NS
                    if all(q is not None and abs(q[0]-stamps[j]) <= skew for j,q in zip(pair, measured)):
                        scene = None
                        if bowl_position and scene_reader is not None:
                            scene = causal_bowl_frames(scene_reader, stamps[list(pair)])
                        elif scene_reader is not None:
                            scene = match_scene_pair(scene_frames, stamps[list(pair)])
                        if scene_reader is None or scene is not None:
                            wrist = [(int(stamps[j]), frames[j][1], q[1]) for j,q in zip(pair, measured)]
                            return wrist, joints, scene
        if time.monotonic() >= deadline:
            if scene_reader is not None:
                raise ObservationUnavailable(f"{scene_reader.name}と手首画像・関節実測を同期できませんでした")
            raise ObservationUnavailable("把持側の手首画像と関節実測を同期できませんでした")
        stop.wait(.008)
    raise InterruptedError("手首観測を停止しました")


class GraspMasks:
    def __init__(self, cup_detector, cup_identity):
        self.cup_detector = cup_detector
        self.cup_identity = cup_identity
        self.models = {}
        self.masks = OrderedDict()
        self.recent_key = None
        self.recent_frames = []
        self.camera = None

    @torch.inference_mode()
    def prepare(self, config, name, *, mask_path=None):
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
            path = taught.checked(mask_path or taught.ROOT / (name + "-mask.pt"), spec["mask_sha256"])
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
                masks = cup_masks(self.cup_detector, [jpeg for _, jpeg in needed], hand, confidence=.18)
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
        return visible, result

    def history(self, config, job, stop, worker, *, locate_bowl=None):
        args = job["args"]
        name = args["target"]
        config = taught.grasp_profile(config, job["mode"])
        spec = grasp_window(config, name, taught.ROOT)
        scene_camera = spec.get("scene_camera")
        position_pose = spec.get("observation_pose")
        bowl_position = position_pose in OBJECT_POSITION_POSES
        per_frame_bowl = position_pose == BOWL_IN_PALM and spec.get("bowl_position_source") not in FIXED_BOWL_SOURCES
        source_camera = "d435" if per_frame_bowl else scene_camera
        guided = "wrist_path" in spec
        frame = None
        if "start_frame" in spec:
            frame = args["frame"]
            limit = spec["recorded_until_frame"] if guided and job["mode"] == "recorded" else None
            if (frame < spec["start_frame"] or (limit is not None and frame > limit)
                    or (not guided and frame >= spec["end_frame"])):
                raise ValueError("Observation requested outside the grasp window")
        worker.submit(self.prepare, config, name).result()

        joint_history = []
        def acquire(after):
            nonlocal joint_history
            scene = None
            if job["mode"] == "recorded" and frame is not None:
                if spec["policy"] == "cup_path" and not guided:
                    samples = recorded_cup_history(config, name, frame, after+1)
                    pair = [(s.monotonic_ns, s.cameras[0].jpeg, s.joints) for s in samples]
                else:
                    pair = recorded_pair(config, name, frame, after, spec)
            else:
                source = (closing(SharedMemoryRgbReader(config["cameras"][source_camera], include_depth=bowl_position))
                          if source_camera else nullcontext())
                with source as reader:
                    pair, joint_history, scene = live_pair(config, spec["side"], job, after, stop,
                                                           scene_reader=reader, bowl_position=bowl_position)
            key = (job["run_id"], job["step"])
            previous = self.recent_frames if self.recent_key == key else []
            frames = {int(t): (int(t), jpeg, q, spec["side"]) for t,jpeg,q in pair}
            frames.update({r[0]:r for r in previous if r[0] not in frames})
            self.recent_key, self.recent_frames = key, [frames[t] for t in sorted(frames)[-3:]]
            return pair[-1][0], (pair, scene)

        def evaluate(sample):
            pair, scene = sample
            visible, masks = worker.submit(self.segment, config, name, pair, job["run_id"]).result()
            if not visible and job["mode"] == "recorded" and not bowl_position:
                raise NoTarget(name)
            centers = locate_bowl(config, spec["side"], scene) if per_frame_bowl else None
            return visible, masks, centers
        label = {"kettle":"やかん（左手首）", "chakin":"茶巾（右手首）", "chasen":"茶筅（右手首）",
                 "right-cup":"茶碗（右手首）", "left-cup":"茶碗（左手首）"}[name]
        (pair, scene), (visible, masks, centers) = find_target(
            label, config["detection_attempts"], args["after_ns"], stop, acquire, evaluate)
        extra = {}
        if per_frame_bowl:
            extra["bowl"] = dict(camera="d435", frame=config["ee_frame"], xyz_m=centers,
                                 stamps=[s["monotonic_ns"] for s in scene], session_id=scene[0]["session_id"],
                                 sequences=[s["sequence"] for s in scene])
        elif scene is not None:
            extra["scene"] = dict(camera=scene_camera, stamps=[s.monotonic_ns for s in scene],
                                  images=[base64.b64encode(s.jpeg).decode() for s in scene])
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
        return dict(target=name, side=spec["side"], target_visible=visible, mask_sha256=spec["mask_sha256"], observed_ns=pair[-1][0],
                    stamps=[row[0] for row in pair], joints=[row[2].tolist() for row in pair], masks=masks, **extra)
