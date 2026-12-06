"""D435 scene localization and cup/hand segmentation for all three UMI camera views."""
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
import time
from zipfile import ZipFile
import zlib

import numpy as np
from policies.reference_replay.live import LiveCameras
from .scene import capture_cup
from .live_tool_observations import LiveToolObservations
from .grasp_observation import GraspMasks
from .cup_grasp_mask import cup_masks
from .operator_observation import camera_mount, detection_view, publish, record_view
from policies.reference_replay.cupmovev3_umi_contract import CAMERAS
from training.wrist_dp.cache_cupmovev3_umi_servo import CupMasks
from .detection import NoTarget, ObservationUnavailable, find_target
from .modules import MODE, profile_path, read, serve, step_dir, watching, write
from .observations import UmiObservationReader, live_cup_history, recorded_cup_history

ASSETS = Path("/reference")


class Perception:
    name = "perception"

    def __init__(self):
        self.masks = CupMasks()
        self.gpu_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cup-masks")
        self.cache = OrderedDict()
        self.history_lock = Lock()
        self.reader = self.reader_run = None
        root = self.masks.assets
        manifest = read(root / "refinement.json")
        self.identity = {k:sha256((root / path).read_bytes()).hexdigest() for k, path in
                         (("detector_sha256","cup_hand/weights/best.pt"), ("camera_sha256","camera.json"))}
        if any(manifest[k] != v for k, v in self.identity.items()):
            raise ValueError("Detector or wrist calibration differs from deployment")
        self.grasps = GraspMasks(self.masks.detector, self.identity)
        # Load the detector on its serving thread before starting the live observation clock.
        warmup = (root / "warmup.jpg").read_bytes()
        self.gpu_worker.submit(self.masks.detector.one, warmup, 0).result()
        # A new cup history can require two uncached masks in the first control tick.
        self.gpu_worker.submit(cup_masks, self.masks.detector, [warmup, warmup], 0).result()

        self.tool_observations = LiveToolObservations() if MODE == "live" else None

    def mask_frame(self, images, sources):
        key = tuple((meta["session_id"], meta["sequence"], meta["monotonic_ns"], sha256(image).digest())
                    for meta, image in zip(sources, images, strict=True))
        masks = self.gpu_worker.submit(self.packed_masks, key, images).result()
        return {name:dict(meta, mask_b64=mask) for name, meta, mask in zip(CAMERAS, sources, masks, strict=True)}

    def packed_masks(self, key, images):
        if key not in self.cache:
            packed, _ = self.masks.process([images])
            self.cache[key] = [base64.b64encode(zlib.compress(plane.tobytes(), 1)).decode() for plane in packed[0]]
        self.cache.move_to_end(key)
        while len(self.cache) > 8:
            self.cache.popitem(last=False)
        return self.cache[key]

    def close(self):
        if self.tool_observations:
            self.tool_observations.close()
        self.gpu_worker.shutdown()
        if self.reader:
            self.reader.close()

    def mask_observation(self, observation):
        history = []
        for row in observation["history"]:
            metas = [dict(row["cameras"][name]) for name in CAMERAS]
            images = [base64.b64decode(meta.pop("jpeg_b64"), validate=True) for meta in metas]
            history.append(dict(row, cameras=self.mask_frame(images, metas)))
        return {"history":history, **self.identity}

    def history(self, job, stop):
        with self.history_lock:
            if self.reader_run != job["run_id"]:
                if self.reader:
                    self.reader.close()
                self.reader = UmiObservationReader(read(profile_path(job))["cameras"])
                self.reader_run = job["run_id"]
            def joints():
                return job.ask("read-joints", history=True)["history"]
            pair = self.reader.history(job["args"]["after_ns"], stop, timeout=job["args"]["timeout"], fetch_joints=joints)
            if pair is None:
                raise ObservationUnavailable("手首・Gemini画像と関節実測値を同期できませんでした")
            rows = []
            for sample in pair:
                metas = [dict(sequence=c.sequence, session_id=c.session_id, monotonic_ns=c.monotonic_ns,
                              timestamp_ns=c.timestamp_ns) for c in sample.cameras]
                cameras = self.mask_frame([c.jpeg for c in sample.cameras], metas)
                rows.append(dict(cameras=cameras, joints=sample.joints.tolist(), monotonic_ns=sample.monotonic_ns,
                                 joint_monotonic_ns=sample.joint_monotonic_ns))
            return {"history":rows, **self.identity}

    def scene(self, job, stop):
        config = read(profile_path(job))
        op = job["operation"]
        region = job["args"].get("region", "right")
        if op not in {"observe","verify"} or region not in {"right","handover"}:
            raise ValueError("Unknown scene operation")
        handover = region == "handover"
        phase = "handover" if handover else ("verified" if op == "verify" else "initial")
        view = {}
        previous = None
        if handover or op == "verify":
            previous = job["inputs"]["initial"]
            if previous["coordinate_frame"] != config["ee_frame"]:
                raise ValueError("Observations use different coordinate frames")
        after = time.monotonic_ns()
        if handover:
            after = job["inputs"]["boundary_receipt"]["sent_ns"]
        if MODE == "recorded":
            ref = read(ASSETS / Path(config["reference"]["bundle"]).name)
            anchors = {k:np.array(v) for k,v in ref["anchors"].items()}
            anchors["right_cup"][:3,3] += [.015,-.010,0.]
            anchors["handover_cup"][:3,3] += [-.015,.010,0.]
            stamp = max(after + 1, time.monotonic_ns())
            frame = dict(timestamp_ns=ref["handover_timestamp_ns" if handover else "reference_timestamp_ns"],
                         monotonic_ns=stamp, session_id="bundled-reference", sequence=job["step"])
            quality = {"source":"bundled_smoke_anchors"}
            def recorded_view():
                packet = read(ASSETS / "operator-scenes" / ("handover.json" if handover else "initial.json"))
                if (packet["source_mcap_sha256"] != ref["reference_episode"]["source_mcap_sha256"]
                        or packet["timestamp_ns"] != str(frame["timestamp_ns"]) or packet["frame"] != config["ee_frame"]):
                    raise ValueError("表示用点群の参照エピソードまたは時刻が一致しません")
                packet.pop("cloud", None)
                for obj in packet["objects"]:
                    obj["planning_position_m"] = anchors[obj["id"]][:3,3].tolist()
                return packet
            view = record_view(job, phase, frame, recorded_view)
        else:
            publish(job, phase, {"objects":[]})
            mount = camera_mount(config, ASSETS)
            def store_observation(frame, result):
                nonlocal view
                view = record_view(job, phase, frame, lambda: detection_view(frame, config["ee_frame"], result, handover))
            with closing(LiveCameras(config["cameras"])) as cam:
                capture, (anchors, quality) = capture_cup(config, cam, mount, stop, after, handover=handover,
                                                          session=previous["frame"]["session_id"] if previous else None,
                                                          on_observation=store_observation)
            frame = {k:capture[k] for k in ("timestamp_ns","monotonic_ns","sequence","session_id")}
        if previous:
            from scipy.spatial.transform import Rotation
            for key in (("table",) if handover else ("table","right_cup")):
                old, new = np.array(previous["anchors"][key]), anchors[key]
                if (np.linalg.norm(new[:3,3] - old[:3,3]) > .025
                        or Rotation.from_matrix(old[:3,:3].T @ new[:3,:3]).magnitude() > np.deg2rad(8)):
                    raise ValueError(f"計画後にアンカーが移動しました（{key}）")
        dest = step_dir(job)
        dest.mkdir(exist_ok=True)
        scene = dict(frame=frame, coordinate_frame=config["ee_frame"], quality=quality, observation=view,
                     anchors={k:v.tolist() for k,v in anchors.items()})
        write(dest / "scene.json", scene)
        return dict(service=self.name, region=region, observed_ns=frame["monotonic_ns"], outputs={phase:scene})

    def recorded_wrist(self, args):
        name = args["bundle"]
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Invalid wrist bundle")
        bundle = ASSETS / name
        case, = [c for c in read(bundle / "recorded_check.json") if c["context"]["side"] == args["side"]]
        with ZipFile(bundle / "recorded_rgb.zip") as images:
            for row in case["observation"]["history"]:
                for camera in row["cameras"].values():
                    camera["jpeg_b64"] = base64.b64encode(images.read(camera.pop("asset"))).decode()
        return dict(observation=self.mask_observation(case["observation"]), expected=case["expected_action"])

    def cup_history(self, job, stop):
        config, args = read(profile_path(job)), job["args"]
        name, frame = args["target"], args["frame"]
        spec = config["grasps"][name]
        if spec["policy"] != "cup_pick" or not spec["start_frame"] <= frame < spec["end_frame"]:
            raise ValueError("Observation outside cup grasp")
        side = spec["side"]

        def acquire(after):
            if job["mode"] == "recorded":
                pair = recorded_cup_history(config, name, frame, after+1)
            else:
                pair = live_cup_history(config, side, job, stop, after+1)
            return pair[-1].monotonic_ns, pair

        def visible(pair):
            capture = pair[-1].cameras[0]
            planes = self.gpu_worker.submit(self.masks.detector.one, capture.jpeg, ("right","left").index(side)).result()
            if not planes[0].any():
                raise NoTarget(name)

        pair, _ = find_target("茶碗（把持側の手首）", config["detection_attempts"], args["after_ns"],
                              stop, acquire, visible)
        # The checkpoint always consumes left, then right, regardless of the wrist chosen as the clock.
        model_order = (0,1) if side == "left" else (1,0)
        return dict(target=name, side=side, observed_ns=pair[-1].monotonic_ns,
                    stamps=[s.monotonic_ns for s in pair], joints=[s.joints.tolist() for s in pair],
                    images=[[base64.b64encode(s.cameras[i].jpeg).decode() for i in model_order] for s in pair])

    def handle(self, route, job):
        if route == "masks":
            return self.mask_observation(job["args"]["observation"])
        if route == "recorded-wrist":
            return self.recorded_wrist(job["args"])
        with watching(job) as stop:
            if route == "record-teaching":
                from .teaching_capture import record
                return record(job, stop)
            if route in {"observe", "verify"}:
                return self.scene(job, stop)
            if route == "grasp-history":
                return self.grasps.history(read(profile_path(job)), job, stop, self.gpu_worker)
            if route == "cup-history":
                return self.cup_history(job, stop)
            if route == "history":
                return self.history(job, stop)
        raise ValueError("Unknown perception route")


if __name__ == "__main__":
    serve(Perception())
