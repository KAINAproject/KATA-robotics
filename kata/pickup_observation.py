"""Capture the same pre-approach depth and causal wrist pair used for training."""
from contextlib import closing
from time import monotonic_ns
from pathlib import Path

import numpy as np
from policies.reference_replay.live import LiveCameras

from . import taught
from .detection import ObservationUnavailable, find_target
from .grasp_observation import live_pair
from .modules import profile_path, read, step_dir
from .operator_observation import camera_mount, publish_grasp
from .pickup import depth_geometry, locate_pickup, pickup_model, pickup_spec
from .scene import capture_d435_frame


def observe(perception, route, job, stop):
    args = job["args"]
    name = args["pickup"]
    spec = pickup_spec(name)
    deployment = None if args.get("check_only") else read(step_dir(job) / "pickup-model.json")
    config, model = pickup_model(read(profile_path(job)), name, deployment, mode=job["mode"])
    target = spec["target"]
    recorded = job["mode"] == "recorded"
    replay = model["replay"]
    if recorded:
        example = taught.arrays(replay["file"], replay["sha256"])
    if route == "pickup-depth":
        geo = read(taught.checked(depth_geometry(spec), model["geometry_sha256"]))
        assets = Path("/reference")
        taught.checked(assets / geo["reference"]["robot_camera_prior"], geo["mount_sha256"])
        mount = camera_mount(geo, assets)
        if recorded:
            depth = example["depth_z16"]
            cal = replay["calibration"]
            frame = dict(width=depth.shape[1], height=depth.shape[0], depth_stride=depth.strides[0],
                         depth_z16=depth, calibration=cal, depth_scale=cal["depth_scale"],
                         monotonic_ns=replay["depth_ns"], session_id=model["session"], sequence=1)
            center, quality = locate_pickup(frame, mount, geo, spec)
        else:
            settings = {k: config["cameras"][k] for k in ("d435", "max_age_ms", "wait_seconds")}
            with closing(LiveCameras(settings)) as camera:
                def acquire(cutoff):
                    frame = capture_d435_frame(camera, stop, cutoff, depth_only=True)
                    return frame["monotonic_ns"], frame
                frame, (center, quality) = find_target(
                    spec["name"], config["detection_attempts"], monotonic_ns(), stop, acquire,
                    lambda frame: locate_pickup(frame, mount, geo, spec))
        key = "bowl" if target == "right-cup" else target
        shot = dict(target=key, pickup=name, landmark="bowl_center" if key == "bowl" else "whisk_upper_center",
                    side="right", source="fixed_depth", camera="d435", frame=config["ee_frame"], run_id=job["run_id"],
                    xyz_m=center.tolist(), quality=quality, **{k: frame[k] for k in ("monotonic_ns","sequence","session_id")})
        if recorded:
            shot["seed"] = example["joints"][0, -1].tolist()
        return shot if args.get("check_only") else publish_grasp(job, key, shot)
    worker, masks = perception.gpu_worker, perception.grasps
    worker.submit(masks.prepare, config, target).result()
    after = args["after_ns"]
    if recorded:
        pairs = example["pairs_ns"]
        index = np.flatnonzero((pairs[:, 1] > after) & (pairs[:, 0] >= args["depth_ns"]))
        if not len(index):
            raise ObservationUnavailable("接近の録画で利用できる手首画像をすべて読みました")
        i = index[0]
        offsets, data = example["offsets"], example["jpegs"]
        ids = example["stamps"].searchsorted(pairs[i])
        pair = [(int(t), data[offsets[j]:offsets[j+1]].tobytes(), q)
                for t,j,q in zip(pairs[i], ids, example["joints"][i])]
    else:
        pair, _, _ = live_pair(config, "right", job, max(after, args["depth_ns"]+125_000_000),
                               stop, bowl_position=True, shadow=args.get("check_only", False))
    visible, packed = worker.submit(masks.segment, config, target, pair, job["run_id"]).result()
    return dict(target=target, pickup=name, side="right", stamps=[row[0] for row in pair],
                observed_ns=pair[-1][0], joints=[np.asarray(row[2]).tolist() for row in pair],
                target_visible=visible, masks=packed, mask_sha256=model["mask_sha256"])
