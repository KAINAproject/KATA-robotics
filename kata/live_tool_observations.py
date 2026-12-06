"""Continuously measure visible tea utensils in the Perception container's live camera ring."""
import json
import logging
from pathlib import Path
from threading import Event, Thread

import cv2
import numpy as np
from kaina_policy.integrations.table_geometry import rotation_from_camera

from .d435_view import read_d435
from .tool_pose import ToolPoseEstimator
from .tool_tracking import TabletopDetector


class LiveToolObservations:
    def __init__(self, reference=Path("/reference"), library=Path("/kata/library"), shm=Path("/dev/shm")):
        self.reference, self.library, self.shm = reference, library, shm
        self.done = Event()
        self.worker = Thread(target=self.run, name="operator-tools", daemon=True)
        self.worker.start()

    def close(self):
        self.done.set()
        self.worker.join(timeout=3)

    def run(self):
        try:
            detector = TabletopDetector(self.library / "operator-tools")
            estimator = ToolPoseEstimator(self.library / "operator-tools", detector.catalog)
            mount = json.loads((self.reference / "d435_mount.json").read_bytes())["camera"]
            table = np.array(json.loads((self.reference / "reference.json").read_bytes())["anchors"]["table"])
            rotation = rotation_from_camera(mount)
        except (OSError, ValueError, KeyError):
            logging.exception("D435 operator object detector initialization")
            return
        key, fit_session, last_error = None, None, None
        path = self.shm / "kata-tool-observations.json"
        while not self.done.is_set():
            try:
                key, frame = read_d435(self.shm / "kaina_d435_frames", key)
                if frame is not None:
                    stamp, mono, image, optical = frame
                    xyz = optical @ rotation.T + mount["position"]
                    xyz[~np.isfinite(optical[...,2]) | (optical[...,2] < .15) | (optical[...,2] > 2)] = np.nan
                    if fit_session != key[0]:
                        estimator.reset()
                        fit_session = key[0]
                    surfaces, directions = {}, {}
                    hits = detector.detect(image, xyz, table, surfaces=surfaces, directions=directions)
                    poses = estimator.fit(hits, surfaces, table, directions)
                    for ident, pose in poses.items():
                        hits[ident] = np.asarray(pose["position_m"])
                    data = dict(session=str(key[0]), sequence=str(key[1]), timestamp_ns=str(stamp),
                                monotonic_ns=str(mono), centers={k:v.tolist() for k,v in hits.items()}, poses=poses)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, allow_nan=False))
                    tmp.replace(path)
                    last_error = None
            except (OSError, ValueError, KeyError, cv2.error) as exc:
                if str(exc) != last_error:
                    logging.info("D435 operator objects: %s", exc)
                    last_error = str(exc)
            self.done.wait(.18)
