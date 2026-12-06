"""Identify view-only tabletop objects in aligned D435 color and depth samples."""
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .tool_pose import equivalent_rotation


class TabletopDetector:
    def __init__(self, directory):
        self.catalog = json.loads((directory / "catalog.json").read_bytes())
        self.templates = {}
        for ident, spec in self.catalog.items():
            examples = []
            for ex in spec["examples"]:
                patch = cv2.imread(str(directory / ex["file"]))
                if patch is None:
                    raise ValueError(f"Missing D435 tool template {ex['file']}")
                examples.append((patch, ex))
            self.templates[ident] = examples

    def detect(self, image, xyz, table, *, task=None, expected=None, surfaces=None, directions=None):
        # Both physical and archived D435 images use the same calibrated view.
        # Resize color and its organized XYZ grid together, preserving pixel identity.
        h, w = image.shape[:2]
        if w != 160:
            shape = (160, round(h * 160 / w))
            image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
            xyz = cv2.resize(xyz, shape, interpolation=cv2.INTER_NEAREST)
        found = {}
        expected = expected or {}
        for ident, examples in self.templates.items():
            if task and not any(example["task"] == task for _, example in examples):
                continue
            spec = self.catalog[ident]
            best_score = spec["min_score"]
            for patch, example in examples:
                ph, pw = patch.shape[:2]
                if ph > image.shape[0] or pw > image.shape[1]:
                    continue
                scores = cv2.matchTemplate(image, patch, cv2.TM_CCOEFF_NORMED)
                # The two bowls can both correlate. Check distinct candidates using depth,
                # colour and the last position rather than assigning both models to one blob.
                for _ in range(3):
                    _, score, _, (x, y) = cv2.minMaxLoc(scores)
                    if score < spec["min_score"]:
                        break
                    scores[max(y-ph//2, 0):y+ph//2+1, max(x-pw//2, 0):x+pw//2+1] = -1
                    roi = image[y:y+ph, x:x+pw]
                    if np.abs(patch.mean((0, 1)) - roi.mean((0, 1))).max() > 30:
                        continue
                    points = depth_points(ident, roi, xyz[y:y+ph, x:x+pw], table)
                    if points is None:
                        continue
                    center = np.quantile(points, [.03, .97], axis=0).mean(0)
                    prior = expected.get(ident)
                    if prior is not None:
                        score += .10 * max(0, 1 - np.linalg.norm(center-prior)/.16)
                    if score >= best_score:
                        best_score = score
                        found[ident] = center
                        if surfaces is not None:
                            surfaces[ident] = points
                        if directions is not None and "spout_axis" in spec:
                            directions.pop(ident, None)
                            line = example.get("spout_line_uv")
                            if line:
                                axis = spout_direction(patch, roi, xyz[y:y+ph,x:x+pw], line, center)
                                if axis is not None:
                                    directions[ident] = axis
        return found


def spout_direction(patch, roi, xyz, line, center):
    """Lift the two registered RGB landmarks to the current, aligned depth frame."""
    h, w = roi.shape[:2]
    points = []
    for u,v in line:
        x,y = round(u*(w-1)),round(v*(h-1))
        area = np.s_[max(0,y-2):y+3, max(0,x-2):x+3]
        if np.mean(np.abs(roi[area].astype(float)-patch[area])) > 32:
            return None
        samples = xyz[area].reshape(-1,3)
        samples = samples[np.linalg.norm(samples-center, axis=1) < .13]
        if len(samples) < 3:
            return None
        points.append(np.median(samples,axis=0))
    axis = points[1]-points[0]
    length = np.linalg.norm(axis)
    return axis/length if .045 < length < .16 else None


def depth_points(ident, image, xyz, table):
    h, w = image.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    ellipse = ((xx/w-.5)/.46)**2 + ((yy/h-.5)/.44)**2 < 1
    local = (xyz - table[:3, 3]) @ table[:3, :3]
    mask = (ellipse & np.isfinite(xyz).all(2) & (np.abs(local[..., 0]) < .42)
            & (np.abs(local[..., 1]) < .56) & (local[..., 2] > .006) & (local[..., 2] < .45))
    if ident in {"tea_bowl", "black_bowl", "tea_caddy", "whisk_rest", "gotoku"}:
        mask &= image.max(2) < (130 if ident == "tea_caddy" else 110)
    if ident == "tea_cloth":
        mask &= image.min(2) > 110
    if ident == "tea_bowl" and mask.any():
        b, g, r = np.median(image[mask].astype(float), axis=0)
        if r-g < 1.5 or r-b < 7:
            return None
    pts = xyz[mask]
    if len(pts) < max(6, int(ellipse.sum() * .13)):
        return None
    # Discard background and depth jumps on reflective metal, then centre the
    # visible volume instead of using a single pixel on the bottom of a bowl.
    med = np.median(pts, axis=0)
    pts = pts[np.linalg.norm(pts - med, axis=1) < (.12 if ident in {"kettle","black_bowl"} else .09)]
    if len(pts) < max(6, int(ellipse.sum() * .10)):
        return None
    return pts


class ToolTracks:
    """Keep each physical tool once; measured positions take priority over carry estimates."""
    def __init__(self, catalog):
        self.catalog = catalog
        self.tracks = {}
        self.hands = {}
        self.reacquire = {}

    def expectations(self, palms, held):
        expected = {}
        for ident, track in self.tracks.items():
            grip = self.hands.get(ident)
            hand = palms.get(held.get(ident))
            expected[ident] = (hand[:3,:3] @ grip[1] + hand[:3,3]
                               if hand is not None and grip and grip[0] == held.get(ident)
                               else track["center"])
        return expected

    def update(self, detections, stamp, palms, held, *, observation_times=None, poses=None):
        for ident in self.tracks.keys() | detections.keys():
            track = self.tracks.get(ident)
            side = held.get(ident)
            hand = palms.get(side)
            grip = self.hands.get(ident)
            if grip and grip[0] != side:
                self.hands.pop(ident)
                grip = None
            if hand is not None and track and not grip and np.linalg.norm(track["center"] - hand[:3,3]) < .20:
                offset = hand[:3,:3].T @ (track["center"] - hand[:3,3])
                relative = hand[:3,:3].T @ track["rotation"] if "rotation" in track else None
                grip = self.hands[ident] = (side, offset, relative)
            predicted = hand[:3,:3] @ grip[1] + hand[:3,3] if grip and hand is not None else None
            center = detections.get(ident)
            fit = (poses or {}).get(ident) if center is not None else None
            observed_at = (observation_times or {}).get(ident, stamp)
            if center is not None and track and int(observed_at) < int(track["seen"]):
                center = None
            if center is not None and predicted is not None and np.linalg.norm(center - predicted) > .14:
                center = None
            if track and center is not None and grip is None and np.linalg.norm(center-track["center"]) > .11:
                previous, count = self.reacquire.get(ident, (center, 0))
                count = count + 1 if np.linalg.norm(center-previous) < .035 else 1
                self.reacquire[ident] = (center, count)
                if count < 3:
                    center = None
            else:
                self.reacquire.pop(ident, None)
            if center is not None:
                if track is None:
                    track = self.tracks[ident] = {}
                track.update(center=center, seen=observed_at, source="observed")
            elif track is not None:
                if predicted is not None:
                    track.update(center=predicted, source="hand_estimate")
                else:
                    track["source"] = "last_seen" if track["source"] in {"observed","last_seen"} else "last_estimate"
            if track is None:
                continue
            hand_rotation = hand[:3,:3] @ grip[2] if grip and hand is not None and grip[2] is not None else None
            if fit is not None and center is not None:
                fit_stamp = fit.get("timestamp_ns", observed_at)
                if int(fit_stamp) < int(track.get("pose_seen", 0)):
                    fit = None
            else:
                fit = None
            if fit is not None:
                measured = Rotation.from_quat(fit["orientation_xyzw"]).as_matrix()
                prior = hand_rotation if hand_rotation is not None else track.get("rotation")
                order = self.catalog[ident].get("yaw_symmetry_order", 1)
                if fit["orientation_constraint"] == "ambiguous":
                    order = 0
                if prior is not None:
                    measured = equivalent_rotation(measured, prior, order)
                # During a known rigid grasp reject depth fits on an occluding hand.
                if hand_rotation is not None and Rotation.from_matrix(hand_rotation.T @ measured).magnitude() > .32:
                    fit = None
            if fit is not None:
                track.update(rotation=measured, pose_seen=fit_stamp, orientation_source=fit.get("method", "mesh_fit"),
                             constraint=fit["orientation_constraint"], fit_rmse_m=fit["fit_rmse_m"])
            elif hand_rotation is not None:
                track.update(rotation=hand_rotation, orientation_source="hand_estimate")
            elif "rotation" in track:
                track["orientation_source"] = ("last_seen" if track["orientation_source"] in {"mesh_fit","mesh_landmarks","rim_fit","table_support","last_seen"}
                                               else "last_estimate")
            if grip and hand is not None and center is not None:
                relative = grip[2]
                if relative is None and "rotation" in track:
                    relative = hand[:3,:3].T @ track["rotation"]
                self.hands[ident] = (side, hand[:3,:3].T @ (center-hand[:3,3]), relative)
        return self.objects()

    def objects(self):
        objects = []
        for ident in sorted(self.tracks):
            track, spec = self.tracks[ident], self.catalog[ident]
            p, half = track["center"], np.asarray(spec["size_m"]) / 2
            obj = dict(id=ident, label=spec["label"], position_m=p.round(4).tolist(),
                       bounds_m=np.round([p-half,p+half],4).tolist(),
                       position_source=track["source"], observed_ns=str(track["seen"]))
            if "yaw_symmetry_order" in spec:
                obj["model_size_m"] = spec["size_m"]
            if "rotation" in track:
                obj.update(orientation_xyzw=Rotation.from_matrix(track["rotation"]).as_quat().round(7).tolist(),
                           orientation_source=track["orientation_source"], orientation_constraint=track["constraint"],
                           orientation_observed_ns=str(track["pose_seen"]), fit_rmse_m=track["fit_rmse_m"])
            objects.append(obj)
        return objects
