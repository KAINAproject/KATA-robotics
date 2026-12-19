"""Identify tabletop objects in aligned D435 color and depth samples."""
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
            if not spec["examples"]:
                continue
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
        if "round_tray" in self.catalog:
            center = round_tray_center(image, xyz, table, self.catalog["round_tray"]["size_m"])
            if center is not None:
                found["round_tray"] = center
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


def caddy_tray_center(image, rays, mount, plane, size):
    """Project the visible rim to the measured tabletop plus the tray thickness."""
    normal = np.asarray(plane["normal"], float)
    normal /= np.linalg.norm(normal)
    y = np.cross(normal, [1., 0., 0.])
    y /= np.linalg.norm(y)
    table = np.eye(4)
    table[:3, :3] = np.column_stack((np.cross(y, normal), y, normal))
    table[:3, 3] = normal * (size[2] - plane["plane_offset"])
    origin = mount[:3, 3]
    direction = rays @ mount[:3, :3].T
    denom = direction @ normal
    scale = ((table[:3, 3] - origin) @ normal) / np.where(denom < -1e-5, denom, np.nan)
    projected = origin + direction * scale[..., None]
    # Fill narrow highlights that otherwise split the lacquer rim into arcs.
    kernel = max(3, round(image.shape[1] * .023) | 1)
    clean = cv2.morphologyEx(image, cv2.MORPH_OPEN, np.ones((kernel, kernel), np.uint8))
    return round_tray_center(clean, projected, table, [*size[:2], 0.])


def tray_seed(rim, radius):
    """Ignore connected fingers and utensils when seeding the projected rim."""
    center = np.array(cv2.minEnclosingCircle(cv2.convexHull(rim.astype(np.float32)))[0])
    # Use widely separated pairs on the contour to seed a fixed-radius fit.
    sample = rim[::max(1, len(rim)//48)]
    i, j = np.triu_indices(len(sample), 1)
    chord = sample[j] - sample[i]
    length = np.linalg.norm(chord, axis=1)
    good = (length > radius) & (length < 2*radius)
    mid = (sample[i[good]] + sample[j[good]]) / 2
    off = chord[good][:, ::-1] * [-1, 1] * np.sqrt((radius/length[good])**2 - .25)[:, None]
    seeds = np.vstack([center, mid + off, mid - off])
    d2 = ((seeds[:, None] - sample)**2).sum(axis=2)
    return seeds[np.argmax((np.abs(np.sqrt(d2)-radius) < .008).sum(axis=1))]


def round_tray_center(image, xyz, table, size):
    """Fit the dark tray rim on the tabletop, ignoring cropped edges and utensils."""
    radius = size[0] / 2
    dark = (image.max(axis=2) < 75).astype(np.uint8)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    local = (xyz - table[:3, 3]) @ table[:3, :3]
    y, x = np.where(np.isfinite(local).all(2) & (np.abs(local[..., 2]) < .012))
    if len(x) < 100:
        return None
    # The black surface can have depth holes. Project the rim using nearby table samples.
    # Projected rays already lie on the same plane. A distributed subset suffices
    # for its homography. Keep all samples for the rim and interior checks.
    step = max(1, len(x) // 2048) if size[2] == 0 else 1
    u, v = x[::step], y[::step]
    plane, _ = cv2.findHomography(np.column_stack((u, v)), local[v, u, :2], cv2.RANSAC, .007)
    if plane is None:
        return None
    h, w = dark.shape
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 900:
            break
        uv = contour[:, 0]
        uv = uv[((uv > 0) & (uv < [w-1, h-1])).all(1)]
        if len(uv) < 75:
            continue
        rim = cv2.perspectiveTransform(uv[:, None].astype(float), plane)[:, 0]
        center = (tray_seed(rim, radius) if size[2] == 0 else
                  np.array(cv2.minEnclosingCircle(rim.astype(np.float32))[0]))
        for _ in range(5):
            offsets = rim - center
            distances = np.linalg.norm(offsets, axis=1)
            keep = np.abs(distances - radius) < .025
            if keep.sum() < 60:
                break
            center += np.linalg.lstsq(offsets[keep] / distances[keep, None],
                                      distances[keep] - radius, rcond=None)[0]
        delta = rim - center
        edge = delta[np.abs(np.linalg.norm(delta, axis=1) - radius) < .012]
        sectors = np.floor(np.arctan2(edge[:, 1], edge[:, 0]) * 12 / np.pi)
        if len(edge) < .55 * len(rim) or len(np.unique(sectors)) < 13:
            continue
        inside = np.linalg.norm(local[y, x, :2] - center, axis=1) < radius * .9
        if inside.sum() >= 80 and dark[y[inside], x[inside]].mean() > .65:
            return table[:3, 3] + table[:3, :3] @ np.r_[center, size[2]/2]
    return None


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

    def update(self, detections, stamp, palms, held, *, observation_times=None, poses=None, accepted=()):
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
            if center is not None and ident not in accepted and track and int(observed_at) < int(track["seen"]):
                center = None
            if center is not None and ident not in accepted and predicted is not None and np.linalg.norm(center - predicted) > .14:
                center = None
            if track and center is not None and ident not in accepted and grip is None and np.linalg.norm(center-track["center"]) > .11:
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
                if ident not in accepted and int(fit_stamp) < int(track.get("pose_seen", 0)):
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
                if ident not in accepted and hand_rotation is not None and Rotation.from_matrix(hand_rotation.T @ measured).magnitude() > .32:
                    fit = None
            if fit is not None:
                track.update(rotation=measured, pose_seen=fit_stamp, orientation_source=fit.get("method", "mesh_fit"),
                             constraint=fit["orientation_constraint"], fit_rmse_m=fit.get("fit_rmse_m"),
                             model_size_m=fit.get("model_size_m"))
            elif hand_rotation is not None:
                track.update(rotation=hand_rotation, orientation_source="hand_estimate")
            elif "rotation" in track:
                track["orientation_source"] = ("last_estimate" if track["orientation_source"] in {"hand_estimate","last_estimate"}
                                               else "last_seen")
            if grip and hand is not None and center is not None:
                relative = grip[2]
                if (relative is None or ident in accepted) and "rotation" in track:
                    relative = hand[:3,:3].T @ track["rotation"]
                self.hands[ident] = (side, hand[:3,:3].T @ (center-hand[:3,3]), relative)
        return self.objects()

    def objects(self):
        objects = []
        for ident in sorted(self.tracks):
            track, spec = self.tracks[ident], self.catalog[ident]
            size = track.get("model_size_m") or spec["size_m"]
            p, half = track["center"], np.asarray(size) / 2
            obj = dict(id=ident, label=spec["label"], position_m=p.round(4).tolist(),
                       bounds_m=np.round([p-half,p+half],4).tolist(),
                       position_source=track["source"], observed_ns=str(track["seen"]))
            if "yaw_symmetry_order" in spec:
                obj["model_size_m"] = size
            if "rotation" in track:
                obj.update(orientation_xyzw=Rotation.from_matrix(track["rotation"]).as_quat().round(7).tolist(),
                           orientation_source=track["orientation_source"], orientation_constraint=track["constraint"],
                           orientation_observed_ns=str(track["pose_seen"]))
                if track["fit_rmse_m"] is not None:
                    obj["fit_rmse_m"] = track["fit_rmse_m"]
            objects.append(obj)
        return objects
