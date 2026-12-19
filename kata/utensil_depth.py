"""Locate tea utensils from calibrated D435 images."""
from functools import lru_cache
from itertools import combinations
from math import ceil
from pathlib import Path

import cv2
import numpy as np
from kaina_policy.foreground_pointcloud import depth_rays
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from policies.reference_replay.pick_place_vision import (
    SAMPLE_STRIDE, components, depth_bowl_surface, depth_height_image, tabletop_pixels,
)

from .detection import NoTarget
from .modules import read
from .qwen_detection import restrict_depth_images


def _within_upper_footprint(points, heights, rule):
    # Depth near the base can be joined to the whisk in the image. Use the higher
    # bristles to constrain the footprint while keeping the full height in that area.
    top = np.quantile(heights, .95)
    upper_xy = points[heights >= top - rule["height_band_m"], :2]
    lo, hi = np.quantile(upper_xy, [.02, .98], axis=0)
    padding = rule["horizontal_padding_m"]
    return np.all((lo - padding <= points[:, :2]) & (points[:, :2] <= hi + padding), axis=1)


def _labels_near_box_center(labels, measured, box, min_pixels):
    left, top, right, bottom = box
    margin_x, margin_y = (right - left) / 4, (bottom - top) / 4
    center = np.s_[ceil((top + margin_y) / SAMPLE_STRIDE):ceil((bottom - margin_y) / SAMPLE_STRIDE),
                   ceil((left + margin_x) / SAMPLE_STRIDE):ceil((right - margin_x) / SAMPLE_STRIDE)]
    ids, counts = np.unique(labels[center][measured[center]], return_counts=True)
    return ids[(ids != 0) & (counts >= min_pixels)]


def _matches_shape(rule, bounds, table_heights, count):
    dx, dy = (bounds[1] - bounds[0])[:2]
    bottom, top = table_heights
    vertical = rule["vertical_span_m"]
    thick = rule.get("thick_surface")
    if thick is not None and count >= thick["min_pixels"]:
        vertical = (vertical[0], thick["max_vertical_span_m"])
    measurements = (min(dx, dy), max(dx, dy), top - bottom, top)
    ranges = (rule["short_xy_span_m"], rule["long_xy_span_m"], vertical,
              rule.get("top_height_m", rule["surface_height_m"]))
    return all(low <= value <= high for value, (low, high) in zip(measurements, ranges))


def _surface_candidates(images, rule, *, seed_box=None, allow_partial=False):
    x, y, z, _, workspace, above, plane = images
    low, high = rule["surface_height_m"]
    surface = workspace & (above > low) & (above < high)
    kernel = np.ones((3, 3), np.uint8)
    joined = cv2.morphologyEx(surface.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    connected = cv2.morphologyEx(joined, cv2.MORPH_OPEN, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
    if seed_box is None:
        selected = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= rule["min_pixels"]) + 1
    else:
        seed = rule["qwen_center"]
        measured = surface & (above >= seed["min_height_m"])
        selected = _labels_near_box_center(labels, measured, seed_box, seed["min_pixels"])
    upper_filter = rule.get("upper_surface_filter")
    candidates = []
    for label in selected:
        u, v, width, height, _ = stats[label]
        roi = np.s_[v:v + height, u:u + width]
        pixels = surface[roi] & (labels[roi] == label)
        if not allow_partial and pixels.sum() < rule["min_pixels"]:
            continue
        points = np.column_stack([axis[roi][pixels] for axis in (x, y, z)])
        heights = above[roi][pixels]
        if upper_filter is not None:
            keep = _within_upper_footprint(points, heights, upper_filter)
            count = keep.sum()
            if count < rule["min_pixels"] or count < len(points) * upper_filter["min_retained_fraction"]:
                continue
            points, heights = points[keep], heights[keep]
        bounds = np.quantile(points, [.02, .98], axis=0)
        center = bounds.mean(axis=0)
        lo, hi = rule["center_xy_m"]
        if np.any(center[:2] < lo) or np.any(center[:2] > hi):
            continue
        table_heights = np.quantile(heights, [.02, .98])
        if not allow_partial and not _matches_shape(rule, bounds, table_heights, len(points)):
            continue
        quality = dict(pixels=len(points), bounds=bounds.tolist(), table_plane=plane,
                       height_above_table_m=table_heights.tolist())
        candidates.append((center, points, quality))
    return candidates


def localize_utensil(frame, mount, settings, target, *, on_surface=None, images=None, image_box=None):
    """Locate the measured surface, optionally guided by a box in the aligned color frame."""
    if frame["calibration"].get("recorded_depth_alignment") != "color":
        raise ValueError("Expected D435 depth aligned with the color intrinsics")
    if images is None:
        images = depth_height_image(frame, mount, settings)
    rule = settings[target]
    if target == "chakin" and ("color_bgr" in frame or frame.get("color")):
        color = frame.get("color_bgr")
        if color is None:
            color = cv2.imdecode(np.frombuffer(frame["color"], np.uint8), cv2.IMREAD_COLOR)
        if color is None or color.shape[:2] != (frame["height"], frame["width"]):
            raise NoTarget("茶巾の深度に対応するカラー画像を取得できません")
        # Use the same light fabric criterion as the operator camera detector.
        fabric = color[::SAMPLE_STRIDE, ::SAMPLE_STRIDE].min(axis=2) > 110
        x, y, z, depth, workspace, above, plane = images
        images = x, y, z, depth, workspace & fabric, above, plane
    if image_box is not None and "qwen_center" in rule:
        # Keep the full outline when the measured shape matches the component at the box center.
        candidates = _surface_candidates(images, rule, seed_box=image_box)
        if not candidates:
            candidates = _surface_candidates(restrict_depth_images(images, image_box), rule,
                                              seed_box=image_box, allow_partial=True)
    else:
        if image_box is not None:
            images = restrict_depth_images(images, image_box)
        candidates = _surface_candidates(images, rule)
    if len(candidates) != 1:
        raise NoTarget(f"D435: expected one {target} depth surface, found {len(candidates)}")
    center, points, quality = candidates[0]
    if target == "chasen":
        # Compare the same visible surfaces across frames. Their separation is
        # view-dependent and is not an absolute estimate of the whisk angle.
        z = points[:, 2]
        low, high = np.quantile(z, [.25, .75])
        quality["upper_minus_lower_m"] = (np.median(points[z >= high], axis=0)
                                           - np.median(points[z <= low], axis=0)).tolist()
    if on_surface:
        on_surface(points, center, quality)
    return center, quality


def _caddy_lid_scores(gray, surface, templates):
    """Compare rotated lid patterns only on dark, caddy-sized surfaces above the table."""
    if not templates or any(template is None for template in templates):
        raise ValueError("Missing caddy lid template")
    height, width = templates[0].shape
    dark = surface & (gray[::SAMPLE_STRIDE, ::SAMPLE_STRIDE] < 100)
    joined = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, components, _ = cv2.connectedComponentsWithStats(joined)
    scores = np.full(gray.shape, -1., dtype=np.float32)
    regions = []
    for x, y, w, h, _ in components[1:]:
        x, y, w, h = np.asarray([x, y, w, h]) * SAMPLE_STRIDE
        if .75*width <= w <= 1.9*width and .8*height <= h <= 2.6*height:
            # The lid occupies the upper face of the visible black body.
            regions.append((max(0, x-width//3), min(gray.shape[1], x+w+width//3),
                            max(0, y-height//2), min(gray.shape[0], y+h)))
    if not regions:
        return scores
    for template in templates:
        # Undo the foreshortening of the horizontal lid before rotating its gold pattern.
        cy, cx = (np.array(template.shape)-1) / 2
        aspect = .73
        local = np.array([[1., 0., -cx], [0., 1./aspect, -cy/aspect], [0., 0., 1.]])
        rows, cols = np.ogrid[:template.shape[0], :template.shape[1]]
        inner = ((cols-cx)**2 + ((rows-cy)/aspect)**2 < (.8*cx)**2).astype(np.uint8)
        for angle in range(0, 360, 15):
            turn = np.eye(3)
            turn[:2] = cv2.getRotationMatrix2D((0., 0.), angle, 1.)
            affine = (np.linalg.inv(local) @ turn @ local)[:2]
            patch = cv2.warpAffine(template, affine, template.shape[::-1])
            for left, right, top, bottom in regions:
                crop = gray[top:bottom, left:right]
                if np.any(np.array(crop.shape) < patch.shape):
                    continue
                score = cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED, mask=inner)
                score[~np.isfinite(score) | (score > 1.0001)] = -1.
                h, w = score.shape
                v, u = top + int(cy), left + int(cx)
                view = scores[v:v+h, u:u+w]
                np.maximum(view, score, out=view)
    return scores


def match_caddy_lid(gray, images, rules, templates):
    """Verify the lid pattern against the same aligned depth capture."""
    x, y, z, _, workspace, above, plane = images
    low, high = rules["lid_height_m"]
    surface = workspace & (low <= above) & (above <= high)
    eligible = cv2.resize(surface.astype(np.uint8), (gray.shape[1], gray.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    scores = _caddy_lid_scores(gray, surface, templates)
    scores[~eligible] = -1
    _, best, _, (u, v) = cv2.minMaxLoc(scores)
    if best < rules["min_match_score"]:
        raise NoTarget(f"D435で棗の蓋を確認できません（類似度 {best:.2f}）")
    radius = min(templates[0].shape) // 2
    scores[max(0,v-radius):v+radius+1, max(0,u-radius):u+radius+1] = -1
    if scores.max() >= best - rules["min_score_margin"]:
        raise NoTarget("D435で棗の蓋を一つに絞れません")
    row, col = round(v/SAMPLE_STRIDE), round(u/SAMPLE_STRIDE)
    region = np.s_[max(0,row-3):row+4, max(0,col-3):col+4]
    valid = surface[region]
    if valid.sum() < 25 or np.ptp(np.quantile(z[region][valid], [.1, .9])) > .012:
        raise NoTarget("棗の蓋の中心に対応する深度が不足しています")
    points = np.column_stack([axis[region][valid] for axis in (x,y,z)])
    xyz = np.median(points, axis=0)
    quality = dict(lid_pixel=[u, v], match_score=best, pixels=len(points), table_plane=plane)
    return xyz, quality, points


def localize_caddy(frame, mount, planning, rules, templates, *, on_surface=None, box=None, tray_size=None):
    """Match the decorated lid in RGB and measure its center on the aligned depth surface."""
    if frame["calibration"].get("recorded_depth_alignment") != "color":
        raise ValueError("Expected caddy depth aligned to color")
    gray = cv2.imdecode(np.frombuffer(frame["color"], np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (frame["height"], frame["width"]):
        raise ValueError("Caddy color and depth dimensions differ")
    images = depth_height_image(frame, mount, planning)
    if box is not None:
        images = restrict_depth_images(images, box)
    xyz, quality, points = match_caddy_lid(gray, images, rules, templates)
    plane = quality["table_plane"]
    if tray_size is not None:
        from .tool_tracking import caddy_tray_center
        image = cv2.imdecode(np.frombuffer(frame["color"], np.uint8), cv2.IMREAD_COLOR)
        tray = caddy_tray_center(image[::SAMPLE_STRIDE, ::SAMPLE_STRIDE],
                                depth_rays(frame["calibration"], stride=SAMPLE_STRIDE),
                                np.asarray(mount), plane, tray_size)
        if tray is None or not np.isfinite(tray).all():
            raise NoTarget("棗の置き先となる丸盆の中心を確認できません")
        quality["tray_center_xyz_m"] = tray.tolist()
    if on_surface:
        on_surface(points, xyz, quality)
    return xyz, quality


def localize_kensui(frame, mount, planning, rules, template, *, box=None):
    """Measure the rim of the waste bowl whose color image matches the current reference."""
    settings = dict(planning, cup_height_m=rules["height_m"], cup_diameter_m=rules["diameter_m"])
    images = depth_height_image(frame, mount, settings)
    if box is not None:
        images = restrict_depth_images(images, box)
    center, bounds, selected = depth_bowl_surface(
        images, frame["calibration"]["color_intrinsics"]["fx"], settings, rules["center_y_m"])
    color = cv2.imdecode(np.frombuffer(frame["color"], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if color is None or color.shape != (frame["height"], frame["width"]):
        raise ValueError("D435: Kensui color image and aligned depth dimensions differ")

    rows, cols = np.nonzero(selected)
    # Ignore isolated depth pixels when cutting the corresponding color patch.
    top, left = np.floor(np.quantile([rows, cols], .005, axis=1)).astype(int) * SAMPLE_STRIDE
    bottom, right = (np.ceil(np.quantile([rows, cols], .995, axis=1)).astype(int) + 1) * SAMPLE_STRIDE
    height, width = template.shape
    patch = cv2.resize(color[top:bottom, left:right], (width, height), interpolation=cv2.INTER_AREA)
    # Compare the rim and walls, whose appearance is stable when there is water inside.
    radius_sq = np.linspace(-1, 1, height)[:, None]**2 + np.linspace(-1, 1, width)**2
    annulus = ((.55**2 <= radius_sq) & (radius_sq <= 1.)).astype(np.uint8)
    score = float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED, mask=annulus)[0, 0])
    if not np.isfinite(score) or score < rules["min_match_score"]:
        raise NoTarget(f"D435: Kensui differs from the current reference ({score:.2f})")

    rim = np.r_[center[:2], bounds[1, 2]]
    return rim, dict(bounds_m=bounds.tolist(), pixels=int(selected.sum()), match_score=score)


def kensui_pour_rim(frame, mount, planning, rules, *, box=None, images=None):
    """Fit the visible arc of the dark waste bowl, including bowls clipped by the D435 image edge."""
    if images is None:
        images = depth_height_image(frame, mount, planning)
    if box is not None:
        images = restrict_depth_images(images, box)
    x, y, z, _, workspace, above, _ = images
    gray = (cv2.cvtColor(frame["color_bgr"], cv2.COLOR_BGR2GRAY) if "color_bgr" in frame else
            cv2.imdecode(np.frombuffer(frame["color"], np.uint8), cv2.IMREAD_GRAYSCALE))
    if gray is None or gray.shape != (frame["height"], frame["width"]):
        raise ValueError("建水のカラー画像と深度画像の寸法が一致しません")
    low, high = rules["center_y_m"]
    rmin, rmax = np.asarray(rules["diameter_m"]) / 2
    # A Qwen region also requires two independent depth fits in recover_d435.
    # Allow a partly occluded rim there while retaining over half a circle of measured support.
    min_fraction, min_sectors = (.60, 7) if box is not None else (.65, 8)
    dark = ((gray[::SAMPLE_STRIDE, ::SAMPLE_STRIDE] < 90) & workspace & (above > .025) & (above < .102)
            & (y >= low-rmax) & (y <= high+rmax))
    joined = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    candidates = []
    for label in range(1, count):
        u, v, w, h, area = stats[label]
        if area < 300:
            continue
        roi = np.s_[v:v+h, u:u+w]
        selected = (labels[roi] == label) & dark[roi]
        points = np.column_stack([axis[roi][selected] for axis in (x, y, z)])
        if len(points) < 250:
            continue
        top = np.quantile(points[:, 2], .96)
        xy = points[(top-.008 <= points[:, 2]) & (points[:, 2] <= top+.003), :2]
        if len(xy) < 60:
            continue
        seed = [*np.median(points[:, :2], axis=0), (rmin+rmax)/2]
        fit = least_squares(lambda c: np.linalg.norm(xy-c[:2], axis=1)-c[2], seed,
                            bounds=([-np.inf, -np.inf, rmin], [np.inf, np.inf, rmax]), loss="soft_l1", f_scale=.002)
        center, radius = fit.x[:2], fit.x[2]
        support = xy[np.abs(fit.fun) < .004] - center
        sectors, _ = np.histogram(np.arctan2(support[:, 1], support[:, 0]), bins=12, range=(-np.pi, np.pi))
        # The rim's height band excludes the bottom of a deep bowl. Measure its interior
        # directly on valid dark depth cells inside the fitted circle.
        interior = workspace & (gray[::SAMPLE_STRIDE, ::SAMPLE_STRIDE] < 90) & (above > -.003)
        inner = z[interior & ((x-center[0])**2 + (y-center[1])**2 < (.55*radius)**2)]
        if (fit.success and not fit.active_mask.any() and low <= center[1] <= high
                and len(support) >= min_fraction*len(xy) and (sectors >= 3).sum() >= min_sectors
                and len(inner) >= 20 and top-np.median(inner) > .012):
            candidates.append((np.r_[center, top], dict(radius_m=float(radius), rim_points=len(support),
                                                        rim_sectors=int((sectors >= 3).sum()))))
    if len(candidates) != 1:
        raise NoTarget(f"湯捨て先の建水の縁を一意に確認できません（候補{len(candidates)}件）")
    return candidates[0]


@lru_cache(maxsize=1)
def kensui_rim_model():
    data = read(Path("/kata/library/operator-tools/pose-models.json"))
    points = np.asarray(data["models"]["black_bowl"]["points"], dtype=float) * data["unit_m"]
    points[:, 2] -= points[:, 2].max()
    return points


def kensui_on_rim_plane(frame, region, mount, planning, rules, height):
    """Fit the metric bowl to the startup image box at the demonstrated rim height."""
    w, h = frame["width"], frame["height"]
    box = region.get("box_px")
    if (region.get("image_size_px") != [w, h] or not isinstance(box, list) or len(box) != 4
            or any(type(n) is not int for n in box) or not 0 <= box[0] < box[2] <= w
            or not 0 <= box[1] < box[3] <= h or region.get("session_id") != frame["session_id"]):
        raise NoTarget("開始画像の建水の枠とD435の撮影条件が一致しません")
    intr = frame["calibration"]["color_intrinsics"]
    if (intr["width"], intr["height"]) != (w, h):
        raise ValueError("建水の開始画像とD435の内部パラメータの寸法が一致しません")
    u0, v0, u1, v1 = box
    stride = 2
    pixels = np.array([[v0, u0], [v0, u1-1], [v1-1, u1-1], [v1-1, u0]]) // stride
    optical = depth_rays(frame["calibration"], stride)[pixels[:, 0], pixels[:, 1]]
    rays = optical @ mount[:3, :3].T
    if not np.all(rays[:, 2] < 0.) or height >= mount[2, 3] or np.any(pixels[0] == pixels[2]):
        raise NoTarget("開始画像の建水を録画の縁の高さに投影できません")
    # Each image edge defines a plane through the camera, tangent to the 3D bowl.
    # Translating the rim in XY translates all four model support distances linearly.
    normals = np.cross(rays, np.roll(rays, -1, axis=0))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    normals *= np.sign(normals @ rays.mean(axis=0))[:, None]
    rhs = normals @ (mount[:3, 3] - [0., 0., height]) - (kensui_rim_model() @ normals.T).min(axis=0)
    # A silhouette clipped by the image boundary only bounds that side of the bowl.
    pad_u, pad_v = .1*(u1-u0), .1*(v1-v0)
    visible = np.array([v0 > pad_v, w-u1 > pad_u, h-v1 > pad_v, u0 > pad_u])
    center, _, rank, _ = np.linalg.lstsq(normals[visible, :2], rhs[visible], rcond=None)
    residual = normals[:, :2] @ center - rhs
    residual[~visible] = np.maximum(residual[~visible], 0.)
    error = float(np.max(np.abs(residual)))
    lower, upper = planning["workspace_xy_m"]
    low_y, high_y = rules["center_y_m"]
    if (rank != 2 or error > .12*rules["diameter_m"][1] or not np.isfinite(center).all()
            or not (np.all(center >= lower) and np.all(center <= upper) and low_y <= center[1] <= high_y)):
        raise NoTarget("開始画像の枠に作業域内の建水の形状を合わせられません")
    return np.r_[center, height], dict(startup_region=region, rim_method="projected_bowl_outline",
                                      plane_z_m=float(height), box_fit_error_m=error)


def whisk_bowl_rim(frame, mount, settings, cup):
    """Fit the circular lip of the occupied bowl to its upper-wall depth."""
    bounds = np.asarray(cup["bounds"])
    seed = np.asarray(cup["center"])[:2]
    height = bounds[1, 2]
    xyz, hsv, _, _, _ = tabletop_pixels(frame, mount, settings)
    diameters = np.asarray(settings["cup_diameter_m"])
    nearby = np.linalg.norm(xyz[..., :2] - seed, axis=-1) <= .55 * diameters[1]
    points = xyz[nearby & (hsv[..., 2] < settings.get("cup_value_max", 110)) & (np.abs(xyz[..., 2] - height) <= .008), :2]
    if len(points) < 40:
        raise NoTarget("茶碗の縁の深度点が足りません")

    def residual(circle):
        return np.linalg.norm(points - circle[:2], axis=1) - circle[2]

    fit = least_squares(residual, [*seed, np.mean(diameters)/2], loss="soft_l1", f_scale=.002)
    center, radius = fit.x[:2], fit.x[2]
    support = points[np.abs(residual(fit.x)) < .004] - center
    angles = np.arctan2(support[:, 1], support[:, 0])
    sectors, _ = np.histogram(angles, bins=12, range=(-np.pi, np.pi))
    if (not fit.success or not diameters[0] < 2*radius < diameters[1]
            or len(support) < .6 * len(points) or (sectors >= 3).sum() < 8
            or np.linalg.norm(center - seed) > .5 * radius):
        raise NoTarget("茶碗の開口を囲む円弧を深度で確認できません")
    return dict(xyz_m=[*center, height], radius_m=float(radius), points=len(support))


def localize_held_whisk(frame, mount, settings, palm, *, box=None, plastic=False):
    """Locate the held whisk and identify its wider bristle end."""
    xyz, hsv, _, above, _ = tabletop_pixels(frame, mount, settings)
    hue, saturation, value = hsv.transpose(2, 0, 1)
    if plastic:
        mask = (6 <= hue) & (hue <= 38) & (saturation >= 40) & (value >= 45) & (above > .08)
    else:
        mask = (8 <= hue) & (hue <= 43) & (saturation >= 80) & (value >= 50) & (above > .085)
    mask &= np.linalg.norm(xyz - palm, axis=-1) < .18
    if box is not None:
        u0, v0, u1, v1 = (ceil(n / SAMPLE_STRIDE) for n in box)
        region = np.zeros_like(mask)
        region[v0:v1, u0:u1] = True
        mask &= region
    points = xyz[mask]
    voxel = .006
    labels, records = components(points, voxel=voxel)
    parts = [points[labels == item["label"]] for item in records if item["voxels"] >= (40 if plastic else 55)]
    surfaces = list(parts)
    if plastic:
        # The closed fingers hide the neck between the molded head and handle.
        for a, b in combinations(parts, 2):
            if cKDTree(a).query(b)[0].min() < .038:
                surfaces.append(np.concatenate((a, b)))
    candidates = []
    for surface in surfaces:
        if plastic:
            _, ids = np.unique(np.floor(surface / .003), axis=0, return_index=True)
            surface = surface[ids]
        mean = surface.mean(axis=0)
        spread, axes = np.linalg.eigh(np.cov(surface.T))
        local = (surface - mean) @ axes
        bounds = np.quantile(local, [.02, .98], axis=0)
        _, width, length = bounds[1] - bounds[0]
        min_length, min_width = (.095, .038) if plastic else (.065, .018)
        if not (min_length <= length <= .14 and min_width <= width <= .070 and spread[-1] >= 2.5 * spread[-2]):
            continue
        center = mean + axes @ bounds.mean(axis=0)
        candidates.append((center, axes, bounds, local))
    if len(candidates) != 1:
        raise NoTarget(f"D435で右手の茶筅を一意に確認できません（候補{len(candidates)}件）")
    center, axes, bounds, local = candidates[0]
    lo, hi = bounds[:, -1]
    length = hi - lo
    # Compare transverse widths at opposite ends. PCA alone cannot distinguish
    # the handle from the bristles, and its axis sign can flip between frames.
    widths = []
    band = (.25 if plastic else .2) * length
    for left, right in ((lo, lo + band), (hi - band, hi)):
        end = local[(local[:, 2] >= left) & (local[:, 2] <= right), 1]
        if len(end) < 10:
            raise NoTarget("D435で茶筅の両端の幅を確認できませんでした")
        narrow, wide = np.quantile(end, [.05, .95])
        widths.append(wide - narrow)
    if abs(widths[1] - widths[0]) < voxel:
        raise NoTarget("D435で茶筅の穂先と柄を区別できませんでした")
    axis = axes[:, -1] if widths[1] > widths[0] else -axes[:, -1]
    if plastic and not (.012 < min(widths) < .035 and .035 < max(widths) < .070):
        raise NoTarget("プラ茶筅の柄と穂の幅を確認できませんでした")
    return center, dict(axis_xyz=axis.tolist(), visible_length_m=float(length), points=len(local),
                        bristle_tip_xyz_m=(center + .5 * length * axis).tolist())


def feedback_burst(name, cutoff, stop, acquire, locate, rule):
    """Require a single stable surface in three new frames. Never reuse a startup detection."""
    from .detection import ObservationUnavailable, find_target
    samples = []
    for _ in range(9):
        frame, (xyz, quality) = find_target("D435 " + name, 2, cutoff, stop, acquire, locate)
        cutoff = frame["monotonic_ns"]
        if samples:
            previous = samples[-1][0]
            if frame["session_id"] != previous["session_id"] or frame["sequence"] <= previous["sequence"]:
                raise ObservationUnavailable("把持確認中にD435のフレームが不連続になりました")
        samples.append((frame, xyz, quality))
        samples = samples[-3:]
        if len(samples) < 3:
            continue
        points = np.stack([row[1] for row in samples])
        spread = np.linalg.norm(points[:, None] - points[None, :], axis=2).max()
        if spread <= rule["max_spread_m"] and cutoff - samples[0][0]["monotonic_ns"] <= 400_000_000:
            quality = dict(quality, feedback_sequences=[row[0]["sequence"] for row in samples],
                           feedback_spread_m=float(spread))
            if name == "chasen":
                axes = np.array([row[2]["upper_minus_lower_m"] for row in samples])
                quality["upper_minus_lower_m"] = np.median(axes, axis=0).tolist()
            return frame, (np.median(points, axis=0), quality)
    raise ObservationUnavailable(f"{name}のD435位置が安定しません（{spread*1000:.1f} mm）")
