"""Locate the v2.3 toys and basket from one color-aligned D435 RGB-D frame."""

import cv2
import numpy as np

from kaina_policy.foreground_pointcloud import depth_rays, rigid_matrix
from kaina_policy.integrations.table_geometry import plane_fit
from scipy import ndimage, optimize


from kata.detection import NoTarget


SAMPLE_STRIDE = 2


def components(points, voxel=.006):
    """Label the unchanged extractor's surviving occupied surface voxels."""
    points = np.asarray(points)
    if not len(points):
        return np.empty(0, np.int32), []
    grid = np.floor(points.astype(np.float64) / voxel).astype(np.int64)
    grid -= grid.min(0)
    shape = grid.max(0) + 1
    if np.prod(shape.astype(float)) > 12_000_000:
        raise ValueError('Component grid exceeds the foreground extractor limit')
    occupied = np.zeros(tuple(shape), bool)
    occupied[tuple(grid.T)] = True
    labels, count = ndimage.label(occupied, np.ones((3, 3, 3), bool))
    point_labels = labels[tuple(grid.T)]
    unique, first = np.unique(grid, axis=0, return_index=True)
    voxel_labels = labels[tuple(unique.T)]
    records = []
    for label in range(1, count + 1):
        # Equal weight per occupied voxel rather than per perspective depth pixel.
        selected = points[first[voxel_labels == label]]
        bounds = np.quantile(selected, [.02, .98], axis=0)
        records.append({'label': label, 'points': int((point_labels == label).sum()),
                        'voxels': len(selected), 'center': bounds.mean(0).tolist(),
                        'median': np.median(selected, 0).tolist(),
                        'bounds': bounds.tolist(), 'extent': np.diff(bounds, axis=0)[0].tolist()})
    return point_labels, records


def component_selection(points, predicate, name, *, cap_mask=None):
    voxel = .006
    labels, records = components(points, voxel=voxel)
    candidates = sorted((row for row in records if predicate(row)), key=lambda row: -row['voxels'])
    ambiguous = len(candidates) > 1 and candidates[1]['voxels'] > .65 * candidates[0]['voxels']
    if ambiguous and cap_mask is not None:
        # A visible yellow cap distinguishes the mushroom from the white robot hand.
        cap_voxels = np.floor(points[cap_mask].astype(np.float64) / voxel).astype(np.int64)
        cap_labels = labels[cap_mask]
        with_cap = [row for row in candidates
                    if len(np.unique(cap_voxels[cap_labels == row['label']], axis=0)) >= 12]
        if len(with_cap) == 1:
            candidates = with_cap
            ambiguous = False
    if not candidates or ambiguous:
        raise NoTarget(f'D435: expected one visible {name} in its workspace; found {len(candidates)} candidates')
    best = candidates[0]
    return labels == best['label'], best


def choose_component(points, predicate, name, *, cap_mask=None):
    selected, record = component_selection(points, predicate, name, cap_mask=cap_mask)
    return points[selected], record


def upright_pose(center, x_axis, normal):
    x_axis = x_axis - (x_axis @ normal) * normal
    x_axis /= np.linalg.norm(x_axis)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x_axis, np.cross(normal, x_axis), normal))
    pose[:3, 3] = center
    return pose


def depth_table_plane(x, y, z, workspace):
    """Fit tabletop height in the depth image, starting with its dominant height band."""
    # Fit on a sparse image grid. The bowl mask below uses the full detector grid.
    x, y, z, workspace = (image[::4, ::4] for image in (x, y, z, workspace))
    visible = workspace & (z > -.53) & (z < -.34)
    if visible.sum() < 100:
        raise NoTarget('D435: insufficient tabletop depth in the workspace')
    x, y, z = x[visible], y[visible], z[visible]
    counts, edges = np.histogram(z, bins=np.linspace(-.53, -.34, 39))
    i = int(counts.argmax())
    residual = z - (edges[i] + edges[i + 1]) / 2
    design = np.column_stack((x, y, np.ones(len(z))))
    min_support = max(45, .12 * len(z))

    def fit_band(residual, width, minimum):
        inliers = np.abs(residual) < width
        if inliers.sum() < minimum:
            raise NoTarget('D435: insufficient tabletop support')
        coefficients, _, rank, _ = np.linalg.lstsq(design[inliers], z[inliers], rcond=None)
        if rank < 3:
            raise NoTarget('D435: tabletop depth does not span a plane')
        a, b, c = coefficients
        length = np.linalg.norm([a, b, 1.])
        normal = np.array([-a, -b, 1.]) / length
        residual = z - (a * x + b * y + c)
        rms_mm = float(np.sqrt(np.mean(residual[inliers]**2)) * 1000 / length)
        return residual, inliers.sum(), dict(normal=normal.tolist(), plane_offset=float(-c / length), plane_rms_mm=rms_mm)

    for _ in range(2):
        residual, support, plane = fit_band(residual, .012, min_support)
    if plane['plane_rms_mm'] > 5:
        # Raised mats and nearby edges can skew the broad band. Refine against the
        # main surface only when most of the original support still agrees.
        min_support = max(min_support, .70 * support)
        for width in (.008, .007):
            residual, _, plane = fit_band(residual, width, min_support)
    if plane['plane_rms_mm'] > 5 or plane['normal'][2] < np.cos(np.deg2rad(3)):
        raise NoTarget('D435: tabletop depth exceeds the plane fit tolerance')
    return plane


def depth_height_image(frame, robot_from_d435, settings):
    """Project aligned Z16 pixels into the common tabletop frame, preserving image connectivity."""
    height, width = frame['height'], frame['width']
    intrinsics = frame['calibration']['color_intrinsics']
    if (width, height) != (intrinsics['width'], intrinsics['height']):
        raise ValueError('D435: depth image dimensions differ from calibration')
    scale = frame['depth_scale']
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('D435: invalid depth scale')
    raw = np.ndarray((height, width), dtype='<u2', buffer=frame['depth_z16'], strides=(frame['depth_stride'], 2))
    depth = raw[::SAMPLE_STRIDE, ::SAMPLE_STRIDE].astype(np.float32) * scale
    rays = depth_rays(frame['calibration'], stride=SAMPLE_STRIDE)
    mount = rigid_matrix(robot_from_d435).astype(np.float32)
    x, y, z = (depth * (rays @ axis[:3]) + axis[3] for axis in mount[:3])
    lo, hi = settings['workspace_xy_m']
    workspace = ((depth > .15) & (depth < 1.2) & (lo[0] <= x) & (x <= hi[0]) & (lo[1] <= y) & (y <= hi[1]))
    plane = depth_table_plane(x, y, z, workspace)
    normal = np.asarray(plane['normal'])
    above = normal[0] * x + normal[1] * y + normal[2] * z + plane['plane_offset']
    return x, y, z, depth, workspace, above, plane


def kettle_bodies(xyz, foreground, camera, plane, settings, *, closing, opening, projected_support=False):
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing, closing))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening, opening))
    connected = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel)
    connected = cv2.morphologyEx(connected, cv2.MORPH_OPEN, open_kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
    candidates = []
    radii = np.asarray(settings['body_radii_m'])
    scale = radii[0] / radii
    for label in range(1, count):
        u, v, w, h, area = stats[label]
        if area < settings['min_pixels']:
            continue
        roi = np.s_[v:v+h, u:u+w]
        pixels = foreground[roi] & (labels[roi] == label)
        if pixels.sum() < settings['min_pixels']:
            continue
        points = np.column_stack([axis[roi][pixels] for axis in xyz])
        xy_min, xy_max = settings['body_workspace_xy_m']
        visible = np.median(points, axis=0)
        if np.any(visible[:2] < xy_min) or np.any(visible[:2] > xy_max):
            continue
        # The median of visible metal is on the camera-facing wall. Fit the center
        # behind it. A robust surface fit excludes protruding spout and stand pixels.
        sample = points[::max(1,len(points)//900)].astype(float)
        sight = visible - camera
        guess = visible + .7*radii[0]*sight/np.linalg.norm(sight)
        def residual(center):
            return np.linalg.norm((sample-center)*scale, axis=1) - radii[0]
        fit = optimize.least_squares(residual, guess, loss='cauchy', f_scale=.005, max_nfev=60)
        center = fit.x
        errors = abs(np.linalg.norm((points-center)*scale,axis=1)-radii[0])
        inliers = errors <= settings['surface_tolerance_m']
        if (not fit.success or inliers.sum() < settings['min_pixels']
                or np.any(center[:2] < xy_min) or np.any(center[:2] > xy_max)):
            continue
        bounds = np.quantile(points[inliers], [.02,.98],axis=0)
        if np.any(bounds[1]-bounds[0] < settings['min_visible_body_span_m']):
            continue
        # Convex kettle walls face the camera. The inner surface of the adjacent
        # waste bowl can fit the same radius, but its visible wall is behind its center.
        front = np.mean(((points[inliers]-center)*scale**2) @ (camera-center) > 0)
        if front < settings['min_front_surface_fraction']:
            continue
        min_fraction = settings['min_surface_fraction']
        if inliers.mean() < min_fraction:
            if not projected_support:
                continue
            # In scaled coordinates the ellipsoid is a sphere. A depth ray
            # outside that sphere's silhouette belongs to its surroundings.
            rays = (points-camera)*scale
            eye = (camera-center)*scale
            closest = -(rays @ eye) / np.sum(rays**2, axis=1)
            radius = radii[0] + settings['surface_tolerance_m']
            silhouette = (closest > 0) & (np.linalg.norm(eye + closest[:, None]*rays, axis=1) <= radius)
            if np.count_nonzero(inliers & silhouette) < max(settings['min_pixels'], min_fraction*silhouette.sum()):
                continue
        candidates.append((center, points, dict(body_radii_m=radii.tolist(), front_surface_fraction=float(front),
                           pixels=int(inliers.sum()), bounds=bounds.tolist(),
                           surface_rmse_m=float(np.sqrt(np.mean(errors[inliers]**2))), table_plane=plane)))
    return candidates


def localize_depth_kettle(frame, robot_from_d435, settings, *, on_surface=None, images=None, reference_center=None):
    """Fit the rounded kettle body to its measured depth surface on the rear-left tabletop."""
    if frame['calibration'].get('recorded_depth_alignment') != 'color':
        raise ValueError('D435: expected color-aligned kettle depth')
    x, y, z, _, workspace, above, plane = images if images is not None else depth_height_image(frame, robot_from_d435, settings)
    low, high = settings['body_surface_height_m']
    foreground = workspace & (above > low) & (above < high)
    camera = rigid_matrix(robot_from_d435)[:3,3]
    candidates = kettle_bodies((x, y, z), foreground, camera, plane, settings, closing=5, opening=5)
    if not candidates:
        # Separate a body joined to the stand or nearby foreground by a narrow depth bridge.
        candidates = kettle_bodies((x, y, z), foreground, camera, plane, settings,
                                   closing=3, opening=11, projected_support=True)
    if reference_center is not None:
        # Match the support level of the recorded body, including a kettle placed directly on the mat.
        reference = np.asarray(reference_center, dtype=float)
        radius = settings['body_radii_m']
        candidates = [row for row in candidates if abs(row[0][2] - reference[2]) <= radius[2]]
        if len(candidates) > 1:
            candidates.sort(key=lambda row: np.linalg.norm(row[0] - reference))
            if np.linalg.norm(candidates[1][0] - reference) - np.linalg.norm(candidates[0][0] - reference) > radius[0]:
                candidates = candidates[:1]
    if len(candidates) != 1:
        raise NoTarget(f'D435深度でやかん本体を一意に特定できません（候補{len(candidates)}件）')
    center, points, quality = candidates[0]
    if reference_center is not None:
        quality.update(reference_body_center_m=reference.tolist(), shift_from_recording_m=(center-reference).tolist())
    if on_surface:
        on_surface(points, center, quality)
    return center, quality


def depth_bowl_surface(images, focal_length, settings, center_y_m):
    """Find a single bowl surface in the aligned depth image."""
    x, y, z, depth, workspace, above, _ = images
    min_height, max_height = settings['cup_height_m']
    foreground = workspace & (above > min_height) & (above < max_height)
    # Close small depth holes for connectivity. Only measured pixels contribute to the pose.
    connected = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if contact_width := settings.get('cup_contact_width_m'):
        # A finger touching the rim can join the whole hand to the bowl. Fill holes in
        # the silhouette so missing interior depth does not split the bowl itself.
        cell_width = SAMPLE_STRIDE * np.median(depth[workspace]) / focal_length
        radius = max(1, round(contact_width / (2 * cell_width)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        silhouette = ndimage.binary_fill_holes(connected).astype(np.uint8)
        connected = cv2.morphologyEx(silhouette, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
    y_min, y_max = center_y_m
    diameter_min, diameter_max = settings['cup_diameter_m']
    candidates = []
    for label in range(1, count):
        u, v, w, h, area = stats[label]
        if area < 24:
            continue
        roi = np.s_[v:v+h, u:u+w]
        pixels = foreground[roi] & (labels[roi] == label)
        if np.count_nonzero(pixels) < 24:
            continue
        px, py, pz = (axis[roi][pixels] for axis in (x, y, z))
        bounds = np.array([np.quantile(axis, [.02, .98]) for axis in (px, py, pz)]).T
        center = bounds.mean(axis=0)
        dx, dy, dz = bounds[1] - bounds[0]
        diameter = max(dx, dy)
        if not (y_min <= center[1] <= y_max and diameter_min < diameter < diameter_max
                and min(dx, dy) > .65 * diameter and dz > .024):
            continue
        # An open bowl has a recessed center. A raised hand can have the same footprint.
        radius = np.hypot((px-center[0]) / (.5*dx), (py-center[1]) / (.5*dy))
        heights = above[roi][pixels]
        rim_range = settings.get('cup_rim_height_m')
        if rim_range is not None and not rim_range[0] <= np.quantile(heights, .98) < rim_range[1]:
            continue
        inner = heights[radius < .52]
        rim = heights[(radius > .75) & (radius < 1.1)]
        if len(inner) >= 8 and len(rim) >= 8 and np.median(rim) - np.median(inner) > .008:
            candidates.append((label, center, bounds))
    if len(candidates) != 1:
        raise NoTarget(f'D435: expected one bowl in the depth image; found {len(candidates)}')
    label, center, bounds = candidates[0]
    return center, bounds, foreground & (labels == label)


def localize_depth_cup(frame, robot_from_d435, settings, *, handover=False, on_selection=None, on_surface=None, images=None):
    """Select the bowl as a connected region of the aligned Z16 image."""
    if images is None:
        images = depth_height_image(frame, robot_from_d435, settings)
    x, y, z, _, _, _, plane = images
    normal = np.asarray(plane['normal'])
    region = 'handover_object_y_m' if handover else 'right_object_y_m'
    center, bounds, selected = depth_bowl_surface(
        images, frame['calibration']['color_intrinsics']['fx'], settings, settings[region])
    if on_selection is not None:
        on_selection(selected)
    tx, ty = settings['table_anchor_xy_m']
    tz = -(normal[0] * tx + normal[1] * ty + plane['plane_offset']) / normal[2]
    name = 'handover_cup' if handover else 'right_cup'
    forward = np.array([1., 0., 0.])
    anchors = {name: upright_pose(center, forward, normal), 'table': upright_pose([tx, ty, tz], forward, normal)}
    quality = dict(table_plane=plane, cup_detection={'source': 'depth'})
    quality[name] = dict(center=center.tolist(), bounds=bounds.tolist(), pixels=int(selected.sum()))
    if on_surface:
        on_surface(np.column_stack([axis[selected] for axis in (x, y, z)]), center, quality)
    return anchors, quality


def tabletop_points(frame, robot_from_d435, settings):
    robot_from_d435 = rigid_matrix(robot_from_d435)
    width, height = int(frame['width']), int(frame['height'])
    depth = np.ndarray((height, width), dtype='<u2', buffer=frame['depth_z16'],
                       strides=(frame['depth_stride'], 2))[::SAMPLE_STRIDE, ::SAMPLE_STRIDE]
    optical_z = depth.astype(np.float32) * frame['depth_scale']
    optical = depth_rays(frame['calibration'], stride=SAMPLE_STRIDE) * optical_z[..., None]
    xyz = optical @ robot_from_d435[:3, :3].T + robot_from_d435[:3, 3]
    lo, hi = settings['workspace_xy_m']
    workspace = ((optical_z > .15) & (optical_z < 1.2)
                 & np.all((xyz[..., :2] >= lo) & (xyz[..., :2] <= hi), axis=-1))
    possible_table = workspace & (xyz[..., 2] > -.53) & (xyz[..., 2] < -.34)
    if np.count_nonzero(possible_table) < 100:
        raise ValueError('D435: insufficient tabletop depth in the RGB-D workspace')
    plane = plane_fit(optical[possible_table], robot_from_d435)
    normal = np.asarray(plane['normal'])
    above = xyz @ normal + plane['plane_offset']
    return xyz, workspace, above, plane


def tabletop_pixels(frame, robot_from_d435, settings):
    rgb = cv2.imdecode(np.frombuffer(frame['color'], np.uint8), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape[:2] != (int(frame['height']), int(frame['width'])):
        raise ValueError('D435: RGB and aligned depth dimensions differ')
    hsv = cv2.cvtColor(rgb[::SAMPLE_STRIDE, ::SAMPLE_STRIDE], cv2.COLOR_BGR2HSV)
    xyz, workspace, above, plane = tabletop_points(frame, robot_from_d435, settings)
    return xyz, hsv, workspace, above, plane


def localize(frame, robot_from_d435, settings):
    xyz, hsv, workspace, above, plane = tabletop_pixels(frame, robot_from_d435, settings)
    normal = np.asarray(plane['normal'])
    hue, saturation, value = hsv.transpose(2, 0, 1)
    warm = (hue >= 4) & (hue <= 43) & (saturation >= 75) & (value >= 65)

    # Keep one connected dark raised footprint near the workspace centre.
    basket_points, basket = choose_component(xyz[workspace & (above > .013) & (above < .16) & (value < 90)],
        lambda row: (row['voxels'] >= 450 and .18 < row['extent'][1] < .39 and row['extent'][2] > .045
                     and settings['basket_y_m'][0] <= row['center'][1] <= settings['basket_y_m'][1]), 'basket')
    rectangle = cv2.minAreaRect(basket_points[:, :2].astype(np.float32))
    box = cv2.boxPoints(rectangle)
    edges = np.roll(box, -1, axis=0) - box
    length = np.linalg.norm(edges, axis=1)
    if not .08 < length.min() < .25 or not .21 < length.max() < .40:
        raise ValueError('D435: basket footprint differs from the recorded basket')
    long = edges[np.argmax(length)]
    x_axis = np.array([long[1], -long[0], 0.])
    x_axis *= 1 if x_axis[0] > 0 else -1
    basket_pose = upright_pose(np.r_[rectangle[0], np.quantile(basket_points[:, 2], .90)], x_axis, normal)

    transforms = {'basket': basket_pose}
    quality = {'basket': basket, 'table_plane': plane}
    robot_y = xyz[..., 1]
    for side in ('right', 'left'):
        y_min, y_max = settings[f'{side}_object_y_m']
        side_region = workspace & (robot_y >= y_min) & (robot_y <= y_max)
        cap_mask = None
        if side == 'right':
            mask = side_region & warm & (above > .009) & (above < .08)
            eligible = lambda row: row['voxels'] >= 90 and .045 < max(row['extent'][:2]) < .17
            name = 'right meat toy'
        else:
            # The pale stalk remains visible when the wrist occludes the yellow cap.
            mask = side_region & (value >= 90) & (above > .012) & (above < .063)
            eligible = lambda row: row['voxels'] >= 95 and .040 < max(row['extent'][:2]) < .15
            name = 'left mushroom toy'
            cap_mask = (warm & (hue >= 12) & (hue <= 36))[mask]
        points, record = choose_component(xyz[mask], eligible, name, cap_mask=cap_mask)
        center = record['center']
        pose = np.eye(4)
        pose[:3, 3] = center
        if side == 'right' and settings['apply_meat_yaw']:
            _, _, axes = np.linalg.svd(points[:, :2] - points[:, :2].mean(axis=0), full_matrices=False)
            axis = axes[0] * (1 if axes[0, 1] >= 0 else -1)
            pose = upright_pose(center, np.r_[axis[1], -axis[0], 0.], normal)
        transforms[side], quality[side] = pose, record
    return transforms, quality


def localize_cup(frame, robot_from_d435, settings, *, handover=False, cup_mask=None, on_selection=None, on_surface=None):
    if cup_mask is None:
        xyz, hsv, workspace, above, plane = tabletop_pixels(frame, robot_from_d435, settings)
        cup_pixels = hsv[..., 2] < settings.get('cup_value_max', 110)
    else:
        if cup_mask.shape != (frame['height'], frame['width']) or cup_mask.dtype != np.bool_:
            raise ValueError('D435: cup mask and aligned depth dimensions or type differ')
        if not cup_mask.any():
            raise NoTarget('D435: no tea bowl in the color image')
        xyz, workspace, above, plane = tabletop_points(frame, robot_from_d435, settings)
        cup_pixels = cup_mask[::SAMPLE_STRIDE, ::SAMPLE_STRIDE]

    normal = np.asarray(plane['normal'])
    x, y = settings['table_anchor_xy_m']
    z = -(normal[0] * x + normal[1] * y + plane['plane_offset']) / normal[2]
    table = upright_pose(np.array([x, y, z]), np.array([1., 0., 0.]), normal)
    region = 'handover_object_y_m' if handover else 'right_object_y_m'
    y_min, y_max = settings[region]
    min_height, max_height = settings['cup_height_m']
    mask = (workspace & cup_pixels & (xyz[..., 1] >= y_min) & (xyz[..., 1] <= y_max)
            & (above > min_height) & (above < max_height))
    diameter_min, diameter_max = settings['cup_diameter_m']

    def is_cup(row):
        width, depth, height = row['extent']
        return (row['voxels'] >= 240 and diameter_min < max(width, depth) < diameter_max
                and min(width, depth) > .65 * max(width, depth) and height > .024)

    label = 'cup between the hands' if handover else 'cup on the right'
    selected, cup = component_selection(xyz[mask], is_cup, label)
    pose = upright_pose(np.asarray(cup['center']), np.array([1., 0., 0.]), normal)
    name = 'handover_cup' if handover else 'right_cup'
    if on_selection is not None:
        pixels = np.zeros_like(mask)
        pixels[mask] = selected
        on_selection(pixels)
    quality = {name: cup, 'table_plane': plane}
    if on_surface:
        on_surface(xyz[mask][selected], pose[:3, 3], quality)
    return {name: pose, 'table': table}, quality
