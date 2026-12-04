"""Locate the v2.3 toys and basket from one color-aligned D435 RGB-D frame."""

import cv2
import numpy as np

from kaina_policy.foreground_pointcloud import depth_rays, rigid_matrix
from kaina_policy.integrations.table_geometry import plane_fit
from scipy import ndimage


from kata.detection import NoTarget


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


def choose_component(points, predicate, name, *, cap_mask=None):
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
    return points[labels == best['label']], best


def upright_pose(center, x_axis, normal):
    x_axis = x_axis - (x_axis @ normal) * normal
    x_axis /= np.linalg.norm(x_axis)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x_axis, np.cross(normal, x_axis), normal))
    pose[:3, 3] = center
    return pose


def tabletop_pixels(frame, robot_from_d435, settings):
    robot_from_d435 = rigid_matrix(robot_from_d435)
    width, height = int(frame['width']), int(frame['height'])
    depth = np.ndarray((height, width), dtype='<u2', buffer=frame['depth_z16'],
                       strides=(frame['depth_stride'], 2))[::2, ::2]
    rgb = cv2.imdecode(np.frombuffer(frame['color'], np.uint8), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape[:2] != (height, width):
        raise ValueError('D435: RGB and aligned depth dimensions differ')
    hsv = cv2.cvtColor(rgb[::2, ::2], cv2.COLOR_BGR2HSV)
    optical_z = depth.astype(np.float32) * frame['depth_scale']
    optical = depth_rays(frame['calibration']) * optical_z[..., None]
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


def localize_cup(frame, robot_from_d435, settings, *, handover=False):
    xyz, hsv, workspace, above, plane = tabletop_pixels(frame, robot_from_d435, settings)
    normal = np.asarray(plane['normal'])
    x, y = settings['table_anchor_xy_m']
    z = -(normal[0] * x + normal[1] * y + plane['plane_offset']) / normal[2]
    table = upright_pose(np.array([x, y, z]), np.array([1., 0., 0.]), normal)
    region = 'handover_object_y_m' if handover else 'right_object_y_m'
    y_min, y_max = settings[region]
    min_height, max_height = settings['cup_height_m']
    mask = (workspace & (xyz[..., 1] >= y_min) & (xyz[..., 1] <= y_max)
            & (above > min_height) & (above < max_height) & (hsv[..., 2] < 110))
    diameter_min, diameter_max = settings['cup_diameter_m']

    def is_cup(row):
        width, depth, height = row['extent']
        return (row['voxels'] >= 240 and diameter_min < max(width, depth) < diameter_max
                and min(width, depth) > .65 * max(width, depth) and height > .024)

    label = 'cup between the hands' if handover else 'cup on the right'
    _, cup = choose_component(xyz[mask], is_cup, label)
    pose = upright_pose(np.asarray(cup['center']), np.array([1., 0., 0.]), normal)
    name = 'handover_cup' if handover else 'right_cup'
    return {name: pose, 'table': table}, {name: cup, 'table_plane': plane}
