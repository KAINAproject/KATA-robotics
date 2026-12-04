"""CupMovev3 scene anchors and the D435 update between the two pickups."""

import logging

import numpy as np

from kaina_policy.foreground_pointcloud import rigid_matrix
from tools.pointcloud_reference_baseline import dump, smoothstep
from .pick_place_phases import PHASES, SIDES, interpolate_pose
from .pick_place_vision import choose_component, tabletop_pixels, upright_pose
from .pinocchio_ik import ARM_INDICES, IKError


TASK = 'cupmovev3'
ANCHORS = ('right_cup', 'handover_cup', 'table')
LOG = logging.getLogger(__name__)


def record_cup_detection(output, frame, pose, *, handover=False):
    """Make the latest measured cup centre available to the read-only viewer."""
    try:
        dump(output / 'cup_detection.json', {
            'timestamp_ns': frame['timestamp_ns'],
            'sequence': frame['sequence'],
            'phase': 'handover' if handover else 'initial',
            'position_xyz_m': pose[:3, 3].tolist(),
        })
    except OSError:
        LOG.exception('Could not record cup detection for Foxglove')


def refresh_frame(phases, rejoin_frames, *, frame=None):
    ordered = [(side, stage) for side in SIDES for stage in PHASES]
    if [(phase.side, phase.stage) for phase in phases] != ordered:
        raise ValueError('CupMovev3 requires right pick and place followed by left pick and place')
    after_right_place = phases[1].hold_until + rejoin_frames + 6 if frame is None else frame
    if type(after_right_place) is not int or not phases[1].hold_until < after_right_place < phases[2].handoff:
        raise ValueError('CupMovev3 recording lacks time to observe the cup between hands')
    return after_right_place


def localize(frame, robot_from_d435, settings, *, handover=False):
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


def warp(poses, phases, recorded, current, first_observation, *, right_end=None):
    offsets = {name: rigid_matrix(current[name]) @ np.linalg.inv(rigid_matrix(recorded[name])) for name in ANCHORS}
    identity = np.eye(4)
    goals = poses.copy()
    for index, name in enumerate(('right_cup', 'handover_cup')):
        pick, place = phases[2*index:2*index+2]
        begin = 0 if index == 0 else first_observation
        finish = right_end if index == 0 and right_end is not None else len(poses) - 1
        landmarks = ((begin, identity), (pick.handoff, offsets[name]), (pick.hold_until, offsets[name]),
                     (place.handoff, offsets['table']), (place.hold_until, offsets['table']),
                     (finish, identity))
        for (start, before), (end, after) in zip(landmarks, landmarks[1:]):
            frames = slice(start, end+1)
            weight = smoothstep(np.linspace(0., 1., end-start+1))
            goals[frames, index] = interpolate_pose(before, after, weight) @ poses[frames, index]
    return goals, offsets


def update_left(solver, reference, commands, nominal, anchors, frame, measured):
    updated = {**anchors, 'handover_cup': measured}
    goals, offsets = warp(reference.poses, reference.phases, reference.anchors, updated, frame)
    new_goals = nominal.copy()
    new_goals[frame+1:, 1] = goals[frame+1:, 1]
    planned = commands.copy()
    left = ARM_INDICES[1]
    for index in range(frame+1, len(planned)):
        seed = reference.joints[index].copy()
        seed[left] += planned[index-1, left] - reference.joints[index-1, left]
        try:
            solved, _ = solver.solve(new_goals[index, 1], reference.joints[index], seed, 1)
        except IKError as error:
            raise IKError(f'CupMovev3 handover frame {index}: {error}') from error
        planned[index, left] = solved[left]
    return planned, new_goals, offsets['handover_cup']
