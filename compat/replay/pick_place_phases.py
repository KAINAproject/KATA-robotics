"""Finger-action landmarks and palm-local SE(3) conventions for Pick&Place."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from kaina_policy.foreground_pointcloud import rigid_matrix


SIDES = ('right', 'left')
PHASES = ('pick', 'place')
FPS = 10
OBS_STEPS = 2
ACTION_STEPS = 6
HORIZON = 8
ACTION_NAMES = ('dx_m', 'dy_m', 'dz_m', 'drot_x_rad', 'drot_y_rad', 'drot_z_rad')
REFINEMENT_SCHEMA = 'kaina-pick-place-wrist-refinement-v1'
FINGER_COLUMNS = (9, 11, 13, 17, 28, 30, 32, 36)
FINGER_JOINTS = np.r_[7:19, 26:38]


@dataclass(frozen=True)
class Phase:
    side: str
    stage: str
    handoff: int
    commit: int
    peak: int
    hold_until: int


def find_phases(commands, *, pick_start_frames=None):
    """Locate pre-close and pre-open segments from the recorded finger commands."""
    commands = np.asarray(commands, dtype=float)
    if (commands.ndim != 2 or commands.shape[1] != 38 or len(commands) < 30
            or not np.isfinite(commands).all()):
        raise ValueError('Phase extraction requires a finite canonical 10 Hz joint trajectory')
    flexion = commands[:, FINGER_COLUMNS].reshape(-1, 2, 4).mean(axis=2)
    smooth = gaussian_filter1d(flexion, 1.1, axis=0)
    change = smooth[4:] - smooth[:-4]
    phases = []
    pick_start_frames = pick_start_frames or {}
    if not pick_start_frames.keys() <= set(SIDES):
        raise ValueError('Reference pick windows must identify a hand')
    for side, signal in zip(SIDES, change.T):
        first_peak = pick_start_frames.get(side, 2)
        if type(first_peak) is not int or not 2 <= first_peak < len(signal) + 2:
            raise ValueError(f'{side}: invalid first eligible finger-close frame')
        first = first_peak - 2
        close = first + int(np.argmax(signal[first:]))
        release_after = close + ACTION_STEPS + 9
        if release_after >= len(signal):
            raise ValueError(f'{side}: no recorded release after closure')
        opening = int(np.argmin(signal[release_after:])) + release_after
        for stage, index, strength in zip(PHASES, (close, opening), (signal[close], -signal[opening])):
            peak = index + 2
            commit = peak - 3
            handoff = commit - ACTION_STEPS
            hold_until = peak + 5
            if strength < .15 or handoff < OBS_STEPS or hold_until >= len(commands) - 1:
                raise ValueError(f'{side} {stage}: no complete finger transition in the recording')
            phases.append(Phase(side, stage, handoff, commit, peak, hold_until))
    return sorted(phases, key=lambda phase: phase.handoff)


def condition_index(side, stage):
    return SIDES.index(side) * len(PHASES) + PHASES.index(stage)


def local_actions(anchor, goals):
    anchor_from_goal = np.linalg.inv(rigid_matrix(anchor)) @ goals
    rotvec = Rotation.from_matrix(anchor_from_goal[..., :3, :3]).as_rotvec()
    return np.concatenate([anchor_from_goal[..., :3, 3], rotvec], axis=-1)


def palm_goals(anchor, actions):
    actions = np.asarray(actions, dtype=float)
    if actions.shape != (ACTION_STEPS, len(ACTION_NAMES)) or not np.isfinite(actions).all():
        raise ValueError('Expected six finite palm-local XYZ/rotvec targets')
    delta = np.broadcast_to(np.eye(4), (len(actions), 4, 4)).copy()
    delta[:, :3, 3] = actions[:, :3]
    delta[:, :3, :3] = Rotation.from_rotvec(actions[:, 3:]).as_matrix()
    return rigid_matrix(anchor) @ delta


def interpolate_pose(start, end, fraction):
    """Interpolate translation and follow the shortest rotation on SO(3)."""
    fraction = np.asarray(fraction, dtype=float)[..., None]
    rotation = Rotation.from_matrix(start[:3, :3].T @ end[:3, :3]).as_rotvec()
    result = np.broadcast_to(np.eye(4), (*fraction.shape[:-1], 4, 4)).copy()
    result[..., :3, :3] = start[:3, :3] @ Rotation.from_rotvec(fraction * rotation).as_matrix()
    result[..., :3, 3] = start[:3, 3] + fraction * (end[:3, 3] - start[:3, 3])
    return result
