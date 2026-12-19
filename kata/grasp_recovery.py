"""Bound a single pre-grasp correction using the measured palm and the robot model."""
import numpy as np


def steady_offset(positions, goals):
    if len(positions) < 3:
        return False
    poses, targets = np.asarray(positions[-3:]), np.asarray(goals[-3:])
    residual = np.linalg.norm(targets[-1] - poses[-1])
    return (.002 < residual <= .010 and
            max(np.linalg.norm(poses - poses[-1], axis=1)) <= .001 and
            max(np.linalg.norm(targets - targets[-1], axis=1)) <= .001)


def micro_goal(current, measured, goal, arm, position):
    """Select a single joint increment, at most 0.5 degrees and 2 mm at the palm."""
    if not np.all(np.abs(current - measured) <= np.radians(.25)):
        raise ValueError("指令と実測が一致せず微調整を停止しました")
    xyz = position(measured)
    commanded_xyz = position(current)
    best = None
    best_distance = np.linalg.norm(goal - xyz)
    for joint in arm:
        for degrees in (-.5, -.25, .25, .5):
            trial = current.copy()
            trial[joint] += np.radians(degrees)
            end = position(trial)
            distance = np.linalg.norm(goal - end)
            if (np.linalg.norm(end - xyz) <= .002 and
                    np.linalg.norm(end - commanded_xyz) <= .002 and distance < best_distance):
                best, best_distance = trial, distance
    if best is None:
        raise ValueError("把持誤差を減らす微調整が見つかりません")
    return best
