"""Translation-priority IK for the last centimetres. Offline experiments only."""

import numpy as np
from scipy.spatial.transform import Rotation


def solve_step(solver, q, hand, xyz, nominal, max_angle, normal, floor, offset):
    arm = slice(19, 26) if hand else slice(0, 7)
    initial = solver.forward(q)[hand]
    x = initial[:3, 3]
    h = x @ normal + offset
    lo = min(h, floor) if floor is not None else None
    # Differential IK with a trust region on all seven joints and a soft rotational task.
    J = solver.jacobian(q, hand)
    rot = Rotation.from_matrix(nominal @ initial[:3, :3].T).as_rotvec()
    candidates = []
    for penalty in (0.12, 0.035, 0.008, 0.001):
        Jw = J.copy()
        Jw[3:] *= penalty
        b = np.r_[xyz - x, penalty * rot]
        for reg in (0.006, 0.025):
            dq = np.linalg.solve(Jw.T @ Jw + reg**2 * np.eye(7), Jw.T @ b)
            dq *= min(1.0, 0.045 / max(abs(dq).max(), 1e-10))
            for k in (1.0, 0.5, 0.25):
                trial = q.copy()
                trial[arm] += k * dq
                if abs(trial[arm]).max() > 3.14:
                    continue
                pose = solver.forward(trial)[hand]
                delta = pose[:3, 3] - x
                ang = Rotation.from_matrix(nominal @ pose[:3, :3].T).magnitude()
                if ang > max_angle or np.linalg.norm(delta) > 0.00255:
                    continue
                if lo is not None and pose[:3, 3] @ normal + offset < lo - 1e-6:
                    continue
                loss = np.linalg.norm(pose[:3, 3] - xyz) ** 2 + (0.009 * ang) ** 2
                candidates.append((loss, trial))
    for _, trial in sorted(candidates, key=lambda a: a[0]):
        samples = np.array(
            [solver.forward(q + j * (trial - q) / 5)[hand, :3, 3] for j in range(1, 6)]
        )
        if lo is not None and (samples @ normal + offset).min() < lo - 1e-6:
            continue
        if np.max(np.linalg.norm(samples - x, axis=1)) <= 0.00255:
            return trial
    return None
