"""Pinocchio FK/Jacobian/IK with a public tabletop-frame EE contract."""
from pathlib import Path
import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear
from tools.reference_ee_kinematics import V4_URDF, model_contract, EE_LINKS
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES
from kaina_policy.foreground_pointcloud import rigid_matrix

ARM_INDICES = (np.arange(7), np.arange(19, 26))


class IKError(ValueError):
    def __init__(self, message, *, side=None, position_m=None, rotation_rad=None, tolerances=None):
        super().__init__(message)
        self.side = side
        self.position_m = position_m
        self.rotation_rad = rotation_rad
        self.tolerances = tolerances


class IKPathError(IKError):
    def __init__(self, failures):
        self.failures = failures
        frame, error = failures[0]
        super().__init__(f'frame {frame}: {error}')


class IKFrames:
    """During a check, probe the remaining waypoints from the teaching after a failed solve."""
    def __init__(self, solver):
        self.solver = solver
        self.failures = []
        self.report = getattr(solver, 'settings', {}).get('report_ik_failures')

    def solve(self, frame, goal, reference, seed, side, **options):
        try:
            return self.solver.solve(goal, reference, seed, side, **options)[0]
        except IKError as exc:
            self.failures.append((int(frame), exc))
            if not callable(self.report):
                raise IKPathError(self.failures) from exc
            return reference

    def finish(self, *, require_solution=False):
        if self.failures:
            if require_solution:
                raise IKPathError(self.failures)
            self.report(self.failures)


class TablePinocchioIK:
    """38 policy/command angles in, two EE poses in the table frame out.

    Continuous v4 joints use Pinocchio's (cos(theta), sin(theta)) storage.
    Signed policy -> native angles and signed Jacobian columns use the same
    Foxglove v4 contract as the corrected offline evaluation.
    """
    coordinate_frame = 'table_center_900x600_v1'

    def __init__(self, robot_from_table, settings=None, urdf=V4_URDF):
        self.robot_from_table = rigid_matrix(robot_from_table)
        self.table_from_robot = np.linalg.inv(self.robot_from_table)
        self.settings = dict(settings or {})
        self.command_limits = {}
        for name, bounds in self.settings.get('command_joint_limits_rad', {}).items():
            index = KAINA_COMMAND_NAMES.index(name)
            lo, hi = bounds
            if not -3.14 <= lo < hi <= 3.14 or not any(index in arm for arm in ARM_INDICES):
                raise ValueError('Invalid arm command range: ' + name)
            self.command_limits[index] = (lo, hi)
        self.model = pin.buildModelFromUrdf(str(Path(urdf)))
        self.data = self.model.createData()
        aliases, signs = model_contract()
        self.joints = []
        for name in KAINA_POLICY_JOINT_NAMES:
            joint_id = self.model.getJointId(aliases[name])
            if joint_id == 0 or joint_id >= self.model.njoints:
                raise ValueError('Missing native v4 joint: ' + aliases[name])
            joint = self.model.joints[joint_id]
            if joint.nv != 1 or joint.nq not in (1, 2):
                raise ValueError('Unsupported v4 joint storage')
            self.joints.append((joint.idx_q, joint.nq, joint.idx_v, signs.get(name, 1)))
        # Compile the policy-to-Pinocchio layout once for repeated FK evaluations.
        indices, sizes, _, self._signs = np.asarray(self.joints, dtype=int).T
        self._continuous = sizes == 2
        self._cos_indices = indices[self._continuous]
        self._sin_indices = self._cos_indices + 1
        self._angle_indices = indices[~self._continuous]
        self._neutral = pin.neutral(self.model)
        self.frames = [self.model.getFrameId(name) for name in EE_LINKS]
        if any(frame >= self.model.nframes for frame in self.frames):
            raise ValueError('Missing v4 palm frame')

    def native_configuration(self, command):
        values = np.asarray(command, float)
        if values.shape != (38,) or not np.isfinite(values).all():
            raise ValueError('Expected 38 finite policy-ordered command angles')
        q = self._neutral.copy()
        angles = values * self._signs
        continuous = angles[self._continuous]
        q[self._cos_indices] = np.cos(continuous)
        q[self._sin_indices] = np.sin(continuous)
        q[self._angle_indices] = angles[~self._continuous]
        return q

    def _update(self, command):
        q = self.native_configuration(command)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return q

    def forward(self, command):
        self._update(command)
        return np.stack([self.table_from_robot @ self.data.oMf[frame].homogeneous for frame in self.frames])

    def right_fingertips(self, command):
        """Distal surface centers of thumb, index and middle fingers, in the task frame."""
        self._update(command)
        # Link-local means of distinct collision-mesh vertices within 1 mm of
        # the maximum radius from each distal joint (KAINA_metal_v4).
        tips = (("R_thumb_1st_v5", (.001455, -.019930, .026066)),
                ("R_index_1st_v5", (.004031, .003078, .023601)),
                ("R_middle_1st_v5", (.004031, .007129, .022708)))
        return np.stack([(self.table_from_robot @ self.data.oMf[self.model.getFrameId(name)].homogeneous
                          @ np.r_[point, 1.])[:3] for name, point in tips])

    def right_index_ee_midpoint(self, command):
        tip = self.right_fingertips(command)[1]
        palm = self.table_from_robot @ self.data.oMf[self.frames[0]].homogeneous
        return (tip + palm[:3, 3]) * .5

    def right_grip_midpoint_offset(self):
        """Thumb-base and index-base joint origins, expressed in the right palm frame."""
        palm = self.forward(np.zeros(38))[0]
        names = ('R_hand_thumbbase_ver.6-v2_Revolute-11', 'R_index_base_v1_Revolute-15')
        origins = [self.data.oMf[self.model.getFrameId(name)].translation for name in names]
        point = self.table_from_robot @ np.r_[np.mean(origins, axis=0), 1.]
        return palm[:3, :3].T @ (point[:3] - palm[:3, 3])

    def jacobian(self, command, side):
        q = self._update(command)
        native = pin.computeFrameJacobian(self.model, self.data, q, self.frames[side], pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        columns = [self.joints[i][2] for i in ARM_INDICES[side]]
        signs = np.array([self.joints[i][3] for i in ARM_INDICES[side]])
        result = native[:, columns] * signs
        rotation = self.table_from_robot[:3, :3]
        return np.vstack((rotation @ result[:3], rotation @ result[3:]))

    @staticmethod
    def error(current, goal, rotation_weight=.1):
        return np.r_[goal[:3, 3]-current[:3, 3], rotation_weight * pin.log3(goal[:3, :3] @ current[:3, :3].T)]

    def solve(self, goal_table, reference, seed, side, *, hold_joint=None, position_tolerance_m=None, residual_tolerance_m=None, stalled_tolerance_m=None, rotation_weight=.1):
        cancelled = self.settings.get("check_cancelled")
        if callable(cancelled) and cancelled():
            raise InterruptedError("停止しました")
        goal = rigid_matrix(goal_table)
        command, reference = np.asarray(seed, float).copy(), np.asarray(reference, float)
        indices = ARM_INDICES[side]
        bounded_arm = any(i in self.command_limits for i in indices)
        correction = self.settings.get('max_joint_correction_rad', .6)
        lower, upper = np.array([self.command_limits.get(i, (-3.14, 3.14)) for i in indices]).T
        if correction is not None:
            lower = np.maximum(lower, reference[indices] - float(correction))
            upper = np.minimum(upper, reference[indices] + float(correction))
        if np.any(lower > upper):
            raise IKError('Empty arm command range at the reference posture')
        if hold_joint is not None:
            slot = indices.tolist().index(hold_joint)
            angle = command[hold_joint]
            if not lower[slot] <= angle <= upper[slot]:
                raise IKError('Requested angle exceeds the command range: ' + KAINA_COMMAND_NAMES[hold_joint])
            lower[slot] = upper[slot] = angle
            bounded_arm = True
        command[indices] = np.clip(command[indices], lower, upper)
        tolerance = float(self.settings.get('position_tolerance_m', .002))
        if position_tolerance_m is not None:
            if not np.isfinite(position_tolerance_m) or position_tolerance_m <= 0:
                raise ValueError('Expected a positive position tolerance')
            tolerance = min(tolerance, position_tolerance_m)
        # A phase limit also applies to approach-specific retries. Do not stop
        # iterating early just because a larger final residual is acceptable.
        limit = self.settings.get("position_limit_m")
        if limit is not None:
            tolerance = min(tolerance, limit)
            if residual_tolerance_m is not None:
                residual_tolerance_m = min(residual_tolerance_m, limit)
            elif position_tolerance_m is None:
                residual_tolerance_m = limit
            if stalled_tolerance_m is not None:
                stalled_tolerance_m = min(stalled_tolerance_m, limit)
        rotation_tolerance = float(self.settings.get('rotation_tolerance_rad', .035))
        weight = float(rotation_weight)
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Expected a positive rotation weight")
        for iteration in range(int(self.settings.get('max_iterations', 100))):
            pose = self.forward(command)[side]
            error = self.error(pose, goal, weight)
            if np.linalg.norm(error[:3]) <= tolerance and np.linalg.norm(error[3:])/weight <= rotation_tolerance:
                return command, {'position_error_m': float(np.linalg.norm(error[:3])),
                                 'rotation_error_rad': float(np.linalg.norm(error[3:])/weight), 'iterations': iteration}
            jacobian = self.jacobian(command, side)
            jacobian[3:] *= weight
            damping = 1e-7
            step = np.linalg.solve(jacobian.T @ jacobian + damping*np.eye(7),
                                   jacobian.T @ error - damping*(command[indices]-reference[indices]))
            if bounded_arm and (np.any(command[indices]+step < lower) or np.any(command[indices]+step > upper)):
                # Redistribute motion to the other joints when the unconstrained
                # Jacobian step would drive an actuator beyond its usable range.
                lhs = np.vstack([jacobian, np.sqrt(damping)*np.eye(7)])
                rhs = np.r_[error, np.sqrt(damping)*(reference[indices]-command[indices])]
                free = lower < upper
                step = np.zeros(len(indices))
                if np.any(free):
                    at = command[indices][free]
                    step[free] = lsq_linear(lhs[:, free], rhs, bounds=(lower[free]-at, upper[free]-at),
                                            method='bvls').x
            step *= min(1., .12/max(1e-12, np.max(np.abs(step))))
            accepted = False
            for scale in (1., .5, .25, .125, .0625):
                candidate = command.copy()
                candidate[indices] = np.clip(command[indices]+step*scale, lower, upper)
                if np.linalg.norm(self.error(self.forward(candidate)[side], goal, weight)) < np.linalg.norm(error)-1e-12:
                    command = candidate; accepted = True; break
            if not accepted:
                if stalled_tolerance_m is not None and np.linalg.norm(error[:3]) <= stalled_tolerance_m and np.linalg.norm(error[3:])/weight <= rotation_tolerance:
                    return command, dict(position_error_m=float(np.linalg.norm(error[:3])),
                                         rotation_error_rad=float(np.linalg.norm(error[3:])/weight),
                                         iterations=iteration+1, stalled=True)
                break
        error = self.error(self.forward(command)[side], goal, weight)
        position = float(np.linalg.norm(error[:3]))
        rotation = float(np.linalg.norm(error[3:])/weight)
        if residual_tolerance_m is not None and position <= residual_tolerance_m and rotation <= rotation_tolerance:
            return command, dict(position_error_m=position, rotation_error_rad=rotation, iterations=iteration+1)
        side_name = ('right', 'left')[side]
        raise IKError(f'{side_name} IK did not converge: {position*1000:.2f} mm, {rotation:.4f} rad',
                      side=side_name, position_m=position, rotation_rad=rotation,
                      tolerances=(max(tolerance, residual_tolerance_m or 0.), rotation_tolerance))

    def solve_trajectory(self, goals_table, reference, *, on_failure=None):
        goals, reference = np.asarray(goals_table, float), np.asarray(reference, float)
        if goals.shape != (len(reference), 2, 4, 4) or reference.shape[1:] != (38,):
            raise ValueError('Expected table-frame Nx2x4x4 goals and Nx38 reference')
        commands = reference.copy(); records = []
        for frame, goal_pair in enumerate(goals):
            for side in range(2):
                indices = ARM_INDICES[side]
                seed = commands[frame].copy()
                if frame:
                    seed[indices] += commands[frame-1, indices]-reference[frame-1, indices]
                try:
                    solved, info = self.solve(goal_pair[side], reference[frame], seed, side)
                except IKError as exc:
                    if on_failure is not None:
                        on_failure(frame, side, exc)
                        continue
                    raise IKError(f'frame {frame}: {exc}') from exc
                commands[frame, indices] = solved[indices]
                records.append({'frame': frame, 'side': ('right','left')[side], **info})
        # Fingers retain the recorded trajectory; this check catches slot mixing.
        fingers = list(range(7,19))+list(range(26,38))
        np.testing.assert_array_equal(commands[:, fingers], reference[:, fingers])
        return commands, records


def retime(commands, fps=10., rate=.5, speed=.3):
    q = np.asarray(commands, float)
    if q.ndim != 2 or q.shape[1] != 38 or len(q)<2 or not np.isfinite(q).all():
        raise ValueError('Expected finite Nx38 commands')
    if not (0 < rate <= 1 and speed > 0 and fps > 0):
        raise ValueError('Invalid replay timing')
    dt = np.maximum(1/(fps*rate), np.max(np.abs(np.diff(q,axis=0)),axis=1)/speed)
    return np.r_[0., np.cumsum(dt)]
