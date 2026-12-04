"""Pinocchio FK/Jacobian/IK with a public tabletop-frame EE contract."""
from pathlib import Path
import numpy as np
import pinocchio as pin
from tools.reference_ee_kinematics import V4_URDF, model_contract, EE_LINKS
from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES
from kaina_policy.foreground_pointcloud import rigid_matrix

ARM_INDICES = (np.arange(7), np.arange(19, 26))


class IKError(ValueError):
    pass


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
        self.frames = [self.model.getFrameId(name) for name in EE_LINKS]
        if any(frame >= self.model.nframes for frame in self.frames):
            raise ValueError('Missing v4 palm frame')

    def native_configuration(self, command):
        values = np.asarray(command, float)
        if values.shape != (38,) or not np.isfinite(values).all():
            raise ValueError('Expected 38 finite policy-ordered command angles')
        q = pin.neutral(self.model)
        for value, (index, count, _, sign) in zip(values, self.joints):
            angle = value * sign
            q[index:index+count] = [np.cos(angle), np.sin(angle)] if count == 2 else [angle]
        return q

    def _update(self, command):
        q = self.native_configuration(command)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return q

    def forward(self, command):
        self._update(command)
        return np.stack([self.table_from_robot @ self.data.oMf[frame].homogeneous for frame in self.frames])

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

    def solve(self, goal_table, reference, seed, side):
        goal = rigid_matrix(goal_table)
        command, reference = np.asarray(seed, float).copy(), np.asarray(reference, float)
        indices = ARM_INDICES[side]
        correction = self.settings.get('max_joint_correction_rad', .6)
        lower = np.full(len(indices), -3.14)
        upper = np.full(len(indices), 3.14)
        if correction is not None:
            lower = np.maximum(lower, reference[indices] - float(correction))
            upper = np.minimum(upper, reference[indices] + float(correction))
        command[indices] = np.clip(command[indices], lower, upper)
        tolerance = float(self.settings.get('position_tolerance_m', .002))
        rotation_tolerance = float(self.settings.get('rotation_tolerance_rad', .035))
        weight = .1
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
            step *= min(1., .12/max(1e-12, np.max(np.abs(step))))
            accepted = False
            for scale in (1., .5, .25, .125, .0625):
                candidate = command.copy()
                candidate[indices] = np.clip(command[indices]+step*scale, lower, upper)
                if np.linalg.norm(self.error(self.forward(candidate)[side], goal, weight)) < np.linalg.norm(error)-1e-12:
                    command = candidate; accepted = True; break
            if not accepted:
                break
        raise IKError(f'{("right","left")[side]} IK did not converge: '
                      f'{np.linalg.norm(error[:3])*1000:.2f} mm, {np.linalg.norm(error[3:])/weight:.4f} rad')

    def solve_trajectory(self, goals_table, reference):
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
