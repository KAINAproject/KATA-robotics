"""Clear the fixed front camera's view while holding both palms' orientation and finger angles."""
import numpy as np
from policies.reference_replay.pinocchio_ik import ARM_INDICES, IKError, TablePinocchioIK, retime
from policies.reference_replay.segments import smoothstep

from kata.commands import home_speed
from kata.detection import ObservationUnavailable
from kata.grasp_geometry import GraspConvergence, STARTUP_SEARCH_OFFSETS_M
from kata.modules import read, step_dir, write
from kata.motion_client import RemoteMotion
from . import preview
from .kettle_return import fresh_feedback, settle_settings


def view_path(solver, start, offset):
    # Lift before moving horizontally so a hand near a rim withdraws upwards first.
    dx, outward, dz = offset
    progress = smoothstep(np.linspace(0., 1., 11))
    lift = np.column_stack((np.zeros((len(progress), 2)), dz * progress))
    across = lift[-1] + progress[1:, None] * np.array([dx, outward, 0.])
    shifts = np.vstack((lift, across))
    path = np.tile(start, (len(shifts), 1))
    origins = solver.forward(start)
    moved = False
    for side, indices in enumerate(ARM_INDICES):
        direction = np.array([1., -1. if side == 0 else 1., 1.])
        # A hand close to its reach limit may only be able to clear part of the view.
        for scale in (1., .5):
            seed = start
            arm = []
            try:
                for shift in shifts[1:]:
                    goal = origins[side].copy()
                    goal[:3, 3] += scale * direction * shift
                    seed, _ = solver.solve(goal, start, seed, side)
                    arm.append(seed[indices])
            except IKError:
                continue
            path[1:, indices] = arm
            moved = True
            break
    if not moved:
        raise ObservationUnavailable("開始時の道具探索で手先を退避できる姿勢がありません")
    return path


def search_path(config, start, view):
    settings = config["ik"]
    solver = TablePinocchioIK(np.eye(4), dict(settings, max_joint_correction_rad=min(
        .65, settings.get("max_joint_correction_rad") or .65)))
    path = view_path(solver, start, STARTUP_SEARCH_OFFSETS_M[view-1])
    speed = min(.45, home_speed(config["execution"]) or .45)
    return solver, path, retime(path, fps=12., rate=1., speed=speed)


def clear_startup_view(job, config, stop):
    view = job["args"]["view"]
    if job["mode"] != "live" or type(view) is not int or not 1 <= view <= len(STARTUP_SEARCH_OFFSETS_M):
        raise ValueError("開始時の道具探索の退避姿勢が無効です")
    directory = step_dir(job)
    if view == 1:
        job.ask("open-motion")  # Live Robot I/O starts by holding actual joint feedback.
    motion = RemoteMotion(job, stop)
    measured, _ = motion.feedback_sample()
    start = measured if view == 1 else np.array(read(directory / f"startup-view-{view-1}.json")["command"])
    solver, path, times = search_path(config, start, view)
    motion.segment(f"startup-view-{view}", path, times)

    before = solver.forward(measured)[:, :3, 3]
    targets = solver.forward(path[-1])[:, :3, 3]
    gates = [GraspConvergence(config["grasp_control"], goal, config["execution"]["command_hz"]) for goal in targets]
    for joints, stamp in fresh_feedback(motion, settle_settings(motion, config["execution"])):
        poses = solver.forward(joints)
        palms = poses[:, :3, 3]
        checks = [gate.update(stamp, pose[:3, 3], rotation=pose[:3, :3]) for gate, pose in zip(gates, poses)]
        if all(check["converged"] for check in checks):
            preview.residual_warning(motion, stamp, "道具探索の退避",
                ("最大位置差", max(c["distance_m"] for c in checks)*1000, gates[0].radius*1000, "mm"))
            result = dict(observed_ns=stamp, sent_ns=motion.last_receipt["sent_ns"], palm_xyz_m=palms.tolist(),
                          before_xyz_m=before.tolist())
            write(directory / f"startup-view-{view}.json", dict(result, command=motion.last_receipt["command"]))
            return result
    raise ObservationUnavailable("開始時の道具探索で退避後の手先の静止を実測で確認できませんでした")
