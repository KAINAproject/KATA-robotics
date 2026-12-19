"""Collision-screened open hand entry for the v2.9 whisk only."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from policies.reference_replay.segments import smoothstep
from kata.detection import GraspNotConverged

# Whisk coordinates, mm. Bring the open web of the hand around the handle.
ENTRY = np.array([-118., -86., -4.])
GRIP = np.array([-98., -66., -16.])
MPA = .5


@lru_cache(maxsize=1)
def surfaces():
    with np.load(Path(__file__).resolve().parents[2]/"library/references/vs12/right-hand.npz") as data:
        return {key: data[key].astype(float) for key in data.files}


def clearance(solver, q, frame):
    """Minimum radial clearance of the sampled collision surfaces from the upright whisk."""
    solver.forward(q)
    origin = frame.origin
    gap = np.inf
    for name, points in surfaces().items():
        link = solver.data.oMf[solver.model.getFrameId(name)]
        local = (points @ link.rotation.T + link.translation - origin) @ frame.axes
        height = local[:, 2] + frame.height(origin)
        use = (height >= 0.) & (height <= .12)
        if use.any():
            radius = np.interp(height[use], [.05,.08,.1], [.011,.017,.024])
            gap = min(gap, float((np.linalg.norm(local[use,:2],axis=1)-radius).min()))
    return gap


def check(solver, q, frame, margin=0.):
    gap = clearance(solver, q, frame)
    if gap < margin:
        raise GraspNotConverged(f"茶筅と開いた右手の隙間が不足しています（推定 {gap*1000:.1f} mm）")
    return gap


def path_to_entry(solver, path, clock, frame, model):
    from .bowl_placement import limit_palm_clock
    rows = path.copy()
    poses = np.stack([solver.forward(q)[0] for q in path])
    local = (poses[:,:3,3]-frame.origin) @ frame.axes
    # Leave the taught path while the palm is still well outside the whisk.
    begin = int(np.argmax(local[:,2] < .060))
    if np.linalg.norm(local[-1] - GRIP*.001) > .12:
        raise GraspNotConverged("茶筅が教示の接近範囲外です")
    if not 1 <= begin < len(rows)-3 or local[begin,1] > -.145:
        raise GraspNotConverged("茶筅への側方接近に必要な開始姿勢を確認できません")
    target = frame.project(frame.root(ENTRY), .023)
    turn = Rotation.from_matrix(frame.axes @ model["pregrasp_rotation"] @ poses[begin,:3,:3].T).as_rotvec()
    phase = (clock-clock[begin])/(clock[-1]-clock[begin])
    rows[:,16] += smoothstep(np.clip((clock-clock[0])/(clock[begin]-clock[0]),0.,1.))*(MPA-rows[:,16])
    for i in range(begin+1,len(rows)):
        u = phase[i]
        goal = poses[begin].copy()
        goal[:3,:3] = Rotation.from_rotvec(turn*smoothstep(min(1.,u/.60))).as_matrix() @ goal[:3,:3]
        goal[:3,3] += smoothstep(u)*(target-goal[:3,3])
        seed = rows[i].copy()
        seed[:7] = rows[i-1,:7]
        rows[i,:7] = solver.solve(goal,seed,seed,0,position_tolerance_m=.00035)[0][:7]
    for i,q in enumerate(rows):
        frame.check(solver.forward(q)[0,:3,3])
        check(solver,q,frame,.005)
        if i:
            mid = (rows[i-1]+q)*.5
            frame.check(solver.forward(mid)[0,:3,3])
            check(solver,mid,frame,.005)
    return rows, limit_palm_clock(rows,clock,solver,0,.18,.8),target


def grip(frame, raw):
    local = (raw-frame.origin) @ frame.axes * 1000.
    target = np.clip(local, GRIP-[6.,5.,4.], GRIP+[1.,1.,4.])
    return frame.project(frame.root(target),.012)
