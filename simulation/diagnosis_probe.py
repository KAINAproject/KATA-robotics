"""Read a stopped trial and compare actual arm motions in the same MuJoCo scene."""
import base64
import json
from pathlib import Path

import av
import cv2
import mujoco
import numpy as np
import torch

from kata import taught
from kata.grasp_geometry import grasp_window
from kata.motion_diagnosis import MOVES, axis_index, joint_evidence
from kata.trajectory.grasp_path import grasp_waypoint
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from .policy import WristMasks
from .rollout import Physics, correction_commands
from .scene import LIBRARY, build
from .trials import gpu_slot
from .wrist_camera import adjusted_mount, WristCamera


def evidence_images(run, rows, indices):
    panels = []
    with av.open(str(run / "rollout.mp4")) as movie:
        for i, frame in enumerate(movie.decode(video=0)):
            if i in indices:
                image = cv2.resize(frame.to_ndarray(format="bgr24"), (640,320))
                cv2.putText(image, f'{rows[i]["time_s"]:.2f}s', (9,45), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (255,255,255), 2, cv2.LINE_AA)
                panels.append(image)
            if i >= indices[-1]:
                break
    if len(panels) != len(indices):
        raise ValueError("元の動画と関節のフレームが一致しません")
    ok, jpg = cv2.imencode(".jpg", np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise ValueError("動画から診断画像を読めません")
    return base64.b64encode(jpg).decode()


def legacy_pose(sim, side, rows, commands, spec, config, solver):
    # Play the saved commands or saved first DP predictions. Check against the original palm at every timestamp.
    first = spec["start_frame"]
    start = max(0, first-24)
    offset = None
    tick = 0
    for i, row in enumerate(rows):
        if abs(sim.data.time-row["time_s"]) > .001 or np.linalg.norm(sim.palm(side)[:3,3]-row["palm_xyz_m"]) > .0001:
            raise ValueError("保存された掌の位置または時刻と再現姿勢が一致しません")
        row.update(measured=sim.joints().tolist(), command=sim.command.tolist())
        if i+1 == len(rows) or rows[i+1]["time_s"] == row["time_s"]:
            continue
        if row["phase"] == "REFERENCE":
            command = commands[min(first, start+i+1)]
        elif row["phase"] == "TARGET NOT DETECTED":
            if offset is None:
                offset = solver.forward(sim.command)[side] @ np.linalg.inv(sim.palm(side))
            command = sim.command
        elif row["phase"] == "AI REFINEMENT":
            if offset is None:
                offset = solver.forward(sim.command)[side] @ np.linalg.inv(sim.palm(side))
            reference = commands[min(first+tick+1, spec["preclosure_frame"])]
            command, _ = grasp_waypoint(solver, reference, sim.command, side, sim.palm(side),
                np.asarray(row["prediction_local"]), cup=config["cup_pick"] if spec["policy"]=="cup_path" else None,
                entry_offset=offset, tick=tick)
            tick += 1
        else:
            raise ValueError("この古い試行の関節角は復元できません")
        sim.advance(command, side)


def measure(run):
    summary = json.loads((run/"summary.json").read_bytes())
    rows = [json.loads(line) for line in (run/"steps.jsonl").read_text().splitlines()]
    policy = [i for i,r in enumerate(rows) if r["phase"] != "REFERENCE"]
    entry = policy[0] if policy else 0
    indices = sorted({max(0, entry-5), entry, max(entry, len(rows)-4), len(rows)-1})
    result = dict(image=evidence_images(run, rows, indices), frames=[rows[i]["time_s"] for i in indices],
                  available=False, candidates=[])
    config = json.loads((LIBRARY/"profiles/sadocomplete.json").read_bytes())
    target, hand = summary["target"], summary["side"]
    side = ("right","left").index(hand)
    spec = grasp_window(config, target)
    mounts = json.loads(Path(__file__).with_name("wrist_mounts.json").read_bytes())
    mounts[hand] = adjusted_mount(mounts[hand], summary.get("view_rotation_deg", [0,0,0]))
    if (summary["model_sha256"] != spec["checkpoint_sha256"] or mounts[hand]["quat_wxyz"] != summary["wrist_mount"]["quat_wxyz"]
            or mounts[hand]["pos"] != summary["wrist_mount"]["pos"]):
        return dict(result, note="現在のモデルまたはカメラ取付と元の記録が異なります。")
    start = summary["reference_start_frame"]
    # Older rollouts used the unmodified ceremony teaching.
    if summary.get("kettle_arm_reference"):
        config["grasps"]["kettle"]["arm_reference"] = summary["kettle_arm_reference"]
        commands = taught.trajectory(config)["commands"]
    else:
        commands = taught.asset(config, "trajectory.npz")["commands"]
    model, _ = build(config, start, target, np.array([*summary["offset_xy_m"],0.]), mounts)
    sim = Physics(model, commands[start])
    state = mujoco.mjtState.mjSTATE_INTEGRATION
    if (run/"stopped-physics.npz").is_file():
        with np.load(run/"stopped-physics.npz", allow_pickle=False) as saved:
            mujoco.mj_setState(model,sim.data,saved["state"],state)
            sim.command = saved["command"].copy()
        mujoco.mj_forward(model, sim.data)
        source = "試行に保存した関節実測・指令"
    else:
        try:
            legacy_pose(sim, side, rows, commands, spec, config, TablePinocchioIK(np.eye(4),config["ik"]))
        except ValueError as exc:
            return dict(result, note=str(exc))
        source = "旧試行を同条件で再現し、各時刻の保存済み掌位置を0.1 mm以内で照合した関節角"
    if abs(sim.data.time-rows[-1]["time_s"]) > .001 or np.max(np.abs(sim.joints()-rows[-1]["measured"])) > 1e-5:
        return dict(result,note="停止姿勢と関節時系列が一致しません。")
    comparisons = []
    for a,b in ((max(0,entry-5),entry),(max(entry,len(rows)-6),len(rows)-1)):
        comparisons.append(joint_evidence(rows[a:b+1],hand))
    axis = range(19*side,19*side+7)
    result.update(joint_source=source, joint_windows=comparisons, arm_joints=comparisons[-1]["joints"],
                  frame_angles=[dict(time_s=rows[i]["time_s"], phase=rows[i]["phase"],
                     measured_deg=[round(float(np.degrees(rows[i]["measured"][j])),2) for j in axis],
                     command_deg=[round(float(np.degrees(rows[i]["command"][j])),2) for j in axis]) for i in indices])
    wrist = WristCamera(model, hand)
    try:
        if wrist.metadata["calibration_sha256"] != summary["wrist_camera"]["calibration_sha256"]:
            return dict(result,note="手首カメラの内部校正が異なります。")
        recognize = WristMasks(config,target)
        def observe():
            _, rgb, _ = wrist.capture(sim.data)
            return dict(rgb_mask_px=int(recognize(rgb).sum()), grasp_distance_mm=round(
                float(np.linalg.norm(sim.palm(side)[:3,3]-spec["grasp_xyz_m"]))*1000, 1))
        result["before"] = observe()
        snapshot = np.empty(mujoco.mj_stateSize(model,state))
        mujoco.mj_getState(model,sim.data,snapshot,state)
        initial = sim.command.copy()
        for move in MOVES:
            mujoco.mj_setState(model,sim.data,snapshot,state)
            mujoco.mj_forward(model,sim.data)
            sim.command = initial.copy()
            index, _ = axis_index(hand, move)
            measured = sim.joints()[index]
            try:
                targets = correction_commands(sim,side,move)
            except ValueError:
                continue
            for command in targets:
                sim.advance(command,side)
            result["candidates"].append(dict(id=move, measured_delta_deg=round(float(np.degrees(
                sim.joints()[index]-measured)),2), **observe()))
    finally:
        wrist.close()
    return dict(result,available=True)


if __name__ == "__main__":
    import sys
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with gpu_slot(Path("/kata-gpu-slot")):
        result = measure(Path(sys.argv[1]))
    print("KATA_MOTION="+json.dumps(result, allow_nan=False),flush=True)
