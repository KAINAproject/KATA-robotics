"""Run one taught approach and its closed-loop grasp policy in MuJoCo."""

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re

import cv2
import mujoco
import numpy as np
import torch

from kata import taught
from kata.motion_diagnosis import MOVES, axis_index, destination
from kata.grasp_geometry import GraspConvergence, grasp_window
from kata.trajectory.grasp_path import grasp_waypoint, root_path
from kata.trajectory.taught_replay import rejoin_section
from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES
from policies.reference_replay.pinocchio_ik import IKError, TablePinocchioIK
from tools.reference_ee_kinematics import EE_LINKS, model_contract

from .camera_comparison import save_comparison
from .policy import InvalidPrediction, Policy
from .scene import LIBRARY, TOOLS, build
from .video import Movie, Views
from .wrist_camera import adjusted_mount
from .trials import DIAGNOSABLE, gpu_slot, write_json


class Physics:
    def __init__(self, model, start):
        self.model = model
        self.data = mujoco.MjData(model)
        aliases, signs = model_contract()
        names = [aliases[n] for n in KAINA_POLICY_JOINT_NAMES]
        self.signs = np.array([signs.get(n, 1) for n in KAINA_POLICY_JOINT_NAMES])
        self.qpos = np.array([model.joint(n).qposadr.item() for n in names])
        self.actuators = [model.actuator(n).id for n in names]
        self.data.qpos[self.qpos] = self.signs * start
        self.data.ctrl[self.actuators] = self.signs * start
        self.command = start.copy()
        mujoco.mj_forward(model, self.data)

    def joints(self):
        return self.data.qpos[self.qpos] * self.signs

    def palm(self, side):
        body = self.data.body(EE_LINKS[side])
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = body.xmat.reshape(3, 3), body.xpos
        return pose

    def advance(self, target, side):
        # Five 50 Hz commands per 100 ms policy period, each with ten 2 ms physics steps.
        start = self.command
        samples = []
        for n in range(1, 6):
            self.data.ctrl[self.actuators] = self.signs * (start + (target - start) * n / 5)
            mujoco.mj_step(self.model, self.data, nstep=10)
            mujoco.mj_forward(self.model, self.data)
            samples.append((self.stamp(), self.palm(side).copy()))
        self.command = target.copy()
        return samples

    def stamp(self):
        return round(self.data.time * 1e9)

    def contacts(self, target, side):
        body = self.model.body(target).id
        palm = self.model.body(EE_LINKS[side]).id
        count = 0
        for contact in self.data.contact:
            bodies = self.model.geom_bodyid[contact.geom]
            if body not in bodies:
                continue
            other = int(bodies[1] if bodies[0] == body else bodies[0])
            while other and other != palm:
                other = int(self.model.body_parentid[other])
            count += int(other == palm)
        return count


def correction_commands(sim, side, move):
    hand = ("right", "left")[side]
    index, _ = axis_index(hand, move)
    goal = sim.command.copy()
    goal[index] = destination(sim.joints().tolist(), hand, move)[index]
    joint = sim.model.actuator_trnid[sim.actuators[index], 0]
    value = goal[index] * sim.signs[index]
    if sim.model.jnt_limited[joint] and not sim.model.jnt_range[joint, 0] <= value <= sim.model.jnt_range[joint, 1]:
        raise ValueError("修正先がロボットモデルの関節可動域を外れます")
    return np.linspace(sim.command.copy(), goal, 7)[1:]


def rollout(args):
    config = json.loads((LIBRARY / "profiles/sadocomplete.json").read_text())
    spec = grasp_window(config, args.target)
    commands = taught.trajectory(config)["commands"]
    first = spec["start_frame"]
    start = max(0, first - 24)
    side = ("right", "left").index(spec["side"])
    ident = TOOLS[args.target]
    wrist = json.loads(Path(__file__).with_name("wrist_mounts.json").read_text())
    wrist[spec["side"]] = adjusted_mount(wrist[spec["side"]], args.view_rotation_deg)
    model, scene = build(config, start, args.target, np.array([args.dx, args.dy, 0.0]), wrist)
    sim = Physics(model, commands[start])
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    for h in (0, 1):
        np.testing.assert_allclose(sim.palm(h), solver.forward(sim.joints())[h], atol=2e-5)
    policy = Policy(config, args.target, args.mask)
    output = Path("/output") / (
        (args.operator_time or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"))
        + "-" + args.target + "-" + args.mask
    )
    output.mkdir(parents=True, exist_ok=bool(args.operator_time))
    print("Simulation output:", output, flush=True)
    views = Views(model, sim.data, ident, spec["side"])
    movie = Movie(output / "rollout.mp4", config["reference"]["fps"])
    gate = GraspConvergence(config["grasp_control"], spec["grasp_xyz_m"], config["reference"]["fps"])
    pair = deque(maxlen=2)
    log = []
    inputs = []
    misses = predictions = touched_frames = 0
    started_z = float(sim.data.body(ident).xpos[2])
    peak_z = started_z
    status = "step_limit"
    last_image = None
    entry_distance = None

    def stop_requested():
        return args.operator_time and (output / "stop.request").exists()

    def capture(phase, path=None, mask=None, rgb=None):
        nonlocal last_image, peak_z, touched_frames
        palm = sim.palm(side)
        xyz = sim.data.body(ident).xpos.copy()
        contacts = sim.contacts(ident, side)
        touched_frames += int(contacts > 0)
        peak_z = max(peak_z, float(xyz[2]))
        distance = float(np.linalg.norm(palm[:3, 3] - spec["grasp_xyz_m"]))
        if rgb is None:
            rgb, _ = views.wrist_images(False)
        info = [
            phase,
            f"Time   {sim.data.time:.1f} s",
            f"Taught grasp   {distance*1000:.1f} mm",
            f"Predictions   {predictions}",
            f"Mask   {args.mask}",
            f"Object contacts   {contacts}",
        ]
        last_image = views.draw(palm[:3, 3], path, rgb, mask, args.target.upper(), info)
        movie.frame(last_image)
        if not log:
            cv2.imwrite(str(output / "scene.jpg"), cv2.cvtColor(last_image, cv2.COLOR_RGB2BGR))
        entry = dict(
            time_s=round(sim.data.time, 5),
            phase=phase, command=sim.command.tolist(), measured=sim.joints().tolist(),
            palm_xyz_m=palm[:3, 3].tolist(),
            object_xyz_m=xyz.tolist(),
            object_quat_wxyz=sim.data.body(ident).xquat.tolist(),
            distance_to_taught_grasp_m=distance,
            hand_object_contacts=contacts,
        )
        if args.operator_time:
            pending = output / "live.tmp.jpg"
            if not cv2.imwrite(str(pending), cv2.cvtColor(last_image, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 82]):
                raise OSError("Could not write the live frame")
            pending.replace(output / "live.jpg")
            write_json(output / "progress.json", dict(frame=len(log) + 1, phase=phase,
                       sim_seconds=entry["time_s"], predictions=predictions))
        log.append(entry)
        return entry

    def observe():
        rgb, visible = views.wrist_images(True)
        mask = policy.mask(rgb) if args.mask == "rgb" else visible
        pose = sim.palm(side)
        pair.append((sim.stamp(), mask, pose))
        union = np.count_nonzero(mask | visible)
        diagnostics = {"visible_pixels": int(visible.sum()), "mask_pixels": int(mask.sum())}
        if args.mask == "rgb" and union:
            diagnostics["mask_iou"] = float(np.count_nonzero(mask & visible) / union)
        return rgb, mask, diagnostics

    try:
        comparison = save_comparison(output, config, spec, model, sim, views.wrist)
        for frame in range(start, first):
            if stop_requested():
                break
            if frame == first - 1:
                rgb, mask, _ = observe()
                capture("REFERENCE", mask=mask, rgb=rgb)
            else:
                capture("REFERENCE")
            sim.advance(commands[frame + 1], side)
        # A recording that starts inside the entry radius still needs two real simulated observations.
        if not pair and not stop_requested():
            observe()
            sim.advance(sim.command, side)
        entry_offset = solver.forward(sim.command)[side] @ np.linalg.inv(sim.palm(side))
        corrections = iter(args.corrections)
        pending_move = next(corrections, None)
        tick = round_predictions = 0
        while tick < args.steps or (pending_move and abs(sim.data.time-pending_move["at_s"]) < .001):
            if stop_requested():
                break
            if pending_move and sim.data.time + .001 >= pending_move["at_s"]:
                if abs(sim.data.time-pending_move["at_s"]) > .001:
                    raise ValueError("元の試行と修正動作の時刻が一致しません")
                pair.clear()
                for command in correction_commands(sim, side, pending_move["move"]):
                    rgb, mask, diag = observe()
                    capture("ROBOT CORRECTION", rgb=rgb, mask=mask).update(diag)
                    sim.advance(command, side)
                gate = GraspConvergence(config["grasp_control"], spec["grasp_xyz_m"], config["reference"]["fps"])
                entry_offset = solver.forward(sim.command)[side] @ np.linalg.inv(sim.palm(side))
                tick = misses = round_predictions = 0
                pending_move = next(corrections, None)
            if entry_distance is None:
                entry_distance = float(np.linalg.norm(sim.palm(side)[:3, 3] - spec["grasp_xyz_m"]))
            tick += 1
            rgb, mask, diagnostics = observe()
            if not mask.any():
                misses += 1
                row = capture("TARGET NOT DETECTED", mask=mask, rgb=rgb)
                row.update(diagnostics, attempt=misses)
                if misses >= config["detection_attempts"]:
                    status = "target_not_detected"
                    break
                sim.advance(sim.command, side)
                continue
            misses = 0
            try:
                predicted = policy.predict(pair)
            except InvalidPrediction as exc:
                row = capture("INVALID PREDICTION", mask=mask, rgb=rgb)
                row["error"] = str(exc)
                status = "invalid_prediction"
                break
            inputs.append(
                (
                    np.array([r[0] for r in pair]),
                    np.packbits([r[1] for r in pair], axis=-1),
                    np.stack([r[2] for r in pair]),
                    predicted.copy(),
                )
            )
            predictions += 1
            round_predictions += 1
            goals = root_path(pair[-1][2], predicted)
            pose = sim.palm(side)
            check = gate.update(sim.stamp(), pose[:3, 3], predicted[0], rotation=pose[:3, :3])
            row = capture("AI REFINEMENT", path=goals[:, :3, 3], mask=mask, rgb=rgb)
            row.update(
                prediction_local=predicted.tolist(),
                prediction_xyz_m=goals[:, :3, 3].tolist(),
                **diagnostics,
                convergence=check,
                observation_ns=[r[0] for r in pair],
            )
            if predictions == 1:
                cv2.imwrite(str(output / "prediction.jpg"), cv2.cvtColor(last_image, cv2.COLOR_RGB2BGR))
            if check["converged"]:
                check["warning"] = check["distance_m"] > gate.radius or check["translation_m"] > gate.translation
                if check["warning"]:
                    logging.warning("掌の静止を確認。教示との差 %.1f mm、予測移動量 %.1f mm",
                                    check["distance_m"] * 1000, check["translation_m"] * 1000)
                status = "converged"
                break
            reference = commands[min(first + round_predictions, spec["preclosure_frame"])]
            try:
                command, goal = grasp_waypoint(
                    solver,
                    reference,
                    sim.command,
                    side,
                    pair[-1][2],
                    predicted,
                    cup=config["cup_pick"] if spec["policy"] == "cup_path" else None,
                    entry_offset=entry_offset,
                    tick=round_predictions - 1,
                )
            except IKError as exc:
                row["error"] = str(exc)
                status = "ik_error"
                break
            row["applied_goal_xyz_m"] = goal[:3, 3].tolist()
            for stamp, pose in sim.advance(command, side)[:-1]:
                gate.observe(stamp, pose[:3, 3], rotation=pose[:3, :3])
        if status == "converged":
            frame = spec["grasp_frame"]
            blend = config["rejoin_frames"]
            section = rejoin_section(commands[frame : frame + blend + 15], sim.command, blend)
            for ref in section[1:]:
                if stop_requested():
                    break
                sim.advance(ref, side)
                capture("REFERENCE AFTER CONVERGENCE")
        if stop_requested():
            status = "stopped"
        final_labels = {
            "stopped": "STOP: OPERATOR",
            "converged": "CONVERGED",
            "step_limit": "STOP: STEP LIMIT",
            "ik_error": "STOP: IK ERROR",
            "invalid_prediction": "STOP: INVALID PREDICTION",
            "target_not_detected": "STOP: NO DETECTION",
        }
        capture(final_labels[status])
        if status in DIAGNOSABLE:
            state = mujoco.mjtState.mjSTATE_INTEGRATION
            values = np.empty(mujoco.mj_stateSize(model, state))
            mujoco.mj_getState(model, sim.data, values, state)
            np.savez_compressed(output / "stopped-physics.npz", state=values, command=sim.command)
        for _ in range(9):
            movie.frame(last_image)
    finally:
        movie.close()
        views.close()
    summary = dict(
        status=status,
        target=args.target, corrections=args.corrections,
        side=spec["side"],
        mask_source=args.mask, ik_settings=config["ik"],
        seed=156,
        offset_xy_m=[args.dx, args.dy],
        reference_entry_frame=first,
        reference_start_frame=start,
        kettle_arm_reference=spec.get("arm_reference"),
        grasp_xyz_m=spec["grasp_xyz_m"],
        predictions=predictions,
        sim_seconds=round(sim.data.time, 3),
        step_limit=args.steps,
        entry_distance_m=entry_distance,
        final_distance_m=log[-1]["distance_to_taught_grasp_m"],
        hand_contact_frames=touched_frames,
        max_object_rise_m=peak_z - started_z,
        grasp_success="not_scored",
        model_sha256=spec["checkpoint_sha256"],
        encoder_sha256=config["encoder_sha256"],
        mask_sha256=spec["mask_sha256"] if args.mask == "rgb" else None,
        mujoco=mujoco.__version__,
        wrist_mount=wrist[spec["side"]], view_rotation_deg=args.view_rotation_deg,
        wrist_camera=views.wrist.metadata, camera_comparison=comparison,
        **scene,
    )
    summary["predictions_with_overlap"] = sum(
        (r["visible_pixels"] > 0 if args.mask == "sim" else r.get("mask_iou", 0) > 0)
        for r in log if r["phase"] == "AI REFINEMENT"
    )
    ious = [r["mask_iou"] for r in log if "mask_iou" in r]
    if ious:
        summary["median_mask_iou"] = float(np.median(ious))
    if inputs:
        stamps, masks, palms, predicted = map(np.stack, zip(*inputs))
        np.savez_compressed(
            output / "predictions.npz", stamps=stamps, masks=masks, palms=palms, predicted_local=predicted
        )
    with (output / "steps.jsonl").open("w") as out:
        for row in log:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    marker = output / "summary.json.tmp"
    marker.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    marker.replace(output / "summary.json")
    if args.operator_time and status in DIAGNOSABLE:
        (output / "qwen.request").touch()
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TOOLS, default="kettle")
    parser.add_argument("--mask", choices=("rgb", "sim"), default="rgb")
    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--view-rotation-deg", type=float, nargs=3, default=[0., 0., 0.], help=argparse.SUPPRESS)
    parser.add_argument("--corrections", type=json.loads, default=[], help=argparse.SUPPRESS)
    parser.add_argument("--operator-time", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not isinstance(args.corrections, list) or any(not isinstance(p, dict) or set(p) != {"at_s", "move"}
            or p["move"] not in MOVES or not isinstance(p["at_s"], (int, float))
            or not np.isfinite(p["at_s"]) or p["at_s"] < 0 for p in args.corrections)):
        parser.error("Invalid robot correction")
    if args.operator_time and not re.fullmatch(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z", args.operator_time):
        parser.error("Invalid operator trial timestamp")
    if args.steps < 1 or not np.isfinite([args.dx, args.dy, *args.view_rotation_deg]).all():
        parser.error("Expected a positive step count and finite metre offsets")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    try:
        with gpu_slot(Path("/kata-gpu-slot")):
            rollout(args)
    except Exception as exc:
        if args.operator_time:
            directory = Path("/output") / f"{args.operator_time}-{args.target}-{args.mask}"
            write_json(directory / "error.json", {"message": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
