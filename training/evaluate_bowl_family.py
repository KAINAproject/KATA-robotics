"""Evaluate paired draws and replay the selected bowl policies with original wrist JPEGs."""
from itertools import combinations
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from policies.reference_replay.pick_place_vision import localize_depth_cup
from policies.reference_replay.pinocchio_ik import ARM_INDICES, IKError, TablePinocchioIK
from policies.wrist_dp.cupmovev3_umi_servo import load_umi_encoder
from policies.wrist_dp.yakancatch_left_path import BOWL_HANDS, load_path

from kata import taught
from kata.grasp_geometry import bowl_kinematics
from kata.modules import read, write
from kata.operator_observation import camera_mount
from kata.pickup import locate_pickup, pickup_spec
from kata.recorded_grasps import checked, digest, read_grasp_take
from kata.trajectory.grasp_path import GraspPolicies, final_position_goal, solve_grasp_goal
from evaluate_wrist_paths import describe
from cup_path import joints_at
from prepare_pickup_approach import wrist_detector
from train_bowl_family import SOURCE, WORK, inputs


def statistics(values):
    a = np.asarray(values)
    return dict(**describe(a), p99=float(np.percentile(a, 99))) if a.size else None


def prediction_scores(source, ids, draws):
    d = source.data
    poses, truth = d["palms"][ids, -1], d["target"][ids]
    eps, stamps = d["episodes"][ids], d["timestamps_ns"][ids, 1]
    near = np.linalg.norm(truth, axis=1) <= .05
    adjacent = (eps[1:] == eps[:-1]) & (np.diff(stamps) >= 75e6) & (np.diff(stamps) <= 125e6)
    by_seed = {}
    for seed, prediction in draws.items():
        errors = 1000*np.linalg.norm(prediction - truth, axis=1)
        root = np.einsum("nij,nj->ni", poses[:, :3, :3], prediction) + poses[:, :3, 3]
        change = 1000*np.linalg.norm(np.diff(root, axis=0)[adjacent], axis=1)
        by_seed[str(seed)] = dict(error_mm=statistics(errors), within_5cm_mm=statistics(errors[near]),
            over_30mm_fraction=float(np.mean(errors > 30)), consecutive_goal_change_mm=statistics(change),
            per_episode_mm={str(e): statistics(errors[eps == e]) for e in np.unique(eps)},
            per_collection_mm={k: statistics(errors[source.collection[ids] == k]) for k in np.unique(source.collection[ids])})
    dispersion = np.concatenate([1000*np.linalg.norm(a-b, axis=1) for a, b in combinations(draws.values(), 2)])
    return dict(by_seed=by_seed, paired_seed_spread_mm=statistics(dispersion))


def baseline(source):
    if source.name in ("tall-tea-bowl", "flat-tea-bowl"):
        info = read(SOURCE / f"library/references/pickup-{source.name}.json")
        return checked(Path("/sadocomplete") / info["checkpoint_file"], info["checkpoint_sha256"])
    # The deployed left refit includes the held-out v0.2 ceremony. Use its earlier,
    # episode-disjoint checkpoint for the paired comparison.
    run = ("sadocomplete-right-final-xyz-20261209" if source.name == "right-cup"
           else "sadocomplete-left-handover-live-masks-20261210")
    folder = SOURCE / "assets/training-results" / run
    return checked(folder / "goal.pt", read(folder / "training.json")["checkpoint_sha256"])


def grasp_spec(source, file, sha):
    meta = source.meta
    spec = dict(side=BOWL_HANDS[source.name], policy="cup_path", horizon=1, action_target=meta["action_target"],
                observation_pose=meta["observation_pose"], bowl_position_source="fixed_depth",
                checkpoint_file=file, checkpoint_sha256=sha, mask_sha256=meta["mask_sha256"])
    if "skill" in meta:
        spec["pickup_skill"] = meta["skill"]
    return spec


def replay_observations(source, take, stamps, config, solver):
    side = source.meta["side"]
    codec = Ros2CdrCodec()
    geo = read(checked(SOURCE / "library/cup-grasp-d435.json", source.meta["geometry_sha256"]))
    mount = camera_mount(geo, Path("/reference"))
    gap_ms = take.get("max_joint_bracket_ms", 50)
    if "source_mcap" in take:
        from live_left_cup import recording
        from prepare_left_bowl_approach import initial_depth
        path = checked(Path("/runs") / take["source_mcap"], take["mcap_sha256"])
        _, times, joints, ts, jpeg = recording(take["session"], codec, config["cameras"]["wrist"])
        frames = dict(zip(ts, jpeg, strict=True))
        shot = initial_depth(path.parent, geo, mount, codec)
    else:
        folder = Path("/recordings") / take["session"]
        receipt = take.get("session_manifest_sha256") or source.meta["session_manifest_sha256"]
        session = read(checked(folder / "manifest.json", receipt))
        origin = min(s["first_timestamp_ns"] for s in session["segments"] if s["episode_index"] == take["episode"])
        start = (take["depth_ns"] - origin) / 1e9
        stop = (take["grasp_ns"] - origin) / 1e9 + gap_ms / 1000
        def locate(frame):
            if source.name in ("tall-tea-bowl", "flat-tea-bowl"):
                return locate_pickup(frame, mount, geo, pickup_spec(source.name))
            anchors, quality = localize_depth_cup(frame, mount, geo["planning"], handover=side == "left")
            name = "handover_cup" if side == "left" else "right_cup"
            return anchors[name][:3, 3], quality[name]
        _, frames, measured, shot = read_grasp_take(folder, take["episode"], start, stop, config, side, codec, locate)
        if shot["depth_mcap_sha256"] != take["depth_mcap_sha256"]:
            raise ValueError("Depth recording differs on replay")
        times = np.array(sorted(measured))
        joints = np.stack([measured[t] for t in times])
    if shot["depth_ns"] != take["depth_ns"]:
        raise ValueError("Pre-approach depth exposure differs")
    np.testing.assert_allclose(shot["center_m"], take["center_m"], atol=1e-6, rtol=0)
    at = np.r_[stamps.ravel(), take["grasp_ns"]]
    q, valid = joints_at(at, times, joints, round(gap_ms * 1e6))
    if not valid.all():
        raise ValueError("Replay cannot bracket measured joints")
    hand = ("right", "left").index(side)
    np.testing.assert_allclose(solver.forward(q[-1])[hand, :3, 3], take["grasp_xyz_m"], atol=1e-8)
    return frames, q[:-1].reshape(-1, 2, 38), shot["center_m"]


def reference_orientation(source, center, solver, hand):
    takes = source.meta["takes"]
    if source.name in ("right-cup", "left-cup"):
        take = takes["1006"]
    else:
        train = [takes[str(e)] for e in source.meta["split"]["train"]]
        take = min(train, key=lambda t: np.linalg.norm(np.subtract(t["center_m"], center)))
    return solver.forward(np.array(take["grasp_q"]))[hand]


def runtime_replay(source, ids, expected, config, configs, runtime, mask, solver):
    side, target = source.meta["side"], source.meta["target"]
    hand = ("right", "left").index(side)
    d = source.data
    episodes = d["episodes"][ids]
    records = {label: dict(errors=[], parity=[], ik_errors=[], ik_rejections={}) for label in configs}
    for ep in source.meta["split"]["test"]:
        group = np.flatnonzero(episodes == ep)
        take = source.meta["takes"][str(ep)]
        jpegs, measured, center = replay_observations(source, take, d["timestamps_ns"][ids[group]], config, solver)
        np.testing.assert_allclose(measured, d["joints"][ids[group]], atol=1e-8, rtol=0)
        anchor = dict(camera="d435", source="fixed_depth", frame=config["ee_frame"], side=side,
                      sequence=1, session_id=take["session"], monotonic_ns=take["depth_ns"], xyz_m=center)
        orientation = reference_orientation(source, center, solver, hand)
        for pos, joints in zip(group, measured, strict=True):
            i = ids[pos]
            stamps = d["timestamps_ns"][i]
            palms = np.stack([solver.forward(q)[hand] for q in joints])
            visible, packed = mask.segment(config, target, [(t, jpegs[t], None) for t in stamps], take["session"])
            obs = dict(target=target, side=side, mask_sha256=source.meta["mask_sha256"], masks=packed,
                       stamps=stamps.tolist(), target_visible=visible, bowl=anchor)
            for label, selected in configs.items():
                record = records[label]
                point = runtime.predict(selected, target, obs, palms)
                record["parity"].append(1000*np.linalg.norm(point[0] - expected[label][pos]))
                record["errors"].append(1000*np.linalg.norm(point[0] - d["target"][i]))
                goal = final_position_goal(palms[-1], point, orientation)
                try:
                    q = solve_grasp_goal(solver, joints[-1], joints[-1], hand, goal, None)
                except IKError as exc:
                    record["ik_rejections"][d["keys"][i]] = str(exc)
                    continue
                idle = np.setdiff1d(np.arange(38), ARM_INDICES[hand])
                np.testing.assert_array_equal(q[idle], joints[-1, idle])
                record["ik_errors"].append(1000*np.linalg.norm(solver.forward(q)[hand, :3, 3] - goal[:3, 3]))
    result = {}
    for label, r in records.items():
        if len(r["errors"]) != len(ids) or max(r["parity"]) >= 2.:
            raise ValueError(f"Recorded serve/offline mismatch for {source.name}/{label}: {max(r['parity'])} mm")
        result[label] = dict(windows=len(ids), error_mm=statistics(r["errors"]), runtime_offline_mm=statistics(r["parity"]),
                             ik_solved=len(r["ik_errors"]), ik_position_error_mm=statistics(r["ik_errors"]),
                             ik_rejections=r["ik_rejections"])
    return result


@torch.inference_mode()
def evaluate(sources):
    config = read(SOURCE / "library/profiles/sadocomplete.json")
    solver = TablePinocchioIK(np.eye(4), config["ik"])
    checked(Path("/encoder/policy.pt"), config["encoder_sha256"])
    visual, enc_cfg = load_umi_encoder(Path("/encoder"), "cuda")
    runtime = GraspPolicies(visual, enc_cfg, config["encoder_sha256"])
    stage = WORK / "checkpoints"
    stage.mkdir(exist_ok=True)
    checks, catalog, reports = {}, {}, {}
    for name in [*sources, "all-bowls"]:
        folder = WORK / name
        receipt = read(folder / "training.json")
        selected = list(sources.values()) if name == "all-bowls" else [sources[name]]
        if (receipt["dataset_sha256"] != {s.name: s.manifest_sha for s in selected}
                or receipt["split"] != {s.name: s.meta["split"] for s in selected}
                or receipt["rows"] != {s.name: s.meta["rows"] for s in selected}):
            raise ValueError(f"Split differs from the training run: {name}")
        sha = receipt["checkpoint_sha256"]
        checkpoint = checked(folder / "goal.pt", sha)
        file = f"bowl-{name}-{sha[:12]}-goal.pt"
        dest = stage / file
        if not dest.exists():
            os.link(checkpoint, dest)
        checked(dest, sha)
        checks[name] = (dest, receipt)
        catalog[name] = dict(path=str(dest.relative_to(WORK)), sha256=sha, epoch=receipt["epoch"],
                             tasks=[s.name for s in selected], training=f"{name}/training.json",
                             grasp_specs={s.name: {s.meta["target"]: grasp_spec(s, file, sha)} for s in selected})
    for name, src in sources.items():
        target = src.meta["target"]
        mask = wrist_detector(config, target)
        mask.prepare(config, target)
        ids = np.flatnonzero(src.data["split"] == "test")
        old = baseline(src)
        candidates = {"specialist": checks[name][0], "unified": checks["all-bowls"][0], "prior": old}
        models, live, first, arrays = {}, {}, {}, {}
        seeds = checks[name][1]["config"]["sample_seeds"]
        for label, path in candidates.items():
            policy = load_path(path)
            image, state, offset = inputs(policy, src, ids)
            draws = {seed: policy.sample(image, state, seed, grasp_offset=offset)[:, 0].cpu().numpy() for seed in seeds}
            models[label] = prediction_scores(src, ids, draws)
            first[label] = draws[seeds[0]]
            arrays[label] = np.stack(list(draws.values()))
            if label != "prior":
                spec = grasp_spec(src, path.name, digest(path))
                live[label] = dict(config, grasps={target: spec})
        with patch.object(taught, "ROOT", stage):
            replay = runtime_replay(src, ids, first, config, live, runtime, mask, solver)
        folder = WORK / name
        np.savez_compressed(folder / "heldout.npz", **arrays, seeds=np.array(seeds), keys=src.data["keys"][ids],
                            episodes=src.data["episodes"][ids], truth=src.data["target"][ids])
        report = dict(task=name, dataset_sha256=src.manifest_sha, test_episodes=src.meta["split"]["test"],
                      test_windows=len(ids), seeds=seeds, prior_checkpoint=str(old), prior_sha256=digest(old),
                      checkpoint_sha256={k: digest(v) for k, v in candidates.items()},
                      predictions_sha256=digest(folder / "heldout.npz"), offline=models, replay=replay)
        write(folder / "evaluation.json", report)
        reports[name] = dict(test_episodes=len(src.meta["split"]["test"]), test_windows=len(ids),
            evaluation=f"{name}/evaluation.json", evaluation_sha256=digest(folder / "evaluation.json"),
            at_seed_156={k: v["by_seed"]["156"]["error_mm"] for k, v in models.items()},
            ik_solved={k: v["ik_solved"] for k, v in replay.items()},
            runtime_offline_max_mm={k: v["runtime_offline_mm"]["max"] for k, v in replay.items()})
        print(name, {k: (round(v["p50"], 2), round(v["p95"], 2)) for k, v in reports[name]["at_seed_156"].items()},
              reports[name]["ik_solved"], flush=True)
    write(WORK / "models.json", dict(schema="kata-bowl-dp-collection-v1", kinematics=bowl_kinematics(),
          models=catalog, results=reports, real_robot_evaluation=False, acceptance_threshold="not_assessed",
          evaluation="paired held-out observations; raw wrist-to-goal replay and per-window IK"))
