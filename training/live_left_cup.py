"""Fine-tune the left-cup path policy on a list of KATA teaching recordings."""
import json
from pathlib import Path
import sys
from uuid import UUID

import numpy as np
from rosbags.rosbag2 import Reader
from scipy.spatial.transform import Rotation
import torch

from kata import taught
from kata.cup_grasp_mask import cup_masks
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import RELATIVE_PALM, anchor_grasp_io
from policies.wrist_dp.yakancatch_left_path import load_path, load_wrist_encoder
from segmenter import WristMasks
from training.wrist_dp.train_yakancatch_left_path import errors, load_data

from cup_path import CALIBRATION, ENCODER, STEP_NS, digest, encode, joints_at, read, write
from train_cup_path import train, trajectory_score

WORK = Path("/work")
PROFILE = "cup_pick_left_path_10x6_v1"
TARGET = "left-cup"
WRIST = "/camera/wrist/left/rgb"
JOINTS = "/joint_states"
METADATA = "/kaina/camera/frame_metadata"
POSE_BRACKET_NS = 30_000_000
SEEDS = [156, 31, 67, 293]


def nearest(stamps, time):
    i = int(np.searchsorted(stamps, time))
    return min(range(max(0, i - 1), min(len(stamps), i + 1)), key=lambda j: abs(stamps[j] - time))


def recording(run_id, codec, cameras):
    folder = Path("/runs") / str(UUID(run_id))
    source = folder / "teaching/teaching.mcap"
    receipt = read(folder / "teaching.json")
    if (receipt["state"] != "saved" or receipt["mode"] != "live"
            or receipt["task"] != "sadocupyakan-v2" or receipt["file"] != str(source.relative_to("/runs"))
            or receipt["bytes"] != source.stat().st_size):
        raise ValueError(f"Unexpected teaching recording {run_id}")

    joint_stamps, joints, wrist_stamps, pictures, left_metadata = [], [], [], [], {}
    with Reader(source.parent) as reader:
        channels = [c for c in reader.connections if c.topic in {JOINTS, WRIST, METADATA}]
        for channel, stamp, raw in reader.messages(connections=channels):
            if channel.topic == JOINTS:
                joint_stamps.append(stamp)
                joints.append(codec.deserialize_joint_state(raw, KAINA_POLICY_JOINT_NAMES)["joint_positions"])
                continue
            msg = codec.typestore.deserialize_cdr(raw, channel.msgtype)
            if channel.topic == METADATA:
                row = json.loads(msg.data)
                if row["camera"] == "left":
                    left_metadata[stamp] = row
                continue
            jpeg = bytes(msg.data)
            image_time = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
            if image_time != stamp or not jpeg.startswith(b"\xff\xd8") or msg.header.frame_id != "left_optical_frame":
                raise ValueError(f"Invalid left camera frame in {run_id}")
            wrist_stamps.append(stamp)
            pictures.append(jpeg)
    counts = receipt["counts"]
    expected = dict(width=cameras["width"], height=cameras["height"],
                    rotation_degrees=cameras["rotation_degrees"], serial=cameras["left_serial"])
    if (len(joints) != counts[JOINTS] or len(pictures) != counts[WRIST]
            or set(left_metadata) != set(wrist_stamps)
            or any(not all(row.get(k) == v for k, v in expected.items()) for row in left_metadata.values())
            or len({row["session_id"] for row in left_metadata.values()}) != 1):
        raise ValueError(f"Camera identity or recording count differs in {run_id}")
    ts, q, ws = np.array(joint_stamps), np.array(joints), np.array(wrist_stamps)
    if (q.shape != (len(ts), 38) or not np.isfinite(q).all()
            or len(ts) < 2 or len(ws) < 2 or np.any(np.diff(ts) <= 0) or np.any(np.diff(ws) <= 0)):
        raise ValueError(f"Invalid joint or camera timeline in {run_id}")
    return source, ts, q, ws, pictures


def frames_for_episode(ts, q, ws, solver):
    # The clips show approach only. Use the final palm pose and keep a short sample of the final dwell.
    finish = min(ts[-1], ws[-1])
    final_q, valid = joints_at(np.asarray(finish), ts, q, POSE_BRACKET_NS)
    if not valid:
        raise ValueError("Final recorded pose has no synchronized joints")
    goal = solver.forward(final_q)[1]
    measured = np.stack([solver.forward(row)[1] for row in q])
    far = np.linalg.norm(measured[:, :3, 3] - goal[:3, 3], axis=1) > .003
    turns = Rotation.from_matrix(measured[:, :3, :3] @ goal[:3, :3].T).magnitude()
    moving = np.flatnonzero((far | (turns > np.deg2rad(2.))) & (ts < finish))
    started = np.flatnonzero(np.linalg.norm(measured[:, :3, 3] - measured[0, :3, 3], axis=1) > .003)
    if not len(moving) or not len(started):
        raise ValueError("Recording has no left-hand approach")
    start = max(ts[0] + STEP_NS, ws[0], int(ts[started[0]]) - STEP_NS)
    end = min(finish, int(ts[moving[-1]]) + 250_000_000)
    return start, end, finish, goal


def prepare_episode(run_id, index, split, detector, encoder, encoder_cfg, solver, codec, cameras):
    source, ts, q, ws, pictures = recording(run_id, codec, cameras)
    start, end, finish, goal = frames_for_episode(ts, q, ws, solver)
    radius = .15
    examples = []
    for tick in range(start, end, STEP_NS):
        latest = nearest(ws, tick)
        earlier = nearest(ws, ws[latest] - STEP_NS)
        stamps = ws[[earlier, latest]]
        if abs(ws[latest] - tick) > 25_000_000 or not 75_000_000 <= stamps[1] - stamps[0] <= 125_000_000:
            continue
        history_q, synced = joints_at(stamps, ts, q, POSE_BRACKET_NS)
        if not synced.all():
            continue
        history = np.stack([solver.forward(row)[1] for row in history_q])
        want = stamps[-1] + STEP_NS * np.arange(1, 11)
        clipped = want >= end
        future_q, valid = joints_at(np.minimum(want, end), ts, q, POSE_BRACKET_NS)
        terminal = clipped & (np.cumsum(clipped) == 1)
        future = np.stack([solver.forward(row)[1] for row in future_q])
        future[clipped] = goal
        valid = (valid & ~clipped) | terminal
        if (not valid[0] or np.linalg.norm(history[:, :3, 3] - goal[:3, 3], axis=1).max() > radius
                or np.linalg.norm(future[valid, :3, 3] - goal[:3, 3], axis=1).max() > radius):
            continue
        local = np.linalg.solve(history[-1], future)
        target = np.column_stack((local[:, :3, 3], Rotation.from_matrix(local[:, :3, :3]).as_rotvec()))
        examples.append((earlier, latest, dict(keys=f"{run_id}/{stamps[-1]}", episodes=index, split=split,
            timestamps_ns=stamps, target_ns=np.where(clipped, finish, want), palms=history, joints=history_q,
            target=target.astype(np.float32), valid=valid, terminal=terminal)))

    used = sorted({i for a, b, _ in examples for i in (a, b)})
    masks, features = {}, {}
    for start_batch in range(0, len(used), 12):
        indices = used[start_batch:start_batch + 12]
        batch = cup_masks(detector, [pictures[i] for i in indices], 1)
        masks.update(zip(indices, batch, strict=True))
        features.update(zip(indices, encode(encoder, encoder_cfg, batch), strict=True))
    rows = [dict(row, image=np.stack((features[a], features[b])),
                 packed_masks=np.stack([np.packbits(masks[i]) for i in (a, b)]))
            for a, b, row in examples if masks[b].any()]
    if not rows:
        raise ValueError(f"No visible cup observations in episode {index} ({run_id})")
    info = dict(episode=index, run_id=run_id, split=split, source_mcap=str(source.relative_to("/runs")),
                sha256=digest(source), joint_samples=len(ts), wrist_frames=len(ws),
                max_joint_gap_ms=float(np.diff(ts).max()/1e6), start_ns=int(start), end_ns=int(end),
                target_pose_ns=int(finish), target_pose_m=goal.tolist(), grasp_success="unknown",
                eligible_windows=len(examples), visible_windows=len(rows))
    print(f"Episode {index:02d} {run_id[:8]} {split}: {len(rows)} / {len(examples)} visible windows", flush=True)
    return rows, info


def prepare(episode_ids):
    run = WORK / "left"
    destination = run / "dataset"
    profile = read(Path("/source/library/profiles/sadocupyakan-v2.json"))
    spec = taught.grasp_profile(profile, "live")["grasps"][TARGET]
    baseline = taught.checked(taught.grasp_checkpoint(TARGET, spec), spec["checkpoint_sha256"])
    saved = torch.load(baseline, map_location="cpu", weights_only=True)
    if saved["profile"] != PROFILE or saved["config"]["observation_pose"] != RELATIVE_PALM:
        raise ValueError("The baseline must use the 10-point relative-palm cup contract")
    taught.checked(ENCODER / "policy.pt", profile["encoder_sha256"])
    taught.checked(CALIBRATION / "camera.json", profile["camera_sha256"])
    taught.checked(CALIBRATION / "cup_hand/weights/best.pt", spec["mask_sha256"])
    if len(episode_ids) < 5 or len(set(episode_ids)) != len(episode_ids):
        raise ValueError("Provide distinct recordings for train, development, and held-out evaluation")
    detector = WristMasks()
    encoder, encoder_cfg = load_wrist_encoder(ENCODER, "cuda", "left")
    solver, codec = TablePinocchioIK(np.eye(4)), Ros2CdrCodec()
    rows, sources = [], []
    splits = ["train"] * (len(episode_ids) - 4) + ["dev", "dev", "test", "test"]
    for index, (run_id, split) in enumerate(zip(episode_ids, splits, strict=True), 1):
        examples, info = prepare_episode(run_id, index, split, detector, encoder, encoder_cfg, solver, codec,
                                         profile["cameras"]["wrist"])
        rows.extend(examples)
        sources.append(info)
    data = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    data["blank"] = encode(encoder, encoder_cfg, np.zeros((1, 224, 392), dtype=bool))[0]
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "windows.npz", **data)
    write(destination / "manifest.json", dict(profile=PROFILE, anchor_dp_io=anchor_grasp_io("left"),
        split={s: sorted(set(data["episodes"][data["split"] == s].tolist())) for s in ("train", "dev", "test")},
        rows={s: int(np.count_nonzero(data["split"] == s)) for s in ("train", "dev", "test")},
        sources=sources, windows_sha256=digest(destination / "windows.npz"),
        encoder_sha256=profile["encoder_sha256"], camera_sha256=profile["camera_sha256"], mask_sha256=spec["mask_sha256"],
        feedback_clock="recorder host Unix ns; interpolated between bracketing JointState receipts",
        max_joint_bracket_ms=POSE_BRACKET_NS/1e6, joint_order=list(KAINA_COMMAND_NAMES),
        training_radius_m=.15, terminal_radius_m=.003, terminal_rotation_deg=2.,
        tail_seconds=.25, success="unverified; approach ends at the last synchronized measured palm"))
    cfg = dict(saved["config"], dataset=str(destination), run=str(run / "training"), preparer=__file__,
               epochs=48, batch_size=32, learning_rate=.0002, sample_seeds=SEEDS,
               initial_checkpoint=dict(path=str(baseline), sha256=spec["checkpoint_sha256"]))
    write(run / "config.json", cfg)
    return run / "config.json"


def summarize_mm(values):
    return dict(rmse=float(np.sqrt(np.mean(values**2))), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)))


def sample(model, data, ids, seed):
    device = model.action_mean.device
    state = torch.as_tensor(model.state_features(data['palms'][ids]), device=device)
    features = torch.as_tensor(data['image'][ids], device=device)
    return np.concatenate([model.sample(x, s, seed).cpu().numpy()
                           for x, s in zip(features.split(32), state.split(32), strict=True)])


@torch.inference_mode()
def evaluate(cfg_path):
    cfg = read(cfg_path)
    manifest, data, splits = load_data(cfg)
    ids = splits["test"]
    target, valid, terminal = (data[key][ids] for key in ("target", "valid", "terminal"))
    training = read(Path(cfg["run"]) / "training.json")
    ref = Path(cfg["initial_checkpoint"]["path"])
    trained = Path(cfg["run"]) / "path.pt"
    predictions, metrics = {}, {}
    for label, path, checksum in (("baseline", ref, cfg["initial_checkpoint"]["sha256"]),
                                  ("trained", trained, training["checkpoint_sha256"])):
        model = load_path(taught.checked(path, checksum))
        draws = np.stack([sample(model, data, ids, seed) for seed in SEEDS])
        predictions[label] = draws
        pos, angle = errors(draws[0], target)
        metrics[label] = dict(first_mm=summarize_mm(pos[:, 0]), path_mm=summarize_mm(pos[valid]),
                             terminal_mm=summarize_mm(pos[terminal]), first_deg=summarize_mm(angle[:, 0]),
                             path_deg=summarize_mm(angle[valid]), terminal_deg=summarize_mm(angle[terminal]),
                             seed_dispersion_first_mm=summarize_mm(
                                 np.linalg.norm(draws[:, :, 0, :3].std(axis=0), axis=-1)*1000),
                             epochs=training["epoch"] if label == "trained" else None)
        print(label, json.dumps(metrics[label]), flush=True)
    dest = cfg_path.parent / "evaluation"
    dest.mkdir(exist_ok=True)
    write(dest / "summary.json", dict(dataset_sha256=training["dataset_sha256"], checkpoint_sha256=training["checkpoint_sha256"],
          baseline_sha256=cfg["initial_checkpoint"]["sha256"], test_episodes=manifest["split"]["test"],
          test_windows=len(ids), valid_points=int(valid.sum()), terminal_points=int(terminal.sum()),
          seeds=SEEDS, primary_seed=SEEDS[0], metrics=metrics, selected_epoch=training["epoch"],
          protocol="open-loop comparison on the two held-out recordings; no grasp-success test"))
    np.savez_compressed(dest / "predictions.npz", keys=data["keys"][ids], episodes=data["episodes"][ids],
        timestamps_ns=data["timestamps_ns"][ids], palms=data["palms"][ids], target=target,
        valid=valid, terminal=terminal, seeds=SEEDS, **predictions)


def train_trajectory():
    first = WORK / 'left' / 'config.json'
    variant = WORK / 'left-trajectory'
    variant.mkdir(exist_ok=True)
    cfg_path = variant / 'config.json'
    if not cfg_path.exists():
        cfg = dict(read(first), run=str(variant / 'training'), epochs=64, trajectory_selection=True)
        write(cfg_path, cfg)
    train(cfg_path)

    cfg = read(cfg_path)
    manifest, data, splits = load_data(cfg)
    stats = {}
    dev = splits['dev']
    valid, terminal = (data[key][dev] for key in ('valid', 'terminal'))
    dataset_sha = digest(Path(cfg['dataset']) / 'manifest.json')
    for candidate in (first, cfg_path):
        artifacts = Path(read(candidate)['run'])
        receipt = read(artifacts / 'training.json')
        if receipt['dataset_sha256'] != dataset_sha:
            raise ValueError('Candidates must use the same dataset split')
        checksum = receipt['checkpoint_sha256']
        model = load_path(taught.checked(artifacts / 'path.pt', checksum))
        pos, rot = errors(sample(model, data, dev, SEEDS[0]), data['target'][dev])
        stats[candidate.parent.name] = dict(score=trajectory_score(pos, rot, valid, terminal),
            first_position=summarize_mm(pos[:, 0]), position=summarize_mm(pos[valid]),
            terminal_position=summarize_mm(pos[terminal]), rotation=summarize_mm(rot[valid]),
            checkpoint_sha256=checksum, epoch=receipt['epoch'])
    selected = min(stats, key=lambda label: stats[label]['score'])
    write(WORK / 'selection.json', dict(selected=selected, candidates=stats, seed=SEEDS[0],
        dev_episodes=manifest['split']['dev'], dev_windows=len(dev), objective=cfg['selection'],
        dataset_sha256=dataset_sha))
    print('selected candidate', selected, json.dumps(stats), flush=True)
    result_cfg = WORK / selected / 'config.json'
    if not (result_cfg.parent / 'evaluation' / 'summary.json').exists():
        evaluate(result_cfg)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1:] == ['trajectory']:
        train_trajectory()
    else:
        cfg = WORK / 'left' / 'config.json'
        if not cfg.exists():
            cfg = prepare(read(WORK / 'sessions.json'))
        train(cfg)
        evaluate(cfg)
