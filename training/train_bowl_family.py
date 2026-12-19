"""Fit one-point bowl diffusion policies on measured palms, separately and with shared weights."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import numpy as np
import torch
from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES
from policies.reference_replay.pinocchio_ik import TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM, FINAL_GRASP_XYZ
from policies.wrist_dp.yakancatch_left_path import BOWL_FAMILY, BOWL_HANDS, LeftPathDP, load_path

from kata.grasp_geometry import bowl_kinematics
from kata.modules import read, write
from kata.recorded_grasps import checked, digest
from train_cup_grasp_position import SOURCE, SPLITS, WORK, optimize_epoch


@dataclass
class BowlData:
    name: str
    meta: dict
    data: dict
    manifest_sha: str
    offset: list
    collection: np.ndarray


def load_sources():
    config = read(SOURCE / "library/profiles/sadocomplete.json")
    kin = bowl_kinematics()
    if kin["wrist_pitch_signs"] != {"right": -1, "left": 1}:
        raise ValueError("Expected the corrected v4 wrist pitch convention")
    solver = TablePinocchioIK(np.eye(4))
    result, physical_splits = {}, {}
    for name, side in BOWL_HANDS.items():
        folder = WORK / name / "dataset"
        meta = read(folder / "manifest.json")
        target = side + "-cup"
        if (meta["side"] != side or meta["target"] != target or meta.get("skill", name) != name
                or meta["observation_pose"] != BOWL_IN_PALM or meta["action_target"] != FINAL_GRASP_XYZ
                or meta.get("kinematics", kin) != kin or meta["root_frame"] != config["ee_frame"]
                or any(meta[k] != config[k] for k in ("camera_sha256", "encoder_sha256"))
                or meta["mask_sha256"] != config["grasps"][target]["mask_sha256"]):
            raise ValueError(f"Wrong wrist, task, or calibration for {name}")
        with np.load(checked(folder / "windows.npz", meta["windows_sha256"])) as arc:
            data = dict(arc)
        hand = ("right", "left").index(side)
        # Verify even older pickup dataset formats against the current FK at every exposure.
        q = data["joints"]
        palms = np.stack([solver.forward(v)[hand] for v in q.reshape(-1, 38)]).reshape(-1, 2, 4, 4)
        np.testing.assert_allclose(data["palms"], palms, atol=1e-8, rtol=0)
        if (not np.isfinite(data["image"]).all() or len(np.unique(data["keys"])) != len(q)
                or not np.isin(data["split"], SPLITS).all()
                or not np.all((75000000 <= np.diff(data["timestamps_ns"])) & (np.diff(data["timestamps_ns"]) <= 125000000))):
            raise ValueError(f"Invalid exposures in {name}")
        collection = np.empty(len(q), dtype="U12")
        train_offsets = []
        for split in SPLITS:
            selected = data["split"] == split
            episodes = np.unique(data["episodes"][selected]).tolist()
            if not episodes or episodes != meta["split"][split] or int(selected.sum()) != meta["rows"][split]:
                raise ValueError(f"Window or episode split differs: {name}/{split}")
            for ep in episodes:
                take = meta["takes"][str(ep)]
                key = (take["session"], take["episode"])
                if physical_splits.setdefault(key, split) != split or take["split"] != split:
                    raise ValueError(f"Recording crosses splits: {key}")
                indices = np.flatnonzero(data["episodes"] == ep)
                times = data["timestamps_ns"][indices]
                if not (np.all(times[:, 0] > take["depth_ns"]) and np.all(times[:, 1] <= take["grasp_ns"])):
                    raise ValueError(f"Noncausal observation: {key}")
                goal = solver.forward(np.asarray(take["grasp_q"]))[hand, :3, 3]
                np.testing.assert_allclose(data["goal_root_m"][indices] - goal, 0, atol=1e-8)
                np.testing.assert_allclose(data["fixed_object_root_m"][indices] - take["center_m"], 0, atol=1e-8)
                rotation = palms[indices, -1, :3, :3]
                target_local = np.einsum("ni,nij->nj", goal - palms[indices, -1, :3, 3], rotation)
                np.testing.assert_allclose(data["target"][indices], target_local, atol=2e-8, rtol=0)
                collection[indices] = "ceremony" if take["session"].startswith("sadoComplete") else "dedicated"
                if split == "train":
                    train_offsets.append(goal - take["center_m"])
        result[name] = BowlData(name, meta, data, digest(folder / "manifest.json"),
                                np.median(train_offsets, axis=0).tolist(), collection)
    return result


def model_config(sources):
    family = len(sources) > 1
    task = sources[0].name
    side = BOWL_HANDS[task]
    cfg = dict(profile=BOWL_FAMILY if family else f"cup_pick_{side}_final_xyz_v1",
               grasp_side="both" if family else side, wrist_encoding="rectified_binary_cup_mask",
               observation_pose=BOWL_IN_PALM, action_target=FINAL_GRASP_XYZ, horizon=1, epochs=64,
               batch_size=64, learning_rate=.0003, seed=140, diffusion_steps=32, unet_dims=[32, 64, 96],
               ddim_ticks=[31, 26, 22, 17, 13, 8, 4, 0], sample_seeds=[156, 31, 67, 293],
               bowl_kinematics=bowl_kinematics())
    if family:
        cfg.update(bowl_task_order=list(BOWL_HANDS), bowl_offsets_root_m={s.name: s.offset for s in sources})
    else:
        cfg["reference_grasp_offset_root_m"] = sources[0].offset
        if task != side + "-cup":
            cfg["pickup_skill"] = task
    return cfg


def inputs(model, source, indices):
    if model.bowl_offsets is not None:
        model.select_bowl_task(source.name)
    data = source.data
    palms = data["palms"][indices]
    centers = np.repeat(data["fixed_object_root_m"][indices, None], 2, axis=1)
    return (torch.as_tensor(data["image"][indices], device="cuda"),
            torch.from_numpy(model.state_features(palms, centers)).cuda(),
            torch.from_numpy(model.grasp_offset_in_palm(palms)).cuda() if model.reference_grasp_offset is not None else None)


def strata(sources, split):
    """Give each task, source collection and episode equal weight at its own level."""
    weights, groups = [], []
    start = 0
    for src in sources:
        ids = np.flatnonzero(src.data["split"] == split)
        weight = np.zeros(len(ids))
        collection = src.collection[ids]
        eps = src.data["episodes"][ids]
        for kind in np.unique(collection):
            episodes = np.unique(eps[collection == kind])
            for ep in episodes:
                pos = np.flatnonzero(eps == ep)
                share = 1 / (len(sources) * len(np.unique(collection)) * len(episodes))
                weight[pos] = share / len(pos)
                groups.append((start + pos, share))
        weights.append(weight)
        start += len(ids)
    return torch.as_tensor(np.concatenate(weights), device="cuda"), groups


def split_tensors(model, sources, split):
    groups = []
    for src in sources:
        ids = np.flatnonzero(src.data["split"] == split)
        truth = torch.as_tensor(src.data["target"][ids, None], device="cuda")
        groups.append((*inputs(model, src, ids), truth))
    return tuple(torch.cat(tensors) for tensors in zip(*groups, strict=True))


def fit(name, sources):
    out = WORK / name
    out.mkdir(exist_ok=True)
    cfg = model_config(sources)
    identities = {s.name: s.manifest_sha for s in sources}
    if (out / "training.json").is_file():
        previous = read(out / "training.json")
        if previous["dataset_sha256"] != identities or previous["config"] != cfg:
            raise ValueError(f"Existing run has a different configuration: {out}")
        checked(out / "goal.pt", previous["checkpoint_sha256"])
        return
    torch.manual_seed(cfg["seed"])
    model = LeftPathDP(cfg).cuda()
    image, state, offset, truth = split_tensors(model, sources, "train")
    dev_image, dev_state, dev_offset, dev_truth = split_tensors(model, sources, "dev")
    residual = truth - state[:, -1:, :3] - offset
    for key, values, floor in (("image", image, .015), ("state", state, .01), ("action", residual, .006)):
        flat = values.flatten(0, 1)
        getattr(model, key + "_mean").copy_(flat.mean(0))
        getattr(model, key + "_scale").copy_(flat.std(0).clamp_min(floor))
    clean = (residual - model.action_mean) / model.action_scale
    weights, _ = strata(sources, "train")
    _, groups = strata(sources, "dev")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"])
    history, best = [], float("inf")
    samples = max(512, len(image))
    write(out / "config.json", cfg)
    for epoch in range(1, cfg["epochs"] + 1):
        order = torch.multinomial(weights, samples, replacement=True)
        optimize_epoch(model, optimizer, order, cfg["batch_size"], image, state, clean)
        schedule.step()
        if epoch % 4:
            continue
        model.eval()
        draw = model.sample(dev_image, dev_state, cfg["sample_seeds"][0], grasp_offset=dev_offset)
        error = 1000 * torch.linalg.vector_norm(draw-dev_truth, dim=-1).cpu().numpy()
        score = sum(w * np.sqrt(np.mean(error[pos] ** 2)) for pos, w in groups)
        history.append(dict(epoch=epoch, dev_episode_rmse_mm=float(score)))
        if score < best:
            best = score
            torch.save(dict(profile=cfg["profile"], config=cfg, weights=model.state_dict(), epoch=epoch), out / "selected.pt")
    saved = torch.load(out / "selected.pt", map_location="cpu", weights_only=True)
    np.savez(out / "normalization.npz", **{k: v.numpy() for k, v in saved["weights"].items() if k.endswith(("_scale", "_mean"))})
    (out / "selected.pt").replace(out / "goal.pt")
    write(out / "training.json", dict(checkpoint_sha256=digest(out / "goal.pt"), config=cfg, epoch=saved["epoch"],
          dataset_sha256=identities, split={s.name: s.meta["split"] for s in sources},
          rows={s.name: s.meta["rows"] for s in sources}, normalized_on="train",
          normalization_sha256=digest(out / "normalization.npz"), history=history, samples_per_epoch=samples,
          selection="development episode endpoint RMSE; equal weight by task, collection, episode",
          initialization="from scratch", reference_offset="median of training episode offsets, in root metres",
          git_revision=os.environ["SOURCE_GIT"], dirty=os.environ["SOURCE_DIRTY"], image_id=os.environ["IMAGE_ID"],
          torch_version=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
          joint_order=list(KAINA_POLICY_JOINT_NAMES), code_sha256={str(p.relative_to(SOURCE)): digest(p) for p in
          [Path(__file__), SOURCE/"training/train_cup_grasp_position.py", SOURCE/"vendor/policies/wrist_dp/yakancatch_left_path.py"]}))
    print(name, "selected epoch", saved["epoch"], "development RMSE mm", round(best, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    sources = load_sources()
    if sys.argv[1:] == ["train-bowls"]:
        for name, src in sources.items():
            fit(name, [src])
        fit("all-bowls", list(sources.values()))
    elif sys.argv[1:] == ["check-bowls"]:
        from evaluate_bowl_family import evaluate
        evaluate(sources)
    else:
        raise SystemExit("Expected train-bowls or check-bowls")
