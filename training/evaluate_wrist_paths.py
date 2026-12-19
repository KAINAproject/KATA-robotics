"""Paired recorded-observation evaluation of the four KATA grasp paths."""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from policies.common.training_contract import sha256
from policies.wrist_dp.anchor_grasp_io import anchor_grasp_io
from policies.wrist_dp.yakancatch_left_path import load_path
from retrain_wrist_paths import MODELS
from training.wrist_dp.train_yakancatch_left_path import errors, load_data, read, write


def describe(values):
    return dict(count=int(values.size), mean=float(values.mean()), rmse=float(np.sqrt(np.mean(values**2))),
                p50=float(np.median(values)), p95=float(np.percentile(values, 95)), max=float(values.max()))


def scores(position, rotation, valid):
    pos, rot = position[valid], rotation[valid]
    return dict(position_mm=describe(pos), rotation_deg=describe(rot),
                fraction_over_5mm=float(np.mean(pos > 5)), fraction_over_10mm=float(np.mean(pos > 10)))


def evaluate_seed(prediction, truth, valid, episodes):
    position, rotation = errors(prediction, truth)
    return dict(first=scores(position[:, 0], rotation[:, 0], valid[:, 0]),
                all=scores(position, rotation, valid),
                by_horizon={str(100*(h+1)):scores(position[:, h], rotation[:, h], valid[:, h])
                            for h in range(valid.shape[1]) if valid[:, h].any()},
                by_episode={str(e):scores(position[episodes == e], rotation[episodes == e], valid[episodes == e])
                            for e in np.unique(episodes)})


@torch.inference_mode()
def predict(model, image, palms, seeds, *, bowl_xyz=None):
    features = model.state_features(palms) if bowl_xyz is None else model.state_features(palms, bowl_xyz)
    state = torch.as_tensor(features, device="cuda")
    image = torch.as_tensor(image, device="cuda")
    result = []
    for seed in seeds:
        noise = torch.randn((1, model.horizon, 6), generator=torch.Generator().manual_seed(seed)).cuda()
        result.append(torch.cat([model.sample_with_noise(a, b, noise)
                                 for a, b in zip(image.split(32), state.split(32), strict=True)]).cpu().numpy())
    return np.stack(result)


def root_xyz(anchor, path):
    return np.einsum("nij,...nkj->...nki", anchor[:, :3, :3], path[..., :3]) + anchor[:, None, :3, 3]


def evaluate_model(root, name, side, writer):
    model_dir = root / name
    cfg = read(model_dir / "config.json")
    receipt = read(model_dir / "training/training.json")
    manifest, data, splits = load_data(cfg)
    checkpoints = {"baseline": Path("/sadocomplete") / f"{name}-path.pt",
                   "relative": model_dir / "training/path.pt"}
    digests = {label: sha256(path) for label, path in checkpoints.items()}
    if (digests["baseline"] != cfg["baseline_checkpoint_sha256"]
            or digests["relative"] != receipt["checkpoint_sha256"]
            or receipt["config_sha256"] != sha256(model_dir / "config.json")
            or receipt["dataset_sha256"] != sha256(Path(cfg["dataset"]) / "manifest.json")):
        raise ValueError(f"Artifact checksum changed for {name}")
    models = {label: load_path(path) for label, path in checkpoints.items()}
    contract = anchor_grasp_io(side)
    if models["relative"].observation_pose != contract["observation_pose"]:
        raise ValueError(f"Wrong relative palm contract for {name}")
    if any(model.grasp_side != side for model in models.values()):
        raise ValueError(f"Wrong grasp side for {name}")

    seeds = cfg["sample_seeds"]
    dev = splits["dev"]
    dev_scores = {}
    for label, model in models.items():
        predicted = predict(model, data["image"][dev], data["palms"][dev], seeds[:1])[0]
        dev_scores[label] = evaluate_seed(predicted, data["target"][dev], data["valid"][dev], data["episodes"][dev])

    ids = splits["test"]
    truth, valid, episodes = (data[key][ids] for key in ("target", "valid", "episodes"))
    if not valid[:, 0].all():
        raise ValueError(f"Missing first targets in test split for {name}")
    palms = data["palms"][ids]
    predictions = {label: predict(model, data["image"][ids], palms, seeds) for label, model in models.items()}
    predictions_xyz = {label: root_xyz(palms[:, -1], path) for label, path in predictions.items()}
    teacher_xyz = root_xyz(palms[:, -1], truth)
    draw_spread = {}
    for label, paths in predictions_xyz.items():
        distances = [np.linalg.norm(a[valid] - b[valid], axis=-1)*1000 for a, b in combinations(paths, 2)]
        draw_spread[label] = describe(np.concatenate(distances))
    times, targets = data["timestamps_ns"][ids, -1], data["target_ns"][ids]
    for row, point in np.argwhere(valid):
        baseline = predictions_xyz["baseline"][0, row, point]
        relative = predictions_xyz["relative"][0, row, point]
        gt = teacher_xyz[row, point]
        writer.writerow([name, side, data["keys"][ids[row]], episodes[row], times[row], targets[row, point],
                         point+1, *gt, *baseline, *relative,
                         np.linalg.norm(baseline-gt)*1000, np.linalg.norm(relative-gt)*1000])

    out = model_dir / "evaluation"
    out.mkdir(exist_ok=True)
    extras = {"measured_joints": data["joints"][ids]} if "joints" in data else {}
    np.savez_compressed(out / "test_predictions.npz", keys=data["keys"][ids], episodes=episodes,
                        observed_ns=times, history_ns=data["timestamps_ns"][ids], target_ns=targets,
                        valid=valid, terminal=data["terminal"][ids],
                        seeds=seeds, measured_palms=palms, teacher_local=truth,
                        teacher_xyz_m=teacher_xyz, baseline_local=predictions["baseline"],
                        relative_local=predictions["relative"], baseline_xyz_m=predictions_xyz["baseline"],
                        relative_xyz_m=predictions_xyz["relative"], **extras)
    summary = dict(side=side, selected_epoch=receipt["epoch"], baseline_epoch=cfg["baseline_epoch"],
                   checkpoint_sha256=digests, dataset_sha256=receipt["dataset_sha256"],
                   windows_sha256=manifest["windows_sha256"], split=manifest["split"], rows=manifest["rows"],
                   input=contract, seeds=seeds, development=dev_scores,
                   test={label: {str(seed):evaluate_seed(path, truth, valid, episodes)
                                 for seed, path in zip(seeds, runs, strict=True)}
                         for label, runs in predictions.items()}, test_pairwise_seed_xyz_mm=draw_spread,
                   prediction_sha256=sha256(out / "test_predictions.npz"))
    write(out / "summary.json", summary)
    print(name, "test first XYZ RMSE [mm]", {
        label: summary["test"][label][str(seeds[0])]["first"]["position_mm"]["rmse"] for label in models},
        flush=True)
    return summary


def write_report(root, models):
    rows = ["# 手首DPの相対掌入力とオープンループ比較", "",
            "同じ未学習エピソードの記録画像と実測掌を入力し、各観測で実測掌に基準を置き直した。",
            "現行重みと再学習重みを同じノイズで比較。主表示は実機の固定seed 156。",
            "0.1秒先と全ての有効な予測点を採点し、把持直前の末尾姿勢は1回だけ数えた。", "",
            "| モデル | テスト本数 / 観測数 | 選択epoch 現行→相対 | 0.1秒先の位置RMSE mm | 全点の位置RMSE mm | 全点の回転RMSE ° |",
            "|---|---:|---:|---:|---:|---:|"]
    for name, summary in models.items():
        seed = str(summary["seeds"][0])
        baseline, relative = (summary["test"][kind][seed] for kind in ("baseline", "relative"))
        metrics = [f"{baseline[scope][axis]['rmse']:.2f} → {relative[scope][axis]['rmse']:.2f}"
                   for scope, axis in (("first", "position_mm"), ("all", "position_mm"), ("all", "rotation_deg"))]
        rows.append(f"| {name} | {len(summary['split']['test'])} / {summary['rows']['test']} | "
                    f"{summary['baseline_epoch']} → {summary['selected_epoch']} | {' | '.join(metrics)} |")
    rows += ["", "比較用seedは156・31・67・293。各モデルのJSONにseed別・予測時間別・エピソード別の誤差を保存。",
             "評価対象は把持側の掌。記録観測上での誤差で、実機の追従、接触、把持成功の評価は別途必要。",
             "受け入れ判定は未評価。", "",
             "[全モデルの集計JSON](summary.json) · [予測点ごとのCSV](position_predictions.csv)"]
    (root / "report.md").write_text("\n".join(rows) + "\n")


def main():
    torch.set_num_threads(2)
    root = Path("/work")
    with (root / "position_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "side", "observation", "episode", "observed_ns", "target_ns", "waypoint",
                         *(f"{kind}_{axis}_m" for kind in ("gt", "baseline", "relative") for axis in "xyz"),
                         "baseline_error_mm", "relative_error_mm"])
        models = {name:evaluate_model(root, name, info[0], writer) for name, info in MODELS.items()}
    write(root / "summary.json", dict(protocol="recorded observations, re-anchored at the measured palm per tick",
                                     coordinate_frame="R_shoulder_pitch_v4.0", models=models,
                                     release_gate="not_assessed", robot_commands_sent=False))
    write_report(root, models)


if __name__ == "__main__":
    main()
