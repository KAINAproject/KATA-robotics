"""Render held-out KATA wrist paths in the existing calibrated robot viewer."""
import argparse
import base64
import gzip
from html import escape
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


LABELS = {"right-cup":"右手の茶碗", "left-cup":"左手の茶碗", "kettle":"左手のやかん", "chakin":"右手の茶巾"}


def read(path):
    return json.loads(path.read_bytes())


def matrix_path(anchor, path):
    mats = np.broadcast_to(np.eye(4), (len(path), 4, 4)).copy()
    mats[:, :3, 3] = path[:, :3]
    mats[:, :3, :3] = Rotation.from_rotvec(path[:, 3:]).as_matrix()
    return anchor @ mats


def cups(platform, catalog, side, data, ids, episode, add):
    row, = [r for r in catalog["episodes"] if r["episode_index"] == episode and r["side"] == side]
    base = platform / "data/wrist_dp/cup_pick_ee15cm_20261202" / (side + "_hand")
    folder = platform / "outputs/visualizations/cup_pick_open_loop_20261203"
    session = catalog["scene"]["sessions"][row["session"]]
    scene = dict(mount=session["robot_from_d435"], table=session["robot_from_table"])
    camera = ("left", "right").index(side)
    hand = ("right", "left").index(side)
    q, palms, timing = [], [], []
    prefix = f"episode_{episode:03}"
    cloud_path = folder / "cloud" / f"episode_{row['id']:03}.npz"
    with (np.load(base / row["timing_path"]) as source, np.load(cloud_path) as cloud,
          ZipFile(base / row["jpeg_path"]) as jpgs):
        np.testing.assert_array_equal(source["tick"], cloud["tick"])
        lookup = {int(ns):i for i, ns in enumerate(source[f"wrist_{side}"]) if ns > 0}
        for i, sample in enumerate(ids):
            observed = int(data["observed_ns"][sample])
            frame = lookup[observed]
            q.append(data["measured_joints"][sample, -1].tolist())
            xy = [None, None]
            xy[hand] = data["measured_palms"][sample, -1, :3, 3].tolist()
            palms.append(xy)
            add(f"{prefix}/{i}.jpg", jpgs.read(f"{frame:06}_{camera}.jpg"))
            n = int(cloud["count"][frame])
            skew_ms = (int(cloud["depth_timestamp_ns"][frame]) - observed)/1e6
            has_cloud = n > 0 and abs(skew_ms) <= 50
            if has_cloud:
                packed = np.empty(n, dtype=[("xyz", "<i2", (3,)), ("rgb", "u1", (3,))])
                packed["xyz"] = np.rint(1000*cloud["points"][frame, :n])
                packed["rgb"] = [134, 194, 207]
                add(f"{prefix}/{i}.bin", packed.tobytes())
            timing.append(dict(ns=str(observed), t=(observed-int(row["start_timestamp_ns"]))/1e9,
                               depth=has_cloud, depth_ms=skew_ms, media=i))
    return scene, q, palms, timing


def vessel(base, name, data, ids, episode, add):
    chakin = name == "chakin"
    clip = f"ep{episode:03}" if chakin else f"yakancatch_ep{episode:03}"
    source = read(base / clip / "replay.json")
    frames = source["frames" if chakin else "timing"]
    stamp_key = "stamp" if chakin else "ns"
    lookup = {int(t[stamp_key]):i for i, t in enumerate(frames)}
    indices = [lookup[int(data["observed_ns"][i])] for i in ids]
    prefix = f"episode_{episode:03}"
    timing = []
    for i, j in enumerate(indices):
        t = frames[j]
        timing.append(dict(ns=t[stamp_key], t=t["t"], depth=t["depth"], depth_ms=t["depth_ms"],
                           history=t["history_ms" if chakin else "history"], media=i))
        for suffix in (".jpg", "-mask.jpg", ".bin") if t["depth"] else (".jpg", "-mask.jpg"):
            add(f"{prefix}/{i}{suffix}", (base / clip / f"{j}{suffix}").read_bytes())
    return read(base / "scene.json"), [source["q"][i] for i in indices], [source["palms"][i] for i in indices], timing


def bundle(platform, base, stage):
    (stage / "vendor").symlink_to(base / "vendor", target_is_directory=True)
    (stage / "model.js").write_bytes((base / "model.js").read_bytes())
    core = (base / "viewer.js").read_text().split("function chart(canvas,series,units){")[0]
    comparison = (platform / "training/wrist_dp/yakancatch_path_viewer.js").read_text()
    comparison = comparison.replace("e.palms[frame][1]", "e.palms[frame][metadata.hand]")
    comparison = comparison.replace("positions.get('L_hand_base_ver.6')", "positions.get(metadata.palm_link)")
    comparison = comparison.replace("左掌のFK不一致", "掌のFK不一致")
    comparison = comparison.replace("const photo=e.clip+'/'+t.media+(el('mask').checked?", "const photo=e.clip+'/'+t.media+(metadata.masks&&el('mask').checked?")
    comparison = comparison.replace("左手首の観測時刻", "手首の観測時刻").replace("h.textContent='左掌 '", "h.textContent='掌 '")
    comparison = comparison.replace("左手首マスクと左掌姿勢", "把持側の手首マスクと掌姿勢")
    comparison = comparison.replace("buildRobot(await get('robot.json'));await environment();", "buildRobot(await get('robot.json'));")
    comparison = comparison.replace(
        "depth.forEach(g=>g?.dispose());",
        "cal=e.scene;env.clear();optics.clear();env.add(optics);await environment();if(own!==token)return;depth.forEach(g=>g?.dispose());")
    comparison = comparison.replace(
        "+t.history.toFixed(1)+' ms';",
        "+t.history.toFixed(1)+' ms　·　'+(t.depth?'D435深度の同期差 '+t.depth_ms.toFixed(1)+' ms':'同期するD435深度なし');")
    (stage / "viewer.js").write_text(core + comparison)
    esbuild = platform / "foxglove/inference-control-panel/node_modules/@esbuild/linux-arm64/bin/esbuild"
    return subprocess.check_output([str(esbuild), "viewer.js", "--bundle", "--minify", "--format=iife",
                                   "--alias:three=./vendor/build/three.module.js", "--log-level=error"],
                                   cwd=stage, text=True)


def export(platform, run, name, model, base, script):
    root = platform / "outputs/visualizations"
    catalog = read(root / "cup_pick_open_loop_20261203/metadata.json")
    is_cup = name.endswith("-cup")
    assets = {}

    def add(key, content):
        compressed = content if key.endswith(".jpg") else gzip.compress(content, compresslevel=3, mtime=0)
        assets[key] = base64.b64encode(compressed).decode()

    robot = (base / "robot.json").read_bytes()
    joint_names = json.loads(robot)["jointNames"]
    add("robot.json", robot)
    add("desk.glb", (base / "desk.glb").read_bytes())
    add("waypoints.csv", (run / "position_predictions.csv").read_bytes())
    side = model["side"]
    hand = ("right", "left").index(side)
    palm_link = ("R_hand_base_ver.6", "L_hand_base_ver.6")[hand]
    episodes, covered = [], 0
    with np.load(run / name / "evaluation/test_predictions.npz", allow_pickle=False) as data:
        for episode in model["split"]["test"]:
            ids = np.flatnonzero(data["episodes"] == episode)
            scene, q, palms, timing = (cups(platform, catalog, side, data, ids, episode, add) if is_cup else
                                      vessel(root / "chakincatch_right_path_open_loop_20261204/site"
                                             if name == "chakin" else base, name, data, ids, episode, add))
            paths = []
            for i, sample in enumerate(ids):
                valid = data["valid"][sample]
                anchor = data["measured_palms"][sample, -1]
                np.testing.assert_allclose(anchor[:3, 3], palms[i][hand], atol=1e-7, rtol=0)
                gt = matrix_path(anchor, data["teacher_local"][sample, valid])
                new = matrix_path(anchor, data["relative_local"][0, sample, valid])
                old = matrix_path(anchor, data["baseline_local"][0, sample, valid])
                error = 1000*np.linalg.norm(new[:, :3, 3]-gt[:, :3, 3], axis=1)
                prior_error = 1000*np.linalg.norm(old[:, :3, 3]-gt[:, :3, 3], axis=1)
                rotation = np.rad2deg(Rotation.from_matrix(gt[:, :3, :3].transpose(0, 2, 1)@new[:, :3, :3]).magnitude())
                np.testing.assert_allclose(new[:, :3, 3], data["relative_xyz_m"][0, sample, valid], atol=1e-10)
                seconds = (data["target_ns"][sample, valid]-data["observed_ns"][sample])/1e9
                if is_cup:
                    # The matched image history is stored with its exact timestamps in the training windows.
                    timing[i]["history"] = (data["history_ns"][sample, 1]-data["history_ns"][sample, 0])/1e6
                terminal = bool(data["terminal"][sample, valid].any())
                paths.append(dict(t=seconds.tolist(), terminal=terminal, gt=gt.tolist(), pred=new.tolist(), old=old.tolist(),
                                  err=error.tolist(), old_err=prior_error.tolist(), rot=rotation.tolist(), ade=float(error.mean())))
            clip = f"episode_{episode:03}"
            rms = np.sqrt(np.mean(np.square(np.concatenate([p["err"] for p in paths]))))
            expected = model["test"]["relative"]["156"]["by_episode"][str(episode)]["position_mm"]["rmse"]
            np.testing.assert_allclose(rms, expected, atol=1e-5, rtol=1e-6)
            payload = dict(id=episode, clip=clip, n=len(ids), q=q, palms=palms, timing=timing, paths=paths, scene=scene,
                           goal=paths[-1]["gt"][-1], ade=float(np.mean(np.concatenate([p["err"] for p in paths]))))
            add(f"{clip}/replay.json", json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
            episodes.append(dict(id=episode, clip=clip, observations=len(ids), depth_frames=sum(t["depth"] for t in timing)))
            covered += len(ids)
    if covered != model["rows"]["test"]:
        raise ValueError(f"Viewer sample count differs from the test split for {name}")
    add("scene.json", json.dumps(scene).encode())
    add("summary.json", json.dumps(dict(episodes=episodes, joint_names=joint_names, horizon=10, seconds=1,
                                       hand=hand, palm_link=palm_link, masks=not is_cup)).encode())
    html = (base / "index.html").read_text()
    label = LABELS[name]
    hand_label = "左" if hand == 1 else "右"
    substitutions = {
        "ヤカン把持位置 |": f"{label} |", "ヤカンの把持位置":label,
        "左掌のオープンループ評価　·　yakancatch":"相対掌DPのオープンループ比較",
        "左掌":f"{hand_label}掌", "左手首":f"{hand_label}手首",
        "ヤカンマスク":"対象マスク", "position_predictions.csv":"waypoints.csv",
        '<option value="blank">':'<option value="blank" selected>',
        "マスクを隠したDP":"現行DP（絶対掌）", "DPの予測地点":"再学習DP（相対掌）",
        "教師の把持地点":"録画で通った経路", f"実測{hand_label}掌から教師まで":"予測経路の平均誤差",
        '<section class="chartCard">':'<div class="controls"><label>予測点 <input id="lead" type="range" min="1" max="10" value="5"></label><b id="leadTime"></b></div><section class="chartCard">',
        "収録時刻 s":"予測時間 s",
    }
    for old, new in substitutions.items():
        html = html.replace(old, new)
    if is_cup:
        html = html.replace('<label><input id="mask"', '<label hidden><input id="mask"')
    html = re.sub(r'<link rel="stylesheet".*?</script>', lambda _: "<style>"+(base/"style.css").read_text()+"</style>",
                  html, count=1, flags=re.S)
    html = html.replace('<script type="module" src="viewer.js"></script>',
                        "<script>window.recordedFiles="+json.dumps(assets, separators=(",", ":"))+
                        "</script><script>"+script.replace("</script", r"<\/script")+"</script>")
    out = run / f"open-loop-{name}.html"
    out.write_text(html)
    print(name, covered, "synced observations", sum(e["depth_frames"] for e in episodes), "depth frames", out)
    return episodes


def overview(run, models, episodes):
    rows = []
    for name, model in models.items():
        scores = [model["test"][key]["156"] for key in ("baseline", "relative")]
        first, whole = (" → ".join(f'{s[key]["position_mm"]["rmse"]:.2f}' for s in scores)
                        for key in ("first", "all"))
        rows.append(f'<tr><th><a href="open-loop-{escape(name)}.html">{LABELS[name]}</a></th>'
                    f'<td>{len(episodes[name])}</td><td>{model["rows"]["test"]}</td>'
                    f'<td>{first}</td><td>{whole}</td></tr>')
    page = """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>手首DPのオープンループ評価</title>
<style>
body{margin:2rem auto;padding:0 1rem;max-width:54rem;font:16px/1.6 system-ui;color:#172538}
table{width:100%;border-collapse:collapse}
td,th{padding:.5rem;text-align:right;border-bottom:1px solid #cfd8e0}
th:first-child{text-align:left}
a{color:#075985}
</style>
<h1>手首DPのオープンループ評価</h1>
<p>同じ未学習の記録を入力し、各観測の実測掌を基準に現行版と相対入力版を比較。位置は固定seed 156のRMSE。</p>
<table><thead><tr><th>モデルと3D表示</th><th>記録</th><th>観測</th>
<th>0.1秒先 mm</th><th>全有効点 mm</th></tr></thead><tbody>"""
    page += "".join(rows)
    page += """</tbody></table>
<p><a href="report.md">評価レポート</a> · <a href="summary.json">集計JSON</a> ·
<a href="position_predictions.csv">経路点CSV</a></p></html>"""
    (run / "index.html").write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--platform", type=Path, default=Path.home()/"kaina-policy-platform")
    args = parser.parse_args()
    base = args.platform / "outputs/visualizations/yakancatch_umi_15cm_open_loop/site"
    models = read(args.run / "summary.json")["models"]
    with TemporaryDirectory() as stage:
        script = bundle(args.platform, base, Path(stage))
        episodes = {name:export(args.platform, args.run, name, model, base, script) for name, model in models.items()}
    (args.run / "overlay-verification.json").write_text(json.dumps(episodes, indent=2) + "\n")
    overview(args.run, models, episodes)


if __name__ == "__main__":
    main()
