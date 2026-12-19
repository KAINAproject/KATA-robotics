"""Build a self-contained v4 robot/wrist/point-cloud viewer for validation and test."""

import base64
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from common import DIRS, ROOT, read
from PIL import Image

names = {"chasen": "茶筅", "kettle": "やかん", "chakin": "茶巾", "caddy": "棗"}
src = Path(__file__).parent
node = (
    ROOT.parent / "kaina-policy-platform/foxglove/inference-control-panel/node_modules"
)
robot = ROOT / "runs/vgm-vs-20261216/site/robot.json"
joint_names = read(robot)["jointNames"]


def encode(rgb):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, format="JPEG", quality=76)
    return base64.b64encode(b.getvalue()).decode()


scenes = []
for split in ["test", "dev"]:
    for r in read(Path(split) / "gate.json"):
        key = r["key"]
        name, ep = key.split("-")
        run = ROOT / "runs" / DIRS[name]
        assert read(run / "dataset/manifest.json")["joint_order"] == joint_names
        a = np.load(Path(split) / (key + "-all.npz"))
        s = slice(1, int(a["preclose"]))
        d = np.load(run / f"dataset/{ep}.npz")
        w = np.load(Path("wrist") / (key + ".npz"))
        rot = d["axes"]
        c = d["origin"]
        xyz = lambda x, rot=rot, c=c: (x * 0.001 @ rot.T + c).round(7).tolist()
        cloud = np.rint(d["point_cloud"][s] * 1000).astype("<i2")
        cut = r["switch"].get("25", {}).get("i", 0) - 1
        choice = read(Path("frozen.json"))["switch_model"][name]
        points = {k: xyz(a[k][s]) for k in ("hold", "memory", "guided4", "dp3_4")}
        scenes.append(
            dict(
                **points,
                key=key,
                split=split,
                name=names[name],
                hand=int(name == "kettle"),
                ep=ep,
                cut=cut,
                q=d["q"][s].round(7).tolist(),
                goal=xyz(a["target"]),
                vs=xyz(a[choice][s]),
                floor=float(a["floor"]) / 1000,
                mount=np.load(run / "geometry.npz")["mount"].tolist(),
                c=c.tolist(),
                R=rot.tolist(),
                pts=base64.b64encode(cloud.tobytes()).decode(),
                t=((d["timestamp_ns"][s] - d["timestamp_ns"][1]) * 1e-9)
                .round(4)
                .tolist(),
                img=[
                    encode(im) if t else "" for im, t in zip(w["rgb"][s], w["stamp"][s])
                ],
            )
        )
subprocess.run(
    [
        node / "@esbuild/linux-arm64/bin/esbuild",
        src / "viewer.js",
        "--bundle",
        "--minify",
        "--alias:three=" + str(node / "three"),
        "--outfile=bundle.js",
    ],
    check=True,
)
html = (
    (src / "viewer.html")
    .read_text()
    .replace("/*SCENES*/", json.dumps(scenes, allow_nan=False))
    .replace("/*ROBOT*/", robot.read_text())
    .replace("/*APP*/", Path("bundle.js").read_text())
)
Path("viewer.html").write_text(html)
