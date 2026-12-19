"""Recover causal wrist images and check current DP3 contracts in the training image."""

import json
import os
import platform
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from common import DIRS, ROOT, config, read, sha
from rosbags.rosbag2 import Reader

from kata.recorded_grasps import KAINA_POLICY_JOINT_NAMES, Ros2CdrCodec, checked


def extract(item):
    name, row, source = item
    key = f"{name}-{row['episode']}"
    dest = Path("wrist") / (key + ".npz")
    base = ROOT / "runs" / DIRS[name]
    ds = base / "dataset" / f"{row['episode']}.npz"
    t = np.load(ds)["timestamp_ns"]
    path = Path("/recordings") / source / row["source"]
    checked(next(path.glob("*.mcap")), row["sha256"])
    topic = "/camera/wrist/" + ("left" if name == "kettle" else "right") + "/rgb"
    codec = Ros2CdrCodec()
    images = {}
    with Reader(path) as bag:
        channels = [c for c in bag.connections if c.topic == topic]
        assert channels, (path, topic)
        for c, stamp, msg in bag.messages(
            channels, start=int(t[0]) - 150000000, stop=int(t[-1]) + 1
        ):
            images[stamp] = codec.deserialize_compressed_image(msg)["data"]
    times = np.array(sorted(images), dtype=np.int64)
    idx = np.searchsorted(times, t, side="right") - 1
    rgb = np.zeros((len(t), 144, 256, 3), np.uint8)
    stamps = np.zeros_like(t)
    for i, j in enumerate(idx):
        if j < 0 or t[i] - times[j] > 75000000:
            continue
        im = cv2.imdecode(np.frombuffer(images[times[j]], np.uint8), cv2.IMREAD_COLOR)
        rgb[i] = cv2.resize(im, (256, 144), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        stamps[i] = times[j]
    np.savez(dest, rgb=rgb, stamp=stamps, depth=t)
    print(key, len(t), int((stamps > 0).sum()), flush=True)
    return {
        "key": key,
        "source": row["sha256"],
        "dataset": sha(ds),
        "wrist": sha(dest),
        "split": row["split"],
        "valid": int((stamps > 0).sum()),
        "n": len(t),
        "cache": sha(base / "cache" / ds.name),
    }


if __name__ == "__main__":
    import torch

    cv2.setNumThreads(1)
    Path("wrist").mkdir(exist_ok=True)
    tasks = []
    meta = {}
    for name, run in DIRS.items():
        base = ROOT / "runs" / run
        manifest = base / "dataset/manifest.json"
        m = read(manifest)
        src = Path(m["source"]).parent.name
        source = Path("/recordings") / src / "manifest.json"
        assert sha(source) == m["hashes"]["manifest.json"]
        assert list(KAINA_POLICY_JOINT_NAMES) == m["joint_order"]
        rule = config[name + "_dp3"]
        ck = checked(ROOT / "assets/sadocomplete" / rule["checkpoint"], rule["sha256"])
        net = torch.load(ck, map_location="cpu", weights_only=True)
        assert net["config"]["contract"] == m and net["config"][
            "manifest_sha256"
        ] == sha(manifest)
        assert net["epoch"] == rule["epoch"]
        rows = m["episodes"]
        assert len(rows) == len({r["episode"] for r in rows})
        meta[name] = {
            "run": run,
            "manifest": sha(manifest),
            "ckpt": rule["sha256"],
            "epoch": net["epoch"],
            "split": {
                s: [r["episode"] for r in rows if r["split"] == s]
                for s in ["train", "validation", "test"]
            },
        }
        for r in rows:
            assert any(
                s["sha256"] == r["sha256"] and s["episode_index"] == r["episode"]
                for s in read(source)["segments"]
            )
            tasks.append((name, r, src))
    assert len({r["sha256"] for _, r, _ in tasks}) == len(tasks)
    with Pool(4) as pool:
        entries = pool.map(extract, tasks, chunksize=1)
    Path("input.json").write_text(
        json.dumps(
            {
                "runs": meta,
                "entries": entries,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "opencv": cv2.__version__,
                "git": os.environ["SOURCE_GIT"],
                "dirty": os.environ["SOURCE_DIRTY"],
                "image": os.environ["IMAGE_ID"],
                "extract": sha(Path(__file__)),
            },
            indent=2,
        )
    )
