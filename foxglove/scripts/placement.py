"""Freeze v3.1 training origins and their D435 color projections for the offline extension."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "やかん": "yakan-dp3", "棗": "caddy-dp3", "茶筅": "chasen-closure",
    "茶巾": "chakin-dp3", "茶碗・右": "CupCatchRealRight-dp3-ee-xyz",
    "茶碗・左": "CupCatchRealLeft-dp3-balanced-ee-xyz",
}


def read(path):
    return json.loads(path.read_bytes())


def tray_centers():
    import cv2
    from mcap.reader import make_reader
    from kata.tool_tracking import caddy_tray_center

    folder = ROOT / "runs/caddy-dp3"
    manifest = read(folder / "dataset/manifest.json")
    recordings = Path(manifest["source"]).parent
    size = read(ROOT / "library/operator-tools/catalog.json")["round_tray"]["size_m"]
    with np.load(folder / "geometry.npz") as geometry:
        mount = geometry["mount"]
        rays = geometry["rays"] @ mount[:3, :3]
    for row in manifest["episodes"]:
        if row["split"] != "train":
            continue
        with np.load(folder / "cache" / f"{row['episode']}.npz") as cache:
            plane = dict(normal=cache["normal"], plane_offset=float(cache["offset"]))
        segment = row["source"]
        with (recordings / segment / f"{segment}.mcap").open("rb") as stream:
            stamp = row["reference_ns"]
            frames = make_reader(stream).iter_messages(topics=["/camera/center/rgb"], start_time=stamp, end_time=stamp+1)
            msg = next(frames)[2]
            jpeg = msg.data.index(b"\xff\xd8\xff")
            image = cv2.imdecode(np.frombuffer(msg.data, np.uint8, offset=jpeg), cv2.IMREAD_COLOR)
            center = caddy_tray_center(image[::2, ::2], rays, mount, plane, size)
            if center is not None:
                yield center


def generate():
    ref = ROOT / "assets/reference"
    camera = read(ref / "d435_mount.json")["camera"]
    if camera["yawDeg"] or camera["rollDeg"]:
        raise ValueError("Expected fixed forward-facing mount")
    angle = np.deg2rad(camera["downDeg"])
    c, s = np.cos(angle), np.sin(angle)
    table = np.array(read(ref / "reference.json")["anchors"]["table"])
    runs = ROOT / "runs"
    intr = read(runs / "yakan-dp3/dataset/manifest.json")["camera"]["calibration"]["color_intrinsics"]
    if any(intr["coeffs"]):
        raise ValueError("Expected undistorted color")

    def project(point):
        x, y, z = point - camera["position"]
        depth = c*x - s*z
        if depth <= 0:
            raise ValueError("Behind D435")
        return [round(intr["ppx"] - intr["fx"]*y/depth, 2),
                round(intr["ppy"] - intr["fy"]*(s*x+c*z)/depth, 2)]

    targets = []
    for name, source in SOURCES.items():
        folder = runs / source / "dataset"
        origins = []
        for row in read(folder / "manifest.json")["episodes"]:
            if row["split"] == "train":
                with np.load(folder / f"{row['episode']}.npz") as data:
                    origins.append(data["origin"])
        if not origins or not np.isfinite(origins).all():
            raise ValueError(source)
        center = np.median(origins, axis=0)
        foot = center.copy()
        normal = table[:3, 2]
        foot[2] -= (foot - table[:3, 3]) @ normal / normal[2]
        targets.append(dict(name=name, source=source, count=len(origins), xyz=center.round(7).tolist(),
                            center=project(center), table=project(foot)))
    trays = list(tray_centers())
    if not trays or not np.isfinite(trays).all():
        raise ValueError("Missing tray centers")
    center = np.median(trays, axis=0)
    foot = center.copy()
    foot[2] -= (foot - table[:3, 3]) @ normal / normal[2]
    radius = read(ROOT / "library/operator-tools/catalog.json")["round_tray"]["size_m"][0] / 2
    rim = [project(center + radius * (table[:3, :2] @ [np.cos(a), np.sin(a)]))
           for a in np.linspace(0, 2*np.pi, 64, endpoint=False)]
    targets.append(dict(name="丸盆", source="caddy-dp3", count=len(trays), xyz=center.round(7).tolist(),
                        center=project(center), table=project(foot),
                        rim="M" + " ".join(f"{x},{y}" for x, y in rim) + "Z"))
    return dict(width=intr["width"], height=intr["height"], targets=targets)


if __name__ == "__main__":
    (ROOT / "foxglove/src/placement.json").write_text(json.dumps(generate(), ensure_ascii=False, indent=2) + "\n")
