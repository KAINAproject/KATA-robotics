"""Build the tea scene in KATA's native right-shoulder frame (metres)."""

import base64
import gzip
import io
import json
from pathlib import Path
import re
import tempfile
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh

from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES
from tools.reference_ee_kinematics import EE_LINKS, V4_URDF, model_contract

MODELS = Path("/models")
LIBRARY = Path("/kata/library")
MASSES = {
    "tea_bowl": 0.24,
    "black_bowl": 0.45,
    "kettle": 0.8,
    "tea_cloth": 0.018,
    "tea_whisk": 0.025,
    "tea_caddy": 0.08,
    "gotoku": 0.4,
    "whisk_rest": 0.08,
}
TOOLS = {"right-cup": "tea_bowl", "left-cup": "tea_bowl", "kettle": "kettle", "chakin": "tea_cloth"}


def vec(x):
    return " ".join(f"{n:.10g}" for n in x)


def child(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def png(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def robot_xml():
    # The meshes bundled for Foxglove already have their STL millimetres converted to metres.
    text = Path("/robotAsset.ts").read_text()
    encoded = re.search(r'ROBOT_ASSET_GZIP\s*=\s*"([A-Za-z0-9+/=]+)"', text)[1]
    geometry = json.loads(gzip.decompress(base64.b64decode(encoded)))["meshes"]
    urdf = ET.parse(V4_URDF).getroot()
    files = {}
    for mesh in urdf.iter("mesh"):
        name = Path(mesh.get("filename")).name
        mesh.set("filename", name)
        mesh.set("scale", "1 1 1")
        if name not in files:
            part = geometry[name]
            vertices = np.reshape(part["positions"], (-1, 3))
            faces = np.reshape(part["indices"], (-1, 3))
            files[name] = trimesh.Trimesh(vertices, faces, process=False).export(file_type="stl")
    options = urdf.find("mujoco")
    if options is None:
        options = child(urdf, "mujoco")
    compiler = options.find("compiler")
    if compiler is None:
        compiler = child(options, "compiler")
    compiler.attrib.update(fusestatic="false", discardvisual="true", balanceinertia="true")
    model = mujoco.MjModel.from_xml_string(ET.tostring(urdf, encoding="unicode"), files)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "robot.xml")
        mujoco.mj_saveLastXML(path, model)
        root = ET.parse(path).getroot()
    return root, files


def tool_mesh(ident, size, files, asset):
    (glb,) = MODELS.glob("SAM3D_*_" + ident + ".glb")
    mesh = trimesh.load(glb, force="scene", process=False).to_geometry()
    # Match Foxglove's Y-up -> Z-up conversion, centring and footprint scaling.
    p = np.array(mesh.vertices[:, [0, 2, 1]], copy=True)
    p[:, 1] *= -1
    p -= (p.max(axis=0) + p.min(axis=0)) / 2
    extent = np.ptp(p, axis=0)
    scale = max(size[:2]) / max(extent[:2])
    p *= [scale, scale, size[2] / extent[2]]
    faces = np.asarray(mesh.faces)
    colors = np.asarray(mesh.visual.vertex_colors)[:, :3][faces].mean(axis=1).astype(np.uint8)
    # A texel per triangle retains the scan's vertex colours in MuJoCo's OBJ renderer.
    width = int(np.ceil(np.sqrt(len(faces))))
    atlas = np.zeros((width * width, 3), np.uint8)
    atlas[: len(colors)] = colors
    atlas = atlas.reshape(width, width, 3).repeat(2, axis=0).repeat(2, axis=1)
    files[ident + ".png"] = png(atlas)
    buf = io.StringIO()
    np.savetxt(buf, p, fmt="v %.8f %.8f %.8f")
    index = np.arange(len(faces))
    uv = np.stack(((index % width + 0.5) / width, 1 - (index // width + 0.5) / width), axis=1)
    np.savetxt(buf, uv, fmt="vt %.7f %.7f")
    for n, (a, b, c) in enumerate(faces + 1, 1):
        buf.write(f"f {a}/{n} {b}/{n} {c}/{n}\n")
    files[ident + ".obj"] = buf.getvalue().encode()
    child(asset, "mesh", name=ident, file=ident + ".obj")
    child(asset, "texture", name=ident, type="2d", file=ident + ".png")
    child(asset, "material", name=ident, texture=ident, specular=".12", shininess=".12")
    return p


def add_tool(world, asset, obj, offset, files):
    ident = obj["id"]
    size = np.asarray(obj["model_size_m"])
    points = tool_mesh(ident, size, files, asset)
    q = np.asarray(obj["orientation_xyzw"])[[3, 0, 1, 2]]
    body = child(world, "body", name=ident, pos=vec(np.asarray(obj["position_m"]) + offset), quat=vec(q))
    child(body, "freejoint", name=ident + "_free")
    mass = MASSES[ident]
    xx, yy, zz = np.ptp(points, axis=0) ** 2
    child(
        body,
        "inertial",
        pos="0 0 0",
        mass=mass,
        diaginertia=vec(mass * np.array([yy + zz, xx + zz, xx + yy]) / 12),
    )
    child(
        body,
        "geom",
        name=ident + "_visual",
        type="mesh",
        mesh=ident,
        material=ident,
        contype=0,
        conaffinity=0,
        group=0,
    )
    collision = dict(group=3, contype=4, conaffinity=7, friction=".9 .008 .001", condim=4)
    rx, ry, h = np.ptp(points, axis=0) / 2
    if ident in ("tea_bowl", "black_bowl"):
        # Convex pieces retain the opening so the fingers can reach inside the bowl.
        child(
            body,
            "geom",
            type="cylinder",
            pos=vec([0, 0, -h + 0.003]),
            size=vec([min(rx, ry) * 0.55, 0.003]),
            **collision,
        )
        pieces = 18
        for i in range(pieces):
            angles = np.array([i, i + 1]) * 2 * np.pi / pieces
            ring = np.stack([np.cos(angles) * rx, np.sin(angles) * ry], axis=1)
            vertices = [
                [x * s, y * s, z] for z, s in [(-h, 0.55), (-h, 0.47), (h, 1), (h, 0.92)] for x, y in ring
            ]
            name = f"{ident}_wall_{i}"
            child(asset, "mesh", name=name, vertex=vec(np.ravel(vertices)))
            child(body, "geom", type="mesh", mesh=name, **collision)
    elif ident == "kettle":
        child(
            body,
            "geom",
            type="cylinder",
            pos=vec([0, 0, -0.90 * h]),
            size=vec([min(rx, ry) * 0.54, 0.1 * h]),
            **collision,
        )
        child(
            body,
            "geom",
            type="ellipsoid",
            pos=vec([0, 0, -0.35 * h]),
            size=vec([rx * 0.83, ry * 0.83, 0.65 * h]),
            **collision,
        )
        top = points[points[:, 2] > 0.30 * h, :2]
        center = top.mean(axis=0)
        axis = np.linalg.svd(top - center, full_matrices=False)[2][0]
        width = np.ptp((top - center) @ axis) / 2
        theta = np.linspace(0, np.pi, 11)
        arch = np.column_stack(
            (center + np.outer(np.cos(theta) * width, axis), h * (0.05 + 0.89 * np.sin(theta)))
        )
        for a, b in zip(arch, arch[1:]):
            child(body, "geom", type="capsule", size=".005", fromto=vec([*a, *b]), **collision)
    else:
        child(body, "geom", type="mesh", mesh=ident, **collision)


def scene_objects(config, frame):
    with gzip.open(LIBRARY / "operator-tools/sadocomplete.tracks.json.gz", "rt") as stream:
        track = json.load(stream)
    rec = track["recording"]
    assert rec["frame"] == config["ee_frame"] and rec["episode"] == config["reference"]["episode"]
    time_ns = rec["origin_ns"] + round(frame * 1e9 / rec["fps"])
    stamps = [int(row[0]) for row in track["samples"]]
    index = max(0, int(np.searchsorted(stamps, time_ns, side="right")) - 1)
    return track["samples"][index]


def build(config, frame, target, offset, wrist):
    root, files = robot_xml()
    asset, world = root.find("asset"), root.find("worldbody")
    opt = root.find("option")
    if opt is None:
        opt = child(root, "option")
    opt.attrib.update(timestep=".002", integrator="implicitfast", gravity="0 0 -9.81")
    for body in world.iter("body"):
        body.set("gravcomp", "1")
    for g in world.iter("geom"):
        g.attrib.update(contype="1", conaffinity="4", group="0", rgba=".57 .63 .69 1")
    aliases, _ = model_contract()
    arms = {
        aliases[n] for n in list(KAINA_POLICY_JOINT_NAMES)[:7] + list(KAINA_POLICY_JOINT_NAMES)[19:26]
    }
    actuators = child(root, "actuator")
    for j in world.iter("joint"):
        name = j.get("name")
        arm = name in arms
        j.attrib.update(armature=".02" if arm else ".001", damping="1" if arm else ".04")
        child(
            actuators,
            "position",
            name=name,
            joint=name,
            kp="850" if arm else "5",
            kv="37" if arm else ".16",
        )
    ref = json.loads(Path("/reference/reference.json").read_bytes())
    table = np.array(ref["anchors"]["table"])
    quat = Rotation.from_matrix(table[:3, :3]).as_quat()[[3, 0, 1, 2]]
    desk = child(world, "body", name="table", pos=vec(table[:3, 3]), quat=vec(quat))
    files["tatami.png"] = png(np.array(Image.open(MODELS / "tatami.jpg").convert("RGB")))
    child(asset, "texture", name="mat", type="2d", file="tatami.png")
    child(asset, "material", name="mat", texture="mat", specular=".05")
    child(
        desk,
        "geom",
        type="box",
        pos="0 0 -.0125",
        size=".30 .45 .0125",
        material="mat",
        contype=2,
        conaffinity=5,
    )
    for x in (-0.27, 0.27):
        for y in (-0.42, 0.42):
            child(
                desk,
                "geom",
                type="box",
                pos=vec([x, y, -0.32]),
                size=".018 .018 .30",
                rgba=".56 .61 .65 1",
                contype=2,
                conaffinity=5,
            )
    child(world, "light", pos=".6 -.45 1.15", dir="-.15 .15 -1", diffuse=".85 .85 .85", castshadow="true")
    child(world, "light", pos="-.6 .45 .7", dir=".4 -.1 -1", diffuse=".45 .45 .45", castshadow="false")
    visual = child(root, "visual")
    child(visual, "global", offwidth=800, offheight=600)
    child(visual, "map", znear=".001")
    child(visual, "headlight", ambient=".4 .4 .4", diffuse=".45 .45 .45", specular=".1 .1 .1")
    child(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        width=256,
        height=1536,
        rgb1=".14 .19 .22",
        rgb2=".33 .36 .38",
    )
    for side, link in zip(("right", "left"), EE_LINKS):
        body = world.find(f".//body[@name='{link}']")
        mount = wrist[side]
        horizontal = json.loads(Path("/reference/visual_servo_dp/camera.json").read_bytes())[
            "rectified_horizontal_fov_degrees"
        ]
        fovy = np.rad2deg(2 * np.arctan(np.tan(np.deg2rad(horizontal / 2)) * 360 / 640))
        child(
            body,
            "camera",
            name=side + "_wrist",
            pos=vec(mount["pos"]),
            quat=vec(mount["quat_wxyz"]),
            fovy=fovy,
        )
    stamp, objects = scene_objects(config, frame)
    ident = TOOLS[target]
    if not any(o["id"] == ident for o in objects):
        raise ValueError(f"{ident} is missing from the recorded scene at frame {frame}")
    for obj in objects:
        add_tool(world, asset, obj, offset if obj["id"] == ident else np.zeros(3), files)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), files)
    return model, dict(scene_stamp=stamp, objects=[o["id"] for o in objects], table=table.tolist())
