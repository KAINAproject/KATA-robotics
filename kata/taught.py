"""Load pinned teaching trajectories and wrist observations."""
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path("/sadocomplete")
SCHEMA = "kata-taught-reference-v1"


def checked(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Teaching asset checksum differs: {path.name}")
    return path


def caddy_asset(name):
    if Path(name).name != name:
        raise ValueError("Invalid caddy reference filename")
    return Path(__file__).resolve().parents[1] / "library" / "references" / "sadocomplete-caddy" / name


def ceremony_caddy_reference(config):
    rule = json.loads(checked(caddy_asset("manifest.json"), config["caddy_reference_sha256"]).read_bytes())
    if (rule["reference_sha256"] != config["reference"]["bundle_sha256"] or rule["ee_frame"] != config["ee_frame"]
            or rule["approach_frame"] != config["caddy_grasp"]["first_frame"]):
        raise ValueError("Caddy reference differs from the selected teaching")
    return rule


def caddy_reference(config):
    rule = ceremony_caddy_reference(config)
    source = next((s for s in config.get("recorded_sections", ()) if s.get("caddy_pick")), None)
    if source is None:
        return rule
    recording = {"reference": source}
    info = bundle(recording)
    path = checked(bundle_root(recording) / "grasp.json", info["sha256"]["grasp.json"])
    grasp = json.loads(path.read_bytes())
    frames = {tick: frame for frame, tick in source["frame_pairs"]}
    tick = grasp["grasp_source_frame"]
    source_time = info["origin_ns"] + round(tick * 1e9 / info["fps"])
    if (source["frame_pairs"][0] != [rule["approach_frame"], 0]
            or source["frame_pairs"][-1] != [rule["carry_frame"], info["frames"] - 1]
            or tick not in frames or not 0 < tick < info["frames"] - 1 or source["blend_out_frames"] != 0
            or info["source_topic"] != "/joint_states" or grasp["grasp_mcap_sha256"] not in info["parts"]
            or (grasp["session"], grasp["episode"]) != (info["session"], info["episode"])
            or source["side"] != rule["side"] or any(grasp[k] != rule[k] for k in ("side", "landmark", "ee_frame"))
            or abs(grasp["grasp_joint_state_ns"] - source_time) > 1e9 / info["fps"]):
        raise ValueError("棗の蓋・指閉じの実測と把持用の録画区間が一致しません")
    return {**rule, **grasp, "grasp_frame": frames[tick]}


@lru_cache(maxsize=8)
def bowl_policy(checksum):
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Invalid bowl policy deployment checksum")
    refs = Path(__file__).resolve().parents[1] / "library/references"
    return json.loads(checked(refs / f"bowl-policy-{checksum[:12]}.json", checksum).read_bytes())


def grasp_profile(config, mode):
    if "grasps" not in config:
        return config
    selected = config["grasps"]
    if mode != "live":
        if not config.get("grasp_predictions_sha256"):
            return config
        from .grasp_geometry import geometry
        selected = geometry(ROOT, config["measured_grasps_sha256"])["grasps"]
    grasps = {name: dict(spec, **spec.get("live_checkpoint", {})) if name in selected else spec
              for name, spec in config["grasps"].items()}
    if mode == "live" and (pin := config.get("live_bowl_policy_sha256")):
        checkpoint = bowl_policy(pin)["checkpoint"]
        for name in ("right-cup", "left-cup"):
            if name in grasps:
                grasps[name] = {**grasps[name], **checkpoint, "bowl_policy_sha256": pin}
    return dict(config, grasps=grasps)


def grasp_prediction_reference(config, name, spec):
    """Load the model's recorded predictions at measured positions along the approach."""
    if pin := spec.get("bowl_policy_sha256"):
        data = bowl_policy(pin)["teaching_predictions"]
    else:
        path = Path(__file__).resolve().parents[1] / "library/references/sadocomplete-grasp-predictions.json"
        checksum = config["grasp_predictions_sha256"]
        versioned = path.with_name(f"{path.stem}-{checksum[:12]}.json")
        data = json.loads(checked(versioned if versioned.is_file() else path, checksum).read_bytes())
    row = data["grasps"][name]
    if (data["measured_grasps_sha256"] != config["measured_grasps_sha256"] or data["ee_frame"] != config["ee_frame"]
            or data["encoder_sha256"] != config["encoder_sha256"] or row["frame"] != spec["grasp_frame"]
            or any(row[k] != spec[k] for k in ("checkpoint_sha256", "mask_sha256", "wrist_sha256"))):
        raise ValueError("Grasp prediction reference belongs to a different policy or teaching")
    palms = np.array([s["palm_xyz_m"] for s in row["samples"]])
    corrections = np.asarray(spec["grasp_xyz_m"]) - np.array([s["predicted_xyz_m"] for s in row["samples"]])
    if (palms.ndim != 2 or len(palms) < 2 or palms.shape[1] != 3 or corrections.shape != palms.shape
            or not np.isfinite([palms, corrections]).all()):
        raise ValueError("Invalid measured grasp prediction")
    return palms, corrections


def grasp_prediction_bias(reference, palm_at_recording):
    """Interpolate the recorded bias at the closest point on the demonstrated palm path."""
    palms, corrections = reference
    spans = np.diff(palms, axis=0)
    length_sq = np.einsum("ij,ij->i", spans, spans)
    progress = np.clip(np.sum((palm_at_recording - palms[:-1])*spans, axis=1) / np.maximum(length_sq, 1e-18), 0, 1)
    closest = palms[:-1] + progress[:, None]*spans
    i = np.argmin(np.linalg.norm(closest - palm_at_recording, axis=1))
    return corrections[i] + progress[i]*(corrections[i+1]-corrections[i])


def grasp_checkpoint(name, spec):
    filename = spec.get("checkpoint_file", name + "-path.pt")
    suffix = "-goal.pt" if spec.get("action_target") == "final_grasp_xyz_in_latest_palm" else "-path.pt"
    if Path(filename).name != filename or not filename.endswith(suffix):
        raise ValueError("Invalid grasp checkpoint filename")
    return ROOT / filename


def alternate_grasp(spec, center):
    """Choose the closest demonstrated initial object placement, with ties going to the main teaching."""
    other = spec.get("alternate_grasp")
    if other is not None:
        center = np.asarray(center, dtype=float)
        if np.linalg.norm(center-other["object_xyz_m"]) < np.linalg.norm(center-spec["reference_object_xyz_m"]):
            return other
    return None


def grasp_depth_xyz(config, name, spec, observation, run_id):
    """Validate the run-scoped depth anchor shared by the approach and the grasp."""
    from .detection import ObservationUnavailable
    from .grasp_geometry import DEPTH_LANDMARKS, GRASP_NAMES
    shot = observation or {}
    quality = shot.get("quality", {})
    region = quality.get("startup_region", {})
    projected = (name == "kensui" and name in config.get("recorded_height_targets", ())
                 and shot.get("source") == "fixed_rgb_plane" and shot.get("height_source") == "teaching"
                 and shot.get("selection") in {"initial", "initial_fallback"}
                 and quality.get("rim_method") == "projected_bowl_outline"
                 and region.get("target") == name and region.get("run_id") == run_id
                 and all(k in region and region[k] == shot.get(k) for k in ("sequence", "session_id", "monotonic_ns", "timestamp_ns")))
    if (not observation or observation.get("target") != name or observation.get("landmark") != DEPTH_LANDMARKS[name]
            or not (observation.get("source") == "fixed_depth" or projected)
            or observation.get("camera") != "d435" or observation.get("run_id") != run_id
            or observation.get("frame") != config["ee_frame"] or observation.get("side") != spec["side"]
            or not observation.get("session_id") or observation.get("sequence", 0) < 1):
        raise ObservationUnavailable(f"今回の把持に対応するD435の{GRASP_NAMES[name]}位置がありません")
    live = np.asarray(observation.get("xyz_m"), dtype=float)
    if live.shape != (3,) or not np.isfinite(live).all() or projected and live[2] != quality.get("plane_z_m"):
        raise ObservationUnavailable(f"{GRASP_NAMES[name]}の深度座標が不正です")
    return live


def validate_initial_kensui(config, run_id, initial, after_ns, recheck):
    from .detection import ObservationUnavailable
    grasp_depth_xyz(config, "kensui", {"side": "left"}, initial, run_id)
    if (initial.get("selection") != "initial" or initial["session_id"] != recheck.get("session_id")
            or not 0 < initial.get("monotonic_ns", 0) <= after_ns < recheck.get("monotonic_ns", 0)
            or initial["sequence"] >= recheck.get("sequence", 0)):
        raise ObservationUnavailable("開始時の建水と再観測のD435セッション・時刻が一致しません")


def confirm_kensui_fallback(config, run_id, initial, region, shot, after_ns):
    from .detection import ObservationUnavailable
    recheck = shot.get("recheck", {})
    if initial is None:
        # An earlier startup survey may have persisted just its Qwen box. Perception can project that exact receipt.
        quality = shot.get("quality", {})
        if not region or shot.get("source") != "fixed_rgb_plane" or quality.get("startup_region") != region:
            raise ObservationUnavailable("湯捨て・把持に渡された建水の開始画像が一致しません")
        initial = {k:v for k,v in shot.items() if k != "recheck"}
        initial["selection"] = "initial"
    validate_initial_kensui(config, run_id, initial, after_ns, recheck)
    if shot != dict(initial, selection="initial_fallback", recheck=recheck):
        raise ObservationUnavailable("湯捨て・把持に渡された建水の位置が開始時の観測と一致しません")


def tool_identity(name):
    from .grasp_geometry import DEPTH_LANDMARKS
    if name in {"right-cup", "left-cup"}:
        return "bowl", name.split("-")[0], "bowl_center"
    side = "left" if name in {"kensui", "kettle"} else "right"
    return name, side, DEPTH_LANDMARKS[name]


def motion_anchor_xyz(config, name, measured, reference):
    """Select motion coordinates after the depth measurement has been validated."""
    xyz = np.array(measured, dtype=float)
    if name in config.get("recorded_height_targets", ()):
        xyz[2] = reference[2]
    return xyz


def with_recorded_height(config, name, shot, reference):
    if name not in config.get("recorded_height_targets", ()):
        return shot
    from .detection import ObservationUnavailable
    measured = np.asarray(shot.get("measured_xyz_m", shot["xyz_m"]), dtype=float)
    if measured.shape != (3,) or not np.isfinite(measured).all():
        raise ObservationUnavailable("道具のD435深度座標が不正です")
    xyz = motion_anchor_xyz(config, name, measured, reference)
    result = dict(shot, xyz_m=xyz.tolist(), height_source="teaching")
    if shot.get("source") != "fixed_rgb_plane":
        result["measured_xyz_m"] = measured.tolist()
    return result


def validate_initial_tool(config, name, run_id, saved, after_ns, recheck):
    from .detection import ObservationUnavailable
    from .grasp_geometry import FIXED_BOWL_SOURCES
    target, side, landmark = tool_identity(name)
    xyz = np.asarray((saved or {}).get("xyz_m"), dtype=float)
    sources = FIXED_BOWL_SOURCES if target == "bowl" else {"fixed_depth"}
    if (not saved or saved.get("target") != target or saved.get("side") != side or saved.get("landmark") != landmark
            or saved.get("run_id") != run_id or saved.get("frame") != config["ee_frame"] or saved.get("camera") != "d435"
            or saved.get("source") not in sources or saved.get("selection") != "initial"
            or xyz.shape != (3,) or not np.isfinite(xyz).all()
            or not saved.get("session_id") or saved["session_id"] != recheck.get("session_id")
            or not 0 < saved.get("monotonic_ns", 0) <= after_ns < recheck.get("monotonic_ns", 0)
            or not 0 < saved.get("sequence", 0) < recheck.get("sequence", 0)):
        raise ObservationUnavailable("開始時の道具と再観測の対象・座標系・D435セッション・時刻が一致しません")


def needs_bowl_rim(config):
    rule = config.get("chasen_placement", {})
    return rule.get("material") == "plastic" and "reference_bowl_center" not in rule


def tool_observation_cutoff(job, sent_ns):
    # Rehearsals evaluate the startup image. A physical movement requires a later image.
    return 0 if getattr(job, "uses_startup_scene", False) is True else sent_ns


def observe_tool(job, config, name, after_ns, **options):
    from .detection import ObservationUnavailable
    from .grasp_geometry import GRASP_NAMES, grasp_window
    target, side, _ = tool_identity(name)
    after_ns = tool_observation_cutoff(job, after_ns)
    if target in {"caddy", "kensui"}:
        args = dict(after_ns=after_ns)
    else:
        args = dict(target=name)
    args.update(options)
    saved = None
    if "initial_tools" in job["inputs"]:
        saved = job["inputs"]["initial_tools"].get(target)
        if saved and (saved.get("side") != side or options.get("allow_contents") and
                      needs_bowl_rim(config) and not saved.get("quality", {}).get("opening")):
            saved = None
        args.update(scene_recheck=True, after_ns=after_ns)
        if saved:
            args["initial_tool"] = saved
        region = job["inputs"].get("initial_tool_regions", {}).get(target)
        if region and region.get("run_id") == job["run_id"] and region.get("target") == target:
            args["initial_region"] = region
    route = "utensil" if target in {"chasen", "chakin"} else target
    shot = job.ask("observe-grasp-" + route, **args)
    if shot.get("selection") == "initial_fallback":
        if name == "kensui":
            confirm_kensui_fallback(config, job["run_id"], saved, args.get("initial_region"), shot, after_ns)
        else:
            recheck = shot.get("recheck", {})
            validate_initial_tool(config, name, job["run_id"], saved, after_ns, recheck)
            if shot != dict(saved, selection="initial_fallback", recheck=recheck):
                raise ObservationUnavailable("道具の開始時の実測値が一致しません")
    elif shot.get("monotonic_ns", 0) <= after_ns:
        label = GRASP_NAMES.get(name, "茶碗")
        raise ObservationUnavailable(f"今回の所作に対応する{label}の新しいD435深度を取得できませんでした")
    if name in {"kettle", "caddy", "chasen"} and name in config.get("recorded_height_targets", ()):
        if name == "caddy":
            spec = caddy_reference(config)
            reference = spec["lid_xyz_m"]
        else:
            spec = grasp_window(grasp_profile(config, "live"), name, ROOT)
            reference = spec["reference_object_xyz_m"]
        grasp_depth_xyz(config, name, spec, shot, job["run_id"])
        return with_recorded_height(config, name, shot, reference)
    return shot


def object_offset(config, name, spec, observation, run_id):
    from .detection import ObservationUnavailable
    from .grasp_geometry import GRASP_NAMES
    live = grasp_depth_xyz(config, name, spec, observation, run_id)
    reference = np.asarray(spec["reference_object_xyz_m"], dtype=float)
    if reference.shape != (3,) or not np.isfinite(reference).all():
        raise ObservationUnavailable(f"{GRASP_NAMES[name]}の深度座標が不正です")
    if name == "chasen":
        if config.get("recorded_grasp", {}).get("use_recorded_grasp_position"):
            return np.zeros(3)
        live = motion_anchor_xyz(config, name, live, reference)
        live = live + np.array([config.get("recorded_grasp", {}).get("observed_chasen_forward_bias_m", 0.), 0., 0.])
    other = alternate_grasp(spec, live)
    if other is not None:
        return live - other["object_xyz_m"] + np.asarray(other["grasp_xyz_m"]) - spec["grasp_xyz_m"]
    return live - reference


def bundle_root(config):
    name = config["reference"].get("library_bundle")
    if name is None:
        return ROOT
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid teaching bundle name")
    return Path(__file__).resolve().parents[1] / "library" / "references" / name


@lru_cache(maxsize=8)
def manifest(checksum, root=None):
    return json.loads(checked((root or ROOT) / "manifest.json", checksum).read_bytes())


def bundle(config):
    ref = config["reference"]
    info = manifest(ref["bundle_sha256"], bundle_root(config))
    if any(ref[key] != info[key] for key in ("session", "episode", "fps")):
        raise ValueError("Profile and teaching episode differ")
    return info


@lru_cache(maxsize=8)
def arrays(name, checksum, root=None):
    with np.load(checked((root or ROOT) / name, checksum), allow_pickle=False) as archive:
        values = {k: archive[k] for k in archive.files}
    for value in values.values():
        value.setflags(write=False)
    return values


def asset(config, name):
    return arrays(name, bundle(config)["sha256"][name], bundle_root(config))


def whisk_placement_landmarks(config):
    rule = config["chasen_placement"]
    source = rule["reference"]
    recording = {"reference": source}
    info = bundle(recording)
    path = checked(bundle_root(recording) / "placement.json", rule["landmarks_sha256"])
    data = json.loads(path.read_bytes())
    frames = dict(source["frame_pairs"])
    if (data["session"] != info["session"] or data["episode"] != info["episode"]
            or data["mcap_sha256"] not in info["parts"] or data["ee_frame"] != config["ee_frame"]
            or source["side"] != "right" or (min(frames), max(frames)) != (rule["first_frame"], rule["last_frame"])):
        raise ValueError("茶筅設置の深度観測と関節実測の出典が一致しません")
    for name, key in (("bowl", "bowl_observe_frame"), ("approach", "whisk_observe_frame"), ("release", "release_frame")):
        tick = frames[rule[key]]
        if abs((data[name]["stamp_ns"] - info["origin_ns"])*source["fps"] - tick*10**9) > 10**9:
            raise ValueError("茶筅設置の深度画像と関節実測が同期していません")
    if "reference_bowl_center" in rule:
        center = rule["reference_bowl_center"]
        xyz = np.asarray(center.get("xyz_m"), dtype=float)
        if (center.get("mcap_sha256") != data["mcap_sha256"] or center.get("stamp_ns") != data["bowl"]["stamp_ns"]
                or xyz.shape != (3,) or not np.isfinite(xyz).all()):
            raise ValueError("茶筅を置く基準の茶碗中心が教示画像と一致しません")
    return data


def kensui_pour_reference(config, source, *, pickup=False):
    ref = {"reference": source}
    info = bundle(ref)
    rule, filename = ("kensui_pick", "grasp-rim.json") if pickup else ("kensui_pour", "pour.json")
    data = json.loads(checked(bundle_root(ref) / filename, source[rule]["landmarks_sha256"]).read_bytes())
    sensor = json.loads((bundle_root(ref).parents[1] / "cup-grasp-d435.json").read_bytes())
    if ((data["session"], data["episode"], data["source_topic"]) != (info["session"], info["episode"], "/joint_states")
            or info["source_topic"] != "/joint_states" or source["side"] not in ("left", "both")
            or data["ee_frame"] != config["ee_frame"] or data["mount_sha256"] != sensor["mount_sha256"]
            or data["landmark"] != "rim_center"):
        raise ValueError("湯捨ての建水と左手先の録画または座標系が一致しません")
    for row in data["observations"]:
        when = info["origin_ns"] + round(row["source_frame"] * 1e9 / info["fps"])
        if row["mcap_sha256"] not in info["parts"] or not 0 <= row["depth_stamp_ns"]-when <= 100_000_000:
            raise ValueError("湯捨ての録画と建水の深度時刻が一致しません")
    centers = np.asarray([s["rim_xyz_m"] for s in data["observations"]])
    if (centers.shape != (5 if pickup else 3, 3) or not np.isfinite(centers).all()
            or np.max(np.linalg.norm(centers[:, None]-centers, axis=2)) > .01):
        raise ValueError("録画で建水の縁の中心を確認できません")
    return np.median(centers, axis=0)


def grasp_stamp(config, spec, frame):
    if source := spec.get("measured_reference"):
        ceremony, measured = np.asarray(source["frame_pairs"]).T
        frame = np.interp(frame, ceremony, measured)
        config = {"reference":source}
    info = bundle(config)
    return info["origin_ns"] + round(1e9 * frame / info["fps"])


def prefix_manifest(config):
    prefix = config["trajectory_prefix"]
    root = bundle_root({"reference": prefix})
    info = manifest(prefix["bundle_sha256"], root)
    if (info["base_sha256"] != config["reference"]["bundle_sha256"]
            or info["ee_frame"] != config["ee_frame"]):
        raise ValueError("Trajectory prefix belongs to a different teaching")
    return root, info


def nominal_kettle_offset(config):
    if "trajectory_prefix" not in config:
        return np.zeros(3)
    _, info = prefix_manifest(config)
    offset = np.asarray(info["kettle_offset_m"], dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Invalid nominal kettle offset")
    return offset


def base_trajectory(config):
    """Assemble the underlying ceremony before applying whole recorded sections."""
    base = asset(config, "trajectory.npz")
    if "trajectory_prefix" in config:
        root, info = prefix_manifest(config)
        prefix = arrays("trajectory.npz", info["sha256"]["trajectory.npz"], root)
        last = info["last_frame"]
        commands = prefix["commands"]
        if (type(last) is not int or not 0 < last < len(base["commands"])-1
                or commands.shape != base["commands"][:last+1].shape or not np.isfinite(commands).all()
                or not np.array_equal(prefix["names"], base["names"])
                or not np.array_equal(prefix["time_s"], base["time_s"][:last+1])
                or not np.array_equal(commands[[0, -1]], base["commands"][[0, last]])):
            raise ValueError("Trajectory prefix differs from the ceremony clock or boundary poses")
        commands = np.concatenate((commands, base["commands"][last+1:]))
        commands.setflags(write=False)
        base = dict(base, commands=commands)
    elif source := config.get("grasps", {}).get("kettle", {}).get("arm_reference"):
        base = _measured_section(base, source, "left", include_fingers=False)
    if source := config.get("recorded_grasp"):
        if _continuous_whisk_recording(config):
            source = dict(source, blend_out_frames=0)
        base = _measured_section(base, source, source["side"], include_fingers=True)
    if source := config.get("caddy_arm_reference"):
        rule = ceremony_caddy_reference(config)
        info = bundle({"reference": source})
        if (info["caddy_reference_sha256"] != config["caddy_reference_sha256"]
                or info["source_topic"] != "/joint_states" or info["ee_frame"] != rule["ee_frame"]
                or info["grasp_joint_state_ns"] != rule["grasp_joint_state_ns"]
                or info["first_frame"] != rule["approach_frame"]
                or source["frame_pairs"] != [[info["first_frame"], 0], [info["last_frame"], info["frames"]-1]]):
            raise ValueError("棗の右腕実測軌道と蓋・把持点の教示が一致しません")
        base = _measured_section(base, source, rule["side"], include_fingers=False)
    return base


def trajectory(config):
    return with_recorded_sections(config, base_trajectory(config))


def _continuous_whisk_recording(config):
    pickup = config.get("recorded_grasp")
    place = config.get("chasen_placement", {}).get("reference")
    return (pickup and place and pickup["side"] == place["side"] and pickup["bundle_sha256"] == place["bundle_sha256"]
            and pickup["frame_pairs"][-1] == place["frame_pairs"][0])


def whisk_lift_reference(config):
    rule = config.get("chasen_placement", {})
    if "lift_start_tick" not in rule:
        return None
    source = rule["reference"]
    first = config["recorded_grasp"]["frame_pairs"][-2][0]
    return dict(source, frame_pairs=[[first, rule["lift_start_tick"]], source["frame_pairs"][0]],
                blend_in_frames=0, blend_out_frames=0)


def with_recorded_sections(config, base):
    previous_end = -1
    for source in config.get("recorded_sections", ()):
        first, last = source["frame_pairs"][0][0], source["frame_pairs"][-1][0]
        if first < previous_end:
            raise ValueError("Recorded ceremony sections overlap or are out of order")
        base = _measured_section(base, source, source["side"], include_fingers=True, recorded_timing=True)
        previous_end = last
    if source := config.get("chasen_placement", {}).get("reference"):
        whisk_placement_landmarks(config)
        if lift := whisk_lift_reference(config):
            base = _measured_section(base, dict(lift, blend_in_frames=24), "right",
                                     include_fingers=False, recorded_timing=True)
        if _continuous_whisk_recording(config):
            source = dict(source, blend_in_frames=0)
        base = _measured_section(base, source, source["side"], include_fingers=True, recorded_timing=True)
    if config.get("idle_fingers"):
        commands = base["commands"].copy()
        for rule in config["idle_fingers"]:
            span = slice(rule["first"], rule["last"] + 1)
            times = base["time_s"][span]
            # Ease in and out over 1.4 s on the retimed ceremony clock.
            # Hands already curled at home only need the outgoing transition.
            remaining = times[-1] - times
            if rule["first"] > 0:
                remaining = np.minimum(times - times[0], remaining)
            t = np.minimum(1., remaining / 1.4)
            weight = t * t * (3 - 2*t)
            joints, angles = idle_pose(base["names"], rule["side"], commands[0])
            rows = commands[span]
            # The recorded initial MPA opens and closes during the startup blend.
            # Join its final angle directly when releasing the initial pose.
            if rule.get("initial_release"):
                rows[:, joints[8:]] = rows[-1, joints[8:]]
            rows[:, joints] += weight[:, None] * (angles - rows[:, joints])
        commands.setflags(write=False)
        base = dict(base, commands=commands)
    return base


def idle_pose(names, side, home):
    # Slightly stronger curl toward the little finger. Hold the thumb in opposition with mild flexion.
    columns = list(names)
    joints = [columns.index(f"{side}_{finger}_{joint}")
              for finger in ("index", "middle", "ring", "pinky") for joint in ("mp", "pip")]
    joints.extend(columns.index(f"{side}_thumb_{joint}") for joint in ("mpa", "mpf", "pip"))
    angles = np.deg2rad([25, 32, 28, 37, 32, 42, 35, 45, 90, 30])
    # Both idle thumbs use the left home angle, independent of the active hand.
    return joints, np.append(angles, home[columns.index("left_thumb_pip")])


def _measured_joints(names, side, include_fingers):
    if side == "both" and include_fingers:
        return slice(0, 38)
    end_joint = "thumb_pip" if include_fingers else "wrist_yaw"
    joints = slice(names.index(side + "_shoulder_pitch"), names.index(side + "_" + end_joint) + 1)
    if len(names[joints]) != (19 if include_fingers else 7):
        raise ValueError("Measured teaching has a different joint order")
    return joints


def _interpolate_rows(query, axis, rows):
    return np.column_stack([np.interp(query, axis, joint) for joint in rows.T])


def measured_commands(source, frames):
    recording = asset({"reference": source}, "trajectory.npz")
    ceremony, measured = np.asarray(source["frame_pairs"]).T
    if frames[0] < ceremony[0] or frames[-1] > ceremony[-1]:
        raise ValueError("Requested frames exceed the measured teaching")
    ticks = np.interp(frames, ceremony, measured)
    return _interpolate_rows(ticks, np.arange(len(recording["commands"])), recording["commands"])


def _blend_weight(frames, first, last, source):
    entry, exit_frames = source["blend_in_frames"], source["blend_out_frames"]
    weight = np.ones(len(frames))
    if entry:
        weight = np.minimum(weight, (frames-first) / entry)
    if exit_frames:
        weight = np.minimum(weight, (last-frames) / exit_frames)
    return (weight**2 * (3 - 2*weight))[:, None]


def _cup_thumb(source, names, frames, commands):
    rule = source.get("left_cup_thumb_open")
    if rule is None:
        return
    begin, opened, release, end = (rule[k] for k in ("from_frame", "open_frame", "release_frame", "rejoin_frame"))
    angle = rule["angle_rad"]
    if not (source["frame_pairs"][0][0] <= begin < opened < release < end <= source["frame_pairs"][-1][0]
            and rule["joint"] == "left_thumb_mpa" and np.isfinite(angle) and abs(angle) <= np.pi):
        raise ValueError("Invalid measured left cup thumb interval or angle")
    weight = np.clip(np.minimum((frames-begin)/(opened-begin), (end-frames)/(end-release)), 0., 1.)
    thumb = commands[:, names.index("left_thumb_mpa")]
    weight = weight**2 * (3 - 2*weight)
    thumb[:] = (1-weight)*thumb + weight*angle


def _hold_left_cup(source, names, frames, path, commands):
    rule = source.get("left_cup_hold")
    if not rule:
        return
    grip, release, end = (rule[key] for key in ("grip_frame", "release_frame", "rejoin_frame"))
    if not 0 <= grip < release < end < len(commands):
        raise ValueError("Invalid left cup hold interval")
    fingers = [i for i, name in enumerate(names) if name.startswith(
        ("left_thumb_", "left_index_", "left_middle_", "left_ring_", "left_pinky_"))]
    rows = (frames >= grip) & (frames < end)
    weight = np.clip((frames[rows] - release) / (end - release), 0., 1.)[:, None]
    weight = weight**2 * (3 - 2*weight)
    region = np.ix_(rows, fingers)
    path[region] = (1 - weight)*commands[grip, fingers] + weight*path[region]


def _left_cup_index(source, recording, ticks, commands):
    rule = source.get("left_cup_index_follow_middle")
    if not rule:
        return
    knots = [rule[key] for key in ("start_sample", "follow_sample", "release_sample", "rejoin_sample")]
    weight = np.interp(ticks, knots, [0., 1., 1., 0.])
    weight = weight**2 * (3 - 2*weight)
    names = recording["names"].tolist()
    for joint in ("mp", "pip"):
        index = names.index("left_index_" + joint)
        middle = names.index("left_middle_" + joint)
        commands[:, index] = (1 - weight)*commands[:, index] + weight*commands[:, middle]


def _right_cup_fingers(source, recording, ticks, commands):
    rule = source.get("right_cup_finger_closure")
    if not rule:
        return
    start, closed, grip = (rule[key] for key in ("start_sample", "closed_sample", "grip_sample"))
    rows = (ticks >= start) & (ticks <= grip)
    prefixes = ("right_middle_", "right_ring_", "right_pinky_")
    if rule.get("include_index"):
        prefixes += ("right_index_",)
    columns = [i for i, name in enumerate(recording["names"]) if name.startswith(prefixes)]
    weight = np.clip((ticks[rows] - start) / (closed - start), 0., 1.)[:, None]
    weight = weight**2 * (3 - 2*weight)
    opened, curled = recording["commands"][np.ix_([start, grip], columns)]
    commands[np.ix_(rows, columns)] = (1-weight)*opened + weight*curled


def _advance_caddy_mpa(source, recording, ticks, joints, samples):
    if lead := source.get("caddy_mpa_open_lead_s"):
        joint = recording["names"].tolist().index("right_thumb_mpa")
        column = list(range(len(recording["names"]))[joints]).index(joint)
        # Shift only the recorded opening, between the two stationary plateaus.
        begin, end = source["caddy_mpa_open_samples"]
        lead_ticks = lead * source["fps"]
        opening = (ticks >= begin - lead_ticks) & (ticks <= end)
        samples[opening, column] = np.interp(np.minimum(ticks[opening] + lead_ticks, end),
                                             np.arange(len(recording["commands"])), recording["commands"][:, joint])


def recorded_playback(source, commands, first, last):
    """Keep every 50 Hz measured sample and the exact ceremony samples needed by the operator display."""
    recording = asset({"reference": source}, "trajectory.npz")
    joints = _measured_joints(recording["names"].tolist(), source["side"], True)
    ceremony, measured = np.asarray(source["frame_pairs"]).T
    frames = np.arange(first, last+1)
    knots = np.interp(frames, ceremony, measured)
    ticks = np.union1d(knots, np.arange(np.ceil(knots[0]), np.floor(knots[-1])+1))
    indices = np.searchsorted(ticks, knots)
    positions = np.interp(ticks, knots, frames)
    path = _interpolate_rows(positions, frames, commands[first:last+1])
    captured = _interpolate_rows(ticks, np.arange(len(recording["commands"])), recording["commands"][:, joints])
    _advance_caddy_mpa(source, recording, ticks, joints, captured)
    begin, end = ceremony[[0, -1]]
    weight = _blend_weight(positions, begin, end, source)
    boundary = np.where((positions < begin + source["blend_in_frames"])[:, None], commands[begin, joints], commands[end, joints])
    path[:, joints] = (1 - weight) * boundary + weight * captured
    _cup_thumb(source, recording["names"].tolist(), positions, path)
    _right_cup_fingers(source, recording, ticks, path)
    _left_cup_index(source, recording, ticks, path)
    _hold_left_cup(source, recording["names"], positions, path, commands)
    # Both-hand recordings otherwise reopen the idle fingers between ceremony knots.
    for rule in source.get("idle_fingers", ()):
        mask = (positions >= rule["first"]) & (positions <= rule["last"])
        if mask.any():
            idle, _ = idle_pose(recording["names"], rule["side"], commands[0])
            path[np.ix_(mask, idle)] = _interpolate_rows(positions[mask], frames, commands[first:last+1, idle])
    path[indices] = commands[first:last+1]
    if source.get("caddy_pick") and last == end:
        # The pick ends with its measured grip. The same frame in the full
        # ceremony is also used to start a standalone placement.
        path[-1, joints] = captured[-1]
    return path, (ticks - ticks[0]) / source["fps"], indices


def _measured_section(base, source, side, *, include_fingers, recorded_timing=False):
    recording = asset({"reference": source}, "trajectory.npz")
    if not np.array_equal(recording["names"], base["names"]):
        raise ValueError("Measured teaching has a different joint order")
    joints = _measured_joints(base["names"].tolist(), side, include_fingers)
    pairs = np.asarray(source["frame_pairs"])
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 2
            or not np.issubdtype(pairs.dtype, np.integer) or np.any(np.diff(pairs, axis=0) <= 0)):
        raise ValueError("Expected ordered ceremony and recording frame pairs")
    ceremony, measured = pairs.T
    first, last = ceremony[[0, -1]]
    blend_in, blend_out = source["blend_in_frames"], source["blend_out_frames"]
    if (not 0 <= first < last < len(base["commands"]) or not 0 <= measured[0] < measured[-1] < len(recording["commands"])
            or min(blend_in, blend_out) < 0 or blend_in + blend_out > last - first):
        raise ValueError("Measured teaching exceeds a recording or blend interval")
    frames = np.arange(first, last + 1)
    source_frames = np.interp(frames, ceremony, measured)
    source_axis = np.arange(len(recording["commands"]))
    replacement = _interpolate_rows(source_frames, source_axis, recording["commands"][:, joints])
    _advance_caddy_mpa(source, recording, source_frames, joints, replacement)
    weight = _blend_weight(frames, first, last, source)
    commands = base["commands"].copy()
    section = commands[first:last+1, joints]
    if include_fingers:
        # Join the adjacent action poses without mixing the old finger closure
        # back into the measured grip when it is already holding the object.
        section[:blend_in] = section[0]
        if blend_out:
            section[-blend_out:] = section[-1]
    section[:] = (1 - weight) * section + weight * replacement
    if source.get("caddy_pick"):
        # A standalone carry starts at the ceremony pose. The pick plays its own
        # measured terminal pose at this shared frame and hands off its receipt.
        section[-1] = base["commands"][last, joints]
    _right_cup_fingers(source, recording, source_frames, commands[first:last+1])
    _left_cup_index(source, recording, source_frames, commands[first:last+1])
    _cup_thumb(source, base["names"].tolist(), frames, commands[first:last+1])
    _hold_left_cup(source, base["names"], frames, commands[first:last+1], commands)
    commands.setflags(write=False)
    result = dict(base, commands=commands)
    if recorded_timing:
        # Preserve action frame numbers while replaying each measured interval at its recorded pace.
        times = base["time_s"].copy()
        local = np.interp(source_frames, source_axis, recording["time_s"])
        times[first:last+1] = times[first] + (local - local[0])
        times[last+1:] += times[last] - base["time_s"][last]
        times.setflags(write=False)
        result["time_s"] = times
    return result
