"""Replan a palm-local path during a taught pre-grasp window."""
import base64
from itertools import combinations, count
from math import dist
from time import monotonic, monotonic_ns
import zlib

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from policies.reference_replay.pick_place_phases import FPS, interpolate_pose
from policies.reference_replay.pinocchio_ik import ARM_INDICES, TablePinocchioIK
from policies.wrist_dp.anchor_grasp_io import BOWL_IN_PALM, OBJECT_POSITION_POSES, FINAL_GRASP_XYZ, anchor_grasp_io
from policies.wrist_dp.ee_mask_resnet import precision_context
from policies.wrist_dp.yakancatch_left_path import gemini_rgb_features, load_path

from kata import taught
from kata.detection import GraspNotConverged, ObservationUnavailable
from kata.grasp_geometry import DEPTH_LANDMARKS, FIXED_BOWL_SOURCES, GRASP_NAMES, GraspConvergence, check_reference_grasp, grasp_window, next_grasp_waypoint, object_position_source
from kata.grasp_geometry import bowl_kinematics
from kata.modules import step_dir, write
from kata.motion_client import RemoteMotion
from . import cup_wrist, preview, taught_replay
from .artifacts import boundary_result, save_arrays


def wrist_mask_encoder(visual, encoder_config, side):
    camera = "wrist_" + side
    transform = visual.key_transform_map[camera]
    if type(transform[-1]).__name__ != "ImageNetNormalization":
        raise ValueError("Unexpected pretrained wrist normalization")
    preprocess = nn.Sequential(*list(transform.children())[:-1])
    backbone = visual.key_model_map[camera]
    mean = torch.tensor([.485,.456,.406], device="cuda").view(1,3,1,1)
    std = torch.tensor([.229,.224,.225], device="cuda").view(1,3,1,1)

    def encode(masks):
        plane = F.interpolate(masks.float(), size=(512,512), mode="nearest")
        rgb = plane.expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
        with precision_context(encoder_config):
            return backbone((preprocess(rgb)-mean)/std).float()
    return encode


def unpack_grasp_masks(encoded_masks):
    masks = []
    for encoded in encoded_masks:
        decoder = zlib.decompressobj()
        packed = decoder.decompress(base64.b64decode(encoded, validate=True), 224*392//8 + 1)
        if len(packed) != 224*392//8 or not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid grasp mask length")
        masks.append(np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(224,392))
    if len(masks) != 2:
        raise ValueError("Expected two grasp masks")
    return masks


class CapturedPath:
    """Keep the fixed 2-frame encoder and eight DDIM steps on the inference worker."""
    def __init__(self, model, visual, encoder_config):
        # The captured graph reuses the encoder's normalization buffers on every inference.
        self.encode_masks = wrist_mask_encoder(visual, encoder_config, model.grasp_side)
        self.model = model
        self.visual, self.encoder_config = visual, encoder_config
        self.scene_features = torch.zeros((2, 512), device="cuda") if model.scene_camera else None
        self.masks = torch.zeros((2,1,224,392), device="cuda", dtype=torch.uint8)
        self.state = torch.zeros((1,2,model.state_dim), device="cuda")
        self.grasp_offset = torch.zeros((1,1,3), device="cuda") if model.reference_grasp_offset is not None else None
        self.noise = torch.randn((1, model.horizon, model.action_dim), generator=torch.Generator().manual_seed(156)).cuda()

        def compute():
            features = self.encode_masks(self.masks)
            if self.scene_features is not None:
                features = torch.cat((features, self.scene_features), dim=-1)
            return self.model.sample_with_noise(features[None], self.state, self.noise, grasp_offset=self.grasp_offset)[0]

        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                compute()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = compute()

    def predict(self, masks, palms, scene_images=None, *, bowl_xyz=None):
        if (self.scene_features is None) != (scene_images is None):
            raise ValueError("External camera images must match the grasp checkpoint")
        with torch.cuda.stream(self.stream):
            if self.scene_features is not None:
                self.scene_features.copy_(gemini_rgb_features(self.visual, self.encoder_config, scene_images))
            self.masks.copy_(torch.from_numpy(np.stack(masks)[:, None]))
            self.state.copy_(torch.from_numpy(self.model.state_features(palms, bowl_xyz)[None]))
            if self.grasp_offset is not None:
                self.grasp_offset.copy_(torch.from_numpy(self.model.grasp_offset_in_palm(palms)[None]))
            self.graph.replay()
            return self.output.cpu().numpy()


class GraspPolicies:
    def __init__(self, visual, encoder_config, encoder_sha256):
        self.visual = visual
        self.encoder_config = encoder_config
        self.encoder_sha256 = encoder_sha256
        self.models = {}

    @torch.inference_mode()
    def prepare(self, config, name):
        spec = config["grasps"][name]
        if config["encoder_sha256"] != self.encoder_sha256:
            raise ValueError("Grasp encoder identity differs")
        side = spec["side"]
        horizon = spec.get("horizon", anchor_grasp_io(side)["output_shape"][0])
        scene_camera = spec.get("scene_camera")
        observation_pose = spec.get("observation_pose")
        action_target = spec.get("action_target", "future_palm_path")
        key = (name, spec["checkpoint_sha256"], side, horizon, scene_camera, observation_pose, action_target, spec.get("pickup_skill"))
        if key not in self.models:
            path = taught.checked(taught.grasp_checkpoint(name, spec), spec["checkpoint_sha256"])
            model = load_path(path)
            if getattr(model, "ee_kinematics", None) is not None and model.ee_kinematics != bowl_kinematics():
                raise ValueError("Grasp checkpoint and runtime use different palm kinematics")
            if getattr(model, "bowl_offsets", None) is not None:
                model.select_bowl_task(spec.get("pickup_skill") or name)
            if spec.get("pickup_skill") != getattr(model, "pickup_skill", None):
                raise ValueError("Wrong dedicated pickup checkpoint")
            if model.grasp_side != side or model.horizon != horizon or model.action_target != action_target:
                raise ValueError("Wrong grasp side, action target or prediction horizon")
            if observation_pose is not None and model.observation_pose != observation_pose:
                raise ValueError("Grasp checkpoint uses a different palm observation frame")
            if model.scene_camera != scene_camera:
                raise ValueError("Grasp checkpoint uses a different external camera")
            if model.observation_pose in OBJECT_POSITION_POSES:
                mask_name = name if name in DEPTH_LANDMARKS else "cup"
                encoding = f"rectified_binary_{mask_name}_mask"
                if model.wrist_encoding != encoding or model.ablate_bowl_position or observation_pose != model.observation_pose:
                    raise ValueError("Expected the grasp target's binary wrist mask and D435 XYZ")
            self.models[key] = CapturedPath(model, self.visual, self.encoder_config)
        return self.models[key]

    @torch.inference_mode()
    def predict(self, config, name, observation, palms):
        spec = config["grasps"][name]
        if (observation["target"] != name or observation["side"] != spec["side"]
                or observation["mask_sha256"] != spec["mask_sha256"]):
            raise ValueError("Grasp target, camera or mask identity differs")
        stamps = observation["stamps"]
        if len(stamps) != 2 or not 75_000_000 <= stamps[1]-stamps[0] <= 125_000_000:
            raise ValueError("Expected two grasp observations 75–125 ms apart")
        masks = unpack_grasp_masks(observation["masks"])
        scene_images = None
        scene = observation.get("scene")
        camera = spec.get("scene_camera")
        if camera is not None:
            if scene is None or scene["camera"] != camera:
                raise ObservationUnavailable(f"{camera}の同期画像がありません")
            scene_stamps = scene["stamps"]
            if (len(scene_stamps) != 2 or scene_stamps[0] >= scene_stamps[1]
                    or any(abs(a - b) > 50_000_000 for a, b in zip(scene_stamps, stamps))
                    or len(scene["images"]) != 2):
                raise ValueError("Expected two external RGB images within 50 ms of the respective wrist images")
            scene_images = [base64.b64decode(jpeg, validate=True) for jpeg in scene["images"]]
        bowl_xyz = None
        if spec.get("observation_pose") in OBJECT_POSITION_POSES:
            object_anchor = spec["observation_pose"] != BOWL_IN_PALM
            bowl = observation.get(name if object_anchor else "bowl")
            if not bowl or bowl.get("camera") != "d435" or bowl.get("frame") != config["ee_frame"]:
                raise ObservationUnavailable("D435の対象位置を掌と同じ基準座標で取得できませんでした")
            if object_anchor and (bowl.get("target") != name or bowl.get("landmark") != DEPTH_LANDMARKS[name]
                                  or object_position_source(spec) != "fixed_depth"):
                raise ValueError("Expected the matching depth landmark measured before this approach")
            if object_position_source(spec) in FIXED_BOWL_SOURCES:
                xyz = np.asarray(bowl["xyz_m"], dtype=float)
                if (bowl.get("source") != object_position_source(spec) or bowl.get("side") != spec["side"]
                        or not bowl.get("session_id") or bowl.get("sequence", 0) < 1
                        or not 0 < bowl["monotonic_ns"] <= stamps[0] or xyz.shape != (3,) or not np.isfinite(xyz).all()):
                    raise ValueError("Expected a matching fixed D435 observation preceding both wrist exposures")
                # Both observation slots use the same physical target in the latest measured palm frame.
                bowl_xyz = np.stack((xyz, xyz))
            else:
                times, sequences = bowl["stamps"], bowl["sequences"]
                if (len(times) != 2 or not 0 < times[0] < times[1] or len(sequences) != 2
                        or not 0 < sequences[0] < sequences[1] or not bowl["session_id"]
                        or any(not 0 <= wrist - exposure <= 50_000_000 for wrist, exposure in zip(stamps, times))):
                    raise ValueError("Expected distinct causal D435 exposures within 50 ms of each wrist frame")
                bowl_xyz = bowl["xyz_m"]
        return self.predict_masks(config, name, masks, palms, scene_images=scene_images, bowl_xyz=bowl_xyz)

    @torch.inference_mode()
    def predict_masks(self, config, name, masks, palms, *, scene_images=None, bowl_xyz=None):
        """Predict from wrist masks and the checkpoint's measured observation."""
        captured = self.prepare(config, name)
        path = captured.predict(masks, palms, scene_images, bowl_xyz=bowl_xyz)
        if path.shape != (captured.model.horizon, captured.model.action_dim) or not np.isfinite(path).all():
            raise ValueError("Unexpected palm-local grasp prediction")
        return path


def root_path(palm, waypoints):
    delta = np.broadcast_to(np.eye(4), (len(waypoints), 4, 4)).copy()
    delta[:, :3, 3] = waypoints[:, :3]
    delta[:, :3, :3] = Rotation.from_rotvec(waypoints[:, 3:]).as_matrix()
    return palm @ delta


def final_position_goal(palm, predicted, taught_pose):
    """Use the predicted grasp XYZ in the latest palm frame and the taught orientation."""
    if predicted.shape != (1, 3) or not np.isfinite(predicted).all():
        raise ValueError("Expected one finite final grasp XYZ in the latest palm frame")
    goal = taught_pose.copy()
    goal[:3, 3] = palm[:3, 3] + palm[:3, :3] @ predicted[0]
    return goal


def prediction_window(rooted, rule):
    """Compare successive final grasp targets in the common robot frame."""
    required = rule["samples"]
    tolerance = rule["max_spread_m"]
    if type(required) is not int or required < 2 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid grasp prediction stability window")
    recent = [goals[0, :3, 3] for goals in rooted[-required:]]
    spread = max((dist(a, b) for a, b in combinations(recent, 2)), default=0.)
    return dict(prediction_samples=len(recent), prediction_spread_m=spread,
                predictions_stable=len(recent) == required and spread <= tolerance)


def measured_grasp_pose(config, spec, solver, hand, *, planned_palms=None):
    if "arm_reference" in spec or "measured_reference" in spec:
        frame = spec["grasp_frame"]
        if planned_palms is not None:
            return planned_palms[frame, hand].copy()
        return solver.forward(taught.trajectory(config)["commands"][frame])[hand]
    case = taught.arrays(spec["wrist_path"], spec["wrist_sha256"])
    stamps = case["stamps"]
    stamp = taught.bundle(config)["origin_ns"] + round(1e9 * spec["grasp_frame"] / config["reference"]["fps"])
    i = int(np.searchsorted(stamps, stamp))
    if i < len(stamps) and stamps[i] == stamp:
        q = case["joints"][i]
    else:
        if i == 0 or i == len(stamps) or stamps[i] - stamps[i-1] > 100_000_000:
            raise ValueError("Missing measured wrist pose at the taught grasp")
        fraction = (stamp - stamps[i-1]) / (stamps[i] - stamps[i-1])
        q = case["joints"][i-1] + fraction * (case["joints"][i] - case["joints"][i-1])
    return solver.forward(q)[hand]


def grasp_path_goals(palm, predicted, *, cup, entry_offset, tick, advance=False):
    if not cup or tick >= cup["entry_blend_frames"]:
        return root_path(palm, predicted)
    frame = tick + 1 + np.arange(len(predicted)) if advance else tick + 1
    t = np.minimum(1., frame / cup["entry_blend_frames"])
    base = interpolate_pose(entry_offset @ palm, palm, t*t*(3-2*t))
    return root_path(base, predicted)


def first_unreached_waypoint(goals, measured, commanded, ik):
    """Follow the forecast in order, accounting for a command still ahead of the measured palm."""
    poses = np.concatenate((measured[None], goals))
    distances = np.linalg.norm(poses[:, :3, 3] - commanded[:3, 3], axis=1)
    rotations = Rotation.from_matrix(poses[:, :3, :3] @ commanded[:3, :3].T).magnitude()
    errors = np.maximum(distances / ik["position_tolerance_m"], rotations / ik["rotation_tolerance_rad"])
    # When the palm is tracking the command, start with the first predicted point.
    # During tracking lag, resume at the closest pose to avoid commanding a step back.
    start = 1 if errors[0] <= 1. else max(1, int(np.argmin(errors)))
    return next((i - 1 for i in range(start, len(errors)) if errors[i] > 1.), None)


def grasp_waypoint(solver, reference, current, hand, palm, predicted, *, cup, entry_offset, tick, taught_pose=None):
    """Solve a final XYZ with the taught orientation, or a path waypoint with the entry blend."""
    if taught_pose is not None:
        goal = final_position_goal(palm, predicted, taught_pose)
    else:
        goal = grasp_path_goals(palm, predicted[:1], cup=cup, entry_offset=entry_offset, tick=tick)[0]
    return solve_grasp_goal(solver, reference, current, hand, goal, cup), goal


def solve_grasp_goal(solver, reference, current, hand, goal, cup):
    seed = reference.copy()
    seed[ARM_INDICES[hand]] = current[ARM_INDICES[hand]]
    command, _ = solver.solve(goal, reference, seed, hand)
    if cup and (not np.isfinite(command).all() or np.max(abs(command)) > 3.14):
        raise ValueError("Cup joint command is outside the robot command contract")
    return command


def timed_grasp_commands(solver, references, current, hand, goals, first, cup):
    """Keep each distinct IK knot at its forecast time and interpolate across sub-tolerance steps."""
    rows, times = [current], [0.]
    arm = ARM_INDICES[hand]
    for i in range(first, len(goals)):
        q = solve_grasp_goal(solver, references[i], rows[-1], hand, goals[i], cup)
        if i == len(goals) - 1 or not np.array_equal(q[arm], rows[-1][arm]):
            rows.append(q)
            times.append((i + 1) / FPS)
    return np.stack(rows), np.array(times)


def settled_grasp_command(motion, solver, hand, after_ns, config, goal, tolerance):
    """Confirm a full window of measured stillness after the acknowledged command."""
    receipt = motion.last_receipt
    sent = solver.forward(np.asarray(receipt["command"]))[hand, :3, 3]
    rules = dict(prediction_translation_m=.005, settled_spread_m=.005, settled_seconds=.3)
    rules.update(config.get("grasp_control", {}))
    limits = config["execution"]
    gate = GraspConvergence(dict(rules, settled_radius_m=tolerance), sent, limits["command_hz"])
    deadline = monotonic() + limits["settle_seconds"]
    stale_ns = limits["feedback_stale_seconds"] * 1e9
    after_ns = max(after_ns, receipt["sent_ns"])
    last_ns = after_ns
    while monotonic() < deadline:
        motion.check()
        sample = motion.job.ask("read-joints", history=True)
        for stamp, q in [*sample["history"], (sample["stamp"], sample["joints"])]:
            if last_ns < stamp <= sample["stamp"]:
                joints = np.asarray(q, float)
                if joints.shape != (38,) or not np.isfinite(joints).all():
                    raise ObservationUnavailable("把持の静止判定に使う関節実測が不正です")
                pose = solver.forward(joints)[hand]
                xyz = pose[:3, 3]
                settled = gate.update(stamp, xyz, rotation=pose[:3, :3])
                last_ns = stamp
        if last_ns > after_ns and 0 <= monotonic_ns() - last_ns <= stale_ns:
            preview.convergence(motion, last_ns, settled["distance_m"], tolerance, final=settled["converged"])
            if settled["converged"]:
                motion.check()
                warning = preview.residual_warning(motion, last_ns, "手首DP",
                    ("指令との差", settled["distance_m"]*1000, tolerance*1000, "mm"),
                    ("把持目標との差", dist(xyz, goal)*1000, tolerance*1000, "mm"))
                return dict(observed_ns=last_ns, measured_xyz_m=xyz.tolist(), stationary=True, warning=warning,
                            samples=settled["samples"], dwell_ns=settled["dwell_ns"],
                            converged=True, convergence_method="settled_tracking", hold_for_tracking=True,
                            sent_ns=receipt["sent_ns"], command_xyz_m=sent.tolist(), command_goal_error_m=dist(sent, goal),
                            tracking_error_m=settled["distance_m"], distance_m=settled["distance_m"])
        motion.stop.wait(.04)
    return None


def grasp(job, config, name, predict, stop):
    spec = grasp_window(config, name, taught.ROOT)
    side = spec["side"]
    hand = ("right", "left").index(side)
    first, rejoin = spec["start_frame"], spec["end_frame"]
    preclosure = spec.get("preclosure_frame", rejoin)
    live = job["mode"] == "live"
    rules = config.get("grasp_control")
    final_position = spec.get("action_target") == FINAL_GRASP_XYZ
    tracking_tolerance = spec.get("tracking_tolerance_m") if final_position and live else None
    if live and final_position and "anchor_tolerance_m" in spec:
        tracking_tolerance = min(tracking_tolerance or spec["anchor_tolerance_m"], spec["anchor_tolerance_m"])
    stability = spec.get("prediction_stability") if final_position else None
    if final_position:
        if not rules or not rules.get("replan_hz") or not live and "recorded_depth" not in spec:
            raise ValueError("A final grasp position requires the matching depth controller and observation")
        rules = dict(rules, prediction_translation_m=spec["goal_tolerance_m"],
                     replan_hz=spec.get("replan_hz", rules["replan_hz"]))
        if tracking_tolerance is not None and not (np.isfinite(tracking_tolerance) and tracking_tolerance > 0):
            raise ValueError("Invalid final grasp tracking tolerance")
        if not live:
            reference_tolerance = spec.get("reference_grasp_tolerance_m", rules["settled_radius_m"])
    fps = config["reference"]["fps"]
    horizon = spec.get("horizon", anchor_grasp_io(side)["output_shape"][0])
    replan_hz = rules.get("replan_hz") if live and rules else None
    if replan_hz is not None and not 1 <= replan_hz <= fps:
        raise ValueError("Grasp replan rate must be within the prediction horizon")
    replan_period = 1. / replan_hz if replan_hz is not None else None
    command_seconds = (spec.get("command_duration_s", replan_period) if live else 1./fps) if final_position else None
    if final_position and not (np.isfinite(command_seconds) and command_seconds > 0):
        raise ValueError("Invalid final-grasp interpolation duration")
    update_in_motion = live and final_position and command_seconds > replan_period
    command_steps = horizon
    if replan_hz is not None and horizon > fps:
        command_steps = int(fps / replan_hz)
    taught_target = spec["grasp_xyz_m"] if rules and not live else None
    gate = GraspConvergence(rules, taught_target, fps) if rules else None
    _, commands, _, nominal = taught_replay.load(job, config)
    cup = config["cup_pick"] if spec["policy"] == "cup_path" else None
    current = taught_replay.start_command(job, first)
    motion = RemoteMotion.for_skill(job, stop)
    wrist_rule = spec.get("measured_reference", {}).get("right_cup_wrist_yaw") if name == "right-cup" else None
    level_wrist = wrist_rule and "additional_degrees" not in wrist_rule
    ik = dict(config["ik"], rotation_tolerance_rad=.001) if level_wrist else config["ik"]
    solver = TablePinocchioIK(np.eye(4), ik)
    taught_pose = measured_grasp_pose(config, spec, solver, hand, planned_palms=nominal) if final_position else None
    bend_yaw = None
    if final_position and wrist_rule and "additional_degrees" in wrist_rule:
        grasp_joints = commands[spec["grasp_frame"]].copy()
        bend_yaw = cup_wrist.bent_angle(grasp_joints[cup_wrist.YAW], wrist_rule)
        grasp_joints[cup_wrist.YAW] = bend_yaw
        bent_orientation = solver.forward(grasp_joints)[hand, :3, :3]
    motion.last_receipt = job["inputs"]["last_motion_receipt"]
    after = motion.last_receipt["sent_ns"] if live else 0
    path_rows, rooted, stamps, issued = [], [], [], []
    targets, applied, inference_ms, measured_xyz = [], [], [], []
    scene_camera = spec.get("scene_camera")
    bowl_position = spec.get("observation_pose") in OBJECT_POSITION_POSES
    object_anchor = bowl_position and spec["observation_pose"] != BOWL_IN_PALM
    object_key = name if object_anchor else "bowl"
    depth_key = "fixed_" + object_key
    object_label = GRASP_NAMES.get(name, "茶碗")
    max_age_ns = spec.get("max_prediction_age_ms", config["cameras"]["max_age_ms"]) * 1_000_000 if live else None
    fixed_bowl = None
    reference_goal = None
    anchor_tolerance = spec.get("anchor_tolerance_m") if live and final_position else None
    prediction_reference = None
    biases = []
    if final_position and "measured_reference" in spec and config.get("grasp_predictions_sha256"):
        prediction_reference = taught.grasp_prediction_reference(config, name, spec)
    if (live or final_position) and object_position_source(spec) in FIXED_BOWL_SOURCES:
        if not live:
            info = taught.bundle({"reference":spec["measured_reference"]} if "measured_reference" in spec else config)
            shot = spec["recorded_depth"]
            expected = taught.grasp_stamp(config, spec, spec["approach_frame"])
            if (shot["mcap_sha256"] not in info["parts"] or not expected <= shot["depth_ns"] < expected+400_000_000
                    or shot["landmark"] != DEPTH_LANDMARKS.get(name, "bowl_center")):
                raise ValueError("Recorded pre-approach depth belongs to a different teaching")
            fixed_bowl = dict(target=object_key,landmark=shot["landmark"],source="fixed_depth",camera="d435",
                              frame=config["ee_frame"],side=side,run_id=job["run_id"],session_id=info["session"],
                              sequence=1,monotonic_ns=shot["depth_ns"],
                              xyz_m=spec["reference_object_xyz_m" if object_anchor else "reference_bowl_xyz_m"])
        elif object_position_source(spec) == "fixed_depth":
            fixed_bowl = job["inputs"].get(depth_key)
            if not fixed_bowl or not 0 < fixed_bowl["monotonic_ns"] <= after:
                raise ObservationUnavailable(f"接近前に測ったD435の{object_label}位置がありません")
        else:
            fixed_bowl = job.ask("observe-grasp-bowl", target=name)
        if (fixed_bowl.get("source") != object_position_source(spec)
                or fixed_bowl["run_id"] != job["run_id"] or fixed_bowl["side"] != side):
            raise ObservationUnavailable(f"今回の把持に対応するD435の{object_label}位置がありません")
        if final_position:
            xyz = (taught.grasp_depth_xyz(config, name, spec, fixed_bowl, job["run_id"]) if object_anchor
                   else np.asarray(fixed_bowl["xyz_m"], dtype=float))
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ObservationUnavailable(f"今回の{object_label}の深度座標が不正です")
            if not live or prediction_reference is not None or anchor_tolerance is not None:
                delta = (taught.object_offset(config, name, spec, fixed_bowl, job["run_id"]) if object_anchor
                         else xyz - np.asarray(spec["reference_bowl_xyz_m"]))
                reference_goal = np.asarray(spec["grasp_xyz_m"]) + delta
                if reference_goal.shape != (3,) or not np.isfinite(reference_goal).all():
                    raise ObservationUnavailable(f"教示と今回の{object_label}位置を照合できませんでした")
            alternate = taught.alternate_grasp(spec, xyz)
            if alternate is not None:
                taught_pose[:3,:3] = Rotation.from_quat(alternate["rotation_from_reference_xyzw"]).as_matrix() @ taught_pose[:3,:3]
        after = max(after, fixed_bowl["monotonic_ns"] + 125_000_000)
    wrist_plane = cup_wrist.table_plane(wrist_rule, fixed_bowl) if level_wrist and final_position else None
    scene_stamps, wrist_visibility = [], []
    bowl_centers = []
    checks, sample_stamps, sample_xyz, sample_offsets = [], [], [], [0]
    slot = monotonic()
    period = 1/fps
    pending = None
    tracked = None
    duration = arm_speed = 0.
    for frame in count(first):
        if gate is None and frame >= rejoin:
            break
        if gate and not live and frame > spec["recorded_until_frame"]:
            break
        stop.wait(max(0., slot-monotonic()))
        motion.check()
        if update_in_motion and pending is not None:
            completed = motion.poll_waypoint(pending)
            if completed is not None:
                motion.last_receipt = completed
                current = np.asarray(completed["command"])
                issued.append(current)
                after = max(after, completed["sent_ns"])
                pending = None
        if stability is None and pending is None and issued and tracking_tolerance is not None:
            # Judge the completed grasp command before acquiring another wrist prediction.
            tracked = settled_grasp_command(motion, solver, hand, after, config, applied[-1][:3, 3], tracking_tolerance)
            if tracked is None:
                raise ObservationUnavailable("把持指令後の新しい実測で掌の静止を確認できませんでした")
            break
        observation_start = monotonic()
        observed = job.ask("observe-grasp-wrist", target=name, frame=frame, after_ns=after)
        if fixed_bowl is not None:
            observed[object_key] = fixed_bowl
        if observed["observed_ns"] <= after or observed["stamps"][-1] != observed["observed_ns"]:
            raise ValueError("Grasp observation was already consumed")
        after = observed["observed_ns"]
        palms = np.stack([solver.forward(np.asarray(q))[hand] for q in observed["joints"]])
        if cup and frame == first:
            if not gate and np.linalg.norm(palms[-1,:3,3] - nominal[rejoin,hand,:3,3]) > cup["entry_radius_m"]:
                raise ValueError("茶碗の把持開始位置がDPの接近範囲外です")
            entry_offset = solver.forward(current)[hand] @ np.linalg.inv(palms[-1])
        started = monotonic()
        predicted = predict(config, name, observed, palms)
        inference_ms.append((monotonic() - started) * 1000)
        preview.mask_inputs(job, side, name, observed.get("masks"))
        path_rows.append(predicted)
        if prediction_reference is not None:
            # Apply the same root-frame correction in the current palm axes for both the IK goal and closure gate.
            bias = taught.grasp_prediction_bias(prediction_reference, palms[-1, :3, 3] - delta)
            predicted = predicted + bias @ palms[-1, :3, :3]
            biases.append(bias)
        if final_position:
            goal = final_position_goal(palms[-1], predicted, taught_pose)
            if anchor_tolerance is not None:
                # Allow a small visual adjustment around the depth-translated teaching.
                offset = goal[:3, 3] - reference_goal
                size = np.linalg.norm(offset)
                if size > anchor_tolerance / 2:
                    goal[:3, 3] = reference_goal + offset * (anchor_tolerance / 2 / size)
                    predicted = ((goal[:3, 3] - palms[-1, :3, 3]) @ palms[-1, :3, :3])[None]
            if bend_yaw is not None:
                goal[:3, :3] = bent_orientation
            elif wrist_plane:
                goal = cup_wrist.level_pose(goal, wrist_plane[0], wrist_plane[1], wrist_rule)
            goals = goal[None]
        else:
            goals = root_path(palms[-1], predicted)
        rooted.append(goals)
        stamps.append(observed["stamps"])
        if bowl_position:
            if fixed_bowl is None:
                scene_stamps.append(observed["bowl"]["stamps"])
                bowl_centers.append(observed["bowl"]["xyz_m"])
            wrist_visibility.append(observed["target_visible"])
        elif scene_camera:
            scene_stamps.append(observed["scene"]["stamps"])
            wrist_visibility.append(observed["target_visible"])
        xyz = palms[-1, :3, 3]
        measured_xyz.append(xyz)
        if live and monotonic_ns()-after > max_age_ns:
            raise ObservationUnavailable("把持推論中に手首観測の有効時間を超えました")
        path_extent = None
        hold_endpoint = False
        retarget_endpoint = False
        if gate:
            for stamp, joints in observed["settling_joints"] if frame > first else ():
                if stamp >= after:
                    raise ValueError("Settling measurement exceeds the evaluated wrist frame")
                pose = solver.forward(np.asarray(joints))[hand]
                position = pose[:3, 3]
                gate.observe(stamp, position, rotation=pose[:3, :3])
                sample_stamps.append(stamp)
                sample_xyz.append(position)
            if live:
                path_extent = float(np.linalg.norm(predicted[:, :3], axis=1).max())
            check = gate.update(after, xyz, predicted[0], path_extent_m=path_extent, rotation=palms[-1, :3, :3])
            if stability is not None:
                window = prediction_window(rooted, stability)
                check.update(window)
                # Use the requested planning history, but never wait for agreement between predictions.
                history_ready = window["prediction_samples"] >= stability["samples"]
                check["converged"] = check["converged"] and history_ready
                write(step_dir(job) / "prediction-stability.json",
                      dict(predictions=len(stamps), observed_ns=after, goal_xyz_m=goals[0,:3,3].tolist(),
                           required=stability, **window))
                if tracking_tolerance is not None and issued and pending is None:
                    latest = goals[0, :3, 3]
                    sent = solver.forward(current)[hand, :3, 3]
                    retarget_endpoint = dist(sent, latest) > stability["max_spread_m"]
                    hold_endpoint = not retarget_endpoint
                    if history_ready:
                        tracked = settled_grasp_command(motion, solver, hand, after, config, latest, tracking_tolerance)
                        if tracked is None:
                            raise ObservationUnavailable("把持指令後の新しい実測で掌の静止を確認できませんでした")
                        check["converged"] = True
            if final_position and not live:
                check = check_reference_grasp(check, xyz, reference_goal, reference_tolerance)
                check.update(hold_for_tracking=False, reference_grasp_tolerance_m=reference_tolerance)
            sample_stamps.append(after)
            sample_xyz.append(xyz)
            sample_offsets.append(len(sample_stamps))
            checks.append(check)
            if check["converged"]:
                if stability is not None:
                    preview.prediction(job, side, np.vstack([xyz, goals[0, :3, 3]]), after,
                                       reference_frame=min(frame, rejoin-1))
                break

        # Keep the fingers at the taught pre-grasp command during the approach.
        reference = commands[min(frame+1, preclosure)]
        blend = entry_offset if cup else None
        waypoint = 0
        if final_position:
            if hold_endpoint or (check["translation_m"] <= gate.translation and not retarget_endpoint):
                waypoint = None
        elif path_extent is not None and path_extent > gate.translation:
            blended = grasp_path_goals(palms[-1], predicted, cup=cup, entry_offset=blend, tick=frame-first)
            commanded = solver.forward(current)[hand, :3, 3]
            waypoint = next_grasp_waypoint(blended[:command_steps, :3, 3], commanded,
                                            config["ik"]["position_tolerance_m"])
        remaining = None
        if update_in_motion and pending is not None:
            # Solve the replacement from the joint command actually sent on the 50 Hz stream.
            receipt = motion.waypoint_receipt(pending, cut=waypoint is not None)
            motion.last_receipt = receipt
            current = np.asarray(receipt["command"])
            issued.append(current)
            pending = None
            remaining = duration - receipt["elapsed"]
            if waypoint is None or remaining <= 0:
                # Check fresh feedback at the completed endpoint before requesting another image.
                after = max(after, receipt["sent_ns"])
                continue
        if waypoint is not None:
            if final_position:
                goal = goals[0]
                if bend_yaw is not None:
                    # Solve the usual palm XYZ before setting the terminal wrist joint about the palm origin.
                    neutral_goal = goal.copy()
                    neutral_goal[:3, :3] = taught_pose[:3, :3]
                    seed = current.copy()
                    seed[cup_wrist.YAW] = reference[cup_wrist.YAW]
                    command = solve_grasp_goal(solver, reference, seed, hand, neutral_goal, cup)
                    command[cup_wrist.YAW] = bend_yaw
                    goal = goal.copy()
                    goal[:3, :3] = solver.forward(command)[hand, :3, :3]
                else:
                    command = solve_grasp_goal(solver, reference, current, hand, goal, cup)
            else:
                command, goal = grasp_waypoint(solver, reference, current, hand, palms[-1],
                                              predicted[waypoint:waypoint+1], cup=cup, entry_offset=blend, tick=frame-first)
        if pending is not None:
            motion.last_receipt = motion.waypoint_receipt(pending, cut=True)
            current = np.array(motion.last_receipt["command"])
            issued.append(current)
            pending = None
        if live and not hold_endpoint and monotonic_ns()-after > max_age_ns:
            raise ObservationUnavailable("把持指令の計算中に手首観測の有効時間を超えました")
        if waypoint is not None:
            duration = command_seconds if final_position else (waypoint+1)*period
            if update_in_motion:
                travel = float(np.max(np.abs((command-current)[ARM_INDICES[hand]])))
                if remaining is not None and arm_speed > 0:
                    # A steady goal keeps its original arrival time. A revised goal cannot
                    # require a faster arm joint than the preceding segment.
                    duration = max(remaining, travel / arm_speed)
                arm_speed = travel / duration
            pending = motion.begin_waypoint(name + "_grasp_dp", current, command, duration,
                                            ik_target=(side, goal[:3, 3]), tracking_tolerance_m=tracking_tolerance)
            current = command
            targets.append(command)
            applied.append(goal)
        shown_frame = min(frame, rejoin-1)
        shown = goals[:rejoin-shown_frame] if cup and not live else goals
        preview.prediction(job, side, np.vstack([xyz, shown[:, :3, 3]]), after, reference_frame=shown_frame)
        finish_final = live and final_position and (not update_in_motion or duration <= replan_period
                                           or (tracking_tolerance is not None and check["translation_m"] <= tracking_tolerance))
        if pending is not None and (finish_final or waypoint is not None and waypoint > 0):
            motion.last_receipt = motion.waypoint_receipt(pending)
            current = np.asarray(motion.last_receipt["command"])
            issued.append(current)
            after = max(after, motion.last_receipt["sent_ns"])
            pending = None
        now = monotonic()
        if replan_period is not None:
            slot = (observation_start if bowl_position else started) + replan_period
        else:
            slot = now + period if frame == first else max(slot + period, now)

    if pending is not None:
        motion.last_receipt = motion.waypoint_receipt(pending, cut=bool(gate) and not update_in_motion)
        issued.append(motion.last_receipt["command"])
    if live and tracked is None and issued:
        tolerance = tracking_tolerance or (rules or {}).get("settled_radius_m", .005)
        tracked = settled_grasp_command(motion, solver, hand, after, config, applied[-1][:3, 3], tolerance)
        if tracked is None:
            raise ObservationUnavailable("把持指令後の新しい実測で掌の静止を確認できませんでした")
    diagnostics = {}
    extra = {}
    if bend_yaw is not None:
        extra["wrist_yaw"] = dict(joint="right_wrist_yaw", reference="recorded_joint", reference_frame=spec["grasp_frame"],
                                  taught_rad=float(commands[spec["grasp_frame"], cup_wrist.YAW]),
                                  additional_degrees=wrist_rule["additional_degrees"], target_rad=float(bend_yaw))
    if prediction_reference is not None:
        diagnostics["recorded_prediction_bias_m"] = biases
    if bowl_position:
        diagnostics.update(wrist_target_visible=wrist_visibility)
        if fixed_bowl is None:
            diagnostics.update(d435_stamps_ns=scene_stamps, bowl_xyz_m=bowl_centers)
        else:
            extra[depth_key] = fixed_bowl
            if spec.get("alternate_grasp"):
                reference = taught.alternate_grasp(spec,fixed_bowl["xyz_m"]) or config["reference"]
                extra["grasp_reference"] = {key:reference[key] for key in ("session","episode")}
        extra["observation_pose"] = spec["observation_pose"]
    elif scene_camera:
        diagnostics.update(scene_stamps_ns=scene_stamps, wrist_target_visible=wrist_visibility)
        extra["scene_camera"] = scene_camera
    if gate:
        for key in ("translation_m", "samples", "dwell_ns", "converged"):
            diagnostics[key] = [row[key] for row in checks]
        diagnostics["distance_m"] = np.asarray([row["distance_m"] for row in checks], dtype=float)
        diagnostics.update(measured_xyz_m=measured_xyz, settling_stamps_ns=sample_stamps,
                           settling_xyz_m=sample_xyz, settling_offsets=sample_offsets)
        check = checks[-1]
        termination = dict(grasp_frame=spec["grasp_frame"], grasp_xyz_m=spec["grasp_xyz_m"],
                           observed_frame=first+len(stamps)-1, observed_ns=after, rejoin_frame=rejoin,
                           **check)
        if tracked is not None:
            termination.update(tracked)
        if anchor_tolerance is not None and termination["converged"]:
            reference_tolerance = anchor_tolerance
            measured = tracked["measured_xyz_m"] if tracked is not None else measured_xyz[-1]
            termination = check_reference_grasp(termination, measured, reference_goal, reference_tolerance)
            termination["reference_grasp_tolerance_m"] = reference_tolerance
        if stability is not None:
            for key in ("prediction_samples", "prediction_spread_m", "predictions_stable"):
                diagnostics[key] = [row[key] for row in checks]
            termination.update(predictions=len(stamps), prediction_stability=stability)
        termination.update(reason="stationary" if termination["converged"] else "not_stationary",
                           stationary=termination["converged"])
        if final_position:
            extra["action_target"] = FINAL_GRASP_XYZ
            termination["goal_tolerance_m"] = gate.translation
            if reference_goal is not None:
                termination["reference_goal_xyz_m"] = reference_goal.tolist()
            if tracking_tolerance is not None:
                termination["tracking_tolerance_m"] = tracking_tolerance
        else:
            termination["rotation_rad"] = float(np.linalg.norm(path_rows[-1][0,3:]))
        if live:
            termination["path_extent_m"] = path_extent
        extra["termination"] = termination
    directory = step_dir(job)
    digest = save_arrays(directory / "predictions.npz", palm_local=path_rows, root_poses=rooted,
                         stamps_ns=stamps, commands=issued, target_commands=targets, applied_goals=applied,
                         frames=np.arange(first, first+len(stamps)), inference_ms=inference_ms, **diagnostics)
    if gate:
        if stability is not None and termination["converged"]:
            termination["prediction_spread_warning"] = preview.residual_warning(
                motion, termination["observed_ns"], object_label + "の把持予測",
                ("予測位置のばらつき", termination["prediction_spread_m"]*1000, stability["max_spread_m"]*1000, "mm"))
        if not final_position and gate.radius is not None and termination["converged"]:
            termination["position_warning"] = preview.residual_warning(
                motion, termination["observed_ns"], object_label + "の教示把持位置",
                ("位置差", termination["distance_m"]*1000, gate.radius*1000, "mm"))
        elif termination.get("position_warning"):
            preview.residual_warning(motion, termination["observed_ns"], object_label + "の教示把持位置",
                                     ("位置差", termination["distance_m"]*1000, reference_tolerance*1000, "mm"))
        if termination["converged"] and tracked is None:
            termination["prediction_warning"] = preview.residual_warning(
                motion, termination["observed_ns"], object_label + "の把持予測",
                ("予測移動量", max(termination["translation_m"], path_extent or 0.)*1000, gate.translation*1000, "mm"))
        write(directory / "convergence.json", dict(**termination, predictions_sha256=digest))
        if not termination["converged"]:
            raise GraspNotConverged(f"{name}の教示観測が終わるまでに掌の静止を確認できませんでした")
    return dict(target=name, side=side, predictions=len(stamps), horizon=horizon, checkpoint_sha256=spec["checkpoint_sha256"],
                predictions_sha256=digest, **extra, **boundary_result(job, motion, first, rejoin, "last_motion"))
