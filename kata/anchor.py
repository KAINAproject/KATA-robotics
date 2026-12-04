"""KATA adapter for the deployed SadoCupYakan reference and palm-only UMI policy."""
import base64
from contextlib import closing
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from kata.http_client import request_json
from policies.reference_replay import cupmovev3
from policies.reference_replay.cupmovev3_umi import UmiVisualServoClient
from policies.reference_replay.cupmovev3_umi_contract import service_identity
from policies.reference_replay.execution import execute, home
from policies.reference_replay.live import LiveCameras
from policies.reference_replay.pick_place_hybrid import ROOT, camera_mount, load_reference, plan
from policies.reference_replay.pick_place_refinement import play
from policies.reference_replay.planner import load_config

from .detection import ObservationUnavailable, find_target


def check_stop(stop):
    if stop.is_set():
        raise InterruptedError("停止しました")


def recorded_predictions(config, stop):
    settings = config["refinement"]
    bundle = ROOT / settings["checkpoint"]
    identity = service_identity(json.loads((bundle / "refinement.json").read_text()))
    cases = json.loads((bundle / "recorded_check.json").read_text())
    rows = []
    with ZipFile(bundle / "recorded_rgb.zip") as images:
        for case in cases:
            check_stop(stop)
            for observation in case["observation"]["history"]:
                for camera in observation["cameras"].values():
                    camera["jpeg_b64"] = base64.b64encode(images.read(camera.pop("asset"))).decode("ascii")
            response = request_json("POST", settings["url"] + "/infer",
                                    {"observation": case["observation"], "context": case["context"]},
                                    timeout=settings["timeout_seconds"])
            if any(response.get(k) != v for k, v in identity.items()) or response.get("side") != case["context"]["side"]:
                raise ValueError("録画と手首モデルの契約が一致しません")
            if response.get("status") != "visual_target":
                raise ValueError("録画の検証用カップを検出できませんでした")
            delta = np.asarray(response["action"]) - np.asarray(case["expected_action"])
            position_mm = float(np.linalg.norm(delta[:3]) * 1000)
            rotation_deg = float(np.rad2deg(np.linalg.norm(delta[3:])))
            if not np.isfinite(delta).all() or position_mm > .01 or rotation_deg > .01:
                raise ValueError("録画の期待値と手首モデルの出力が一致しません")
            rows.append(dict(side=response["side"], position_difference_mm=position_mm,
                             rotation_difference_deg=rotation_deg))
    return rows


def capture_cup(config, camera, mount, stop, after_ns, *, handover=False, session=None):
    def acquire(cutoff):
        try:
            frame = camera.d435_scene(after_ns=cutoff, stop=stop)
        except ValueError as exc:
            raise ObservationUnavailable(str(exc)) from exc
        if session is not None and frame["session_id"] != session:
            raise ValueError("計画後にD435が再起動しました")
        return frame["monotonic_ns"], frame

    def evaluate(frame):
        return cupmovev3.localize(frame, mount, config["planning"], handover=handover)

    return find_target("D435", config["detection_attempts"], after_ns, stop, acquire, evaluate)


def live_replay(config, reference, output, stop, progress):
    _, mount = camera_mount(config)
    with closing(LiveCameras(config["cameras"])) as camera, closing(UmiVisualServoClient(config)) as wrist:
        progress("カップを検出して軌道を計算中")
        wrist.health()
        initial, detection = capture_cup(config, camera, mount, stop, time.monotonic_ns())
        report = plan(config, reference, initial, output, {"kind": "live"}, detection=detection)

        def verify_anchors(anchors):
            for name, pose in anchors.items():
                previous = np.asarray(report["anchors"][name]["current"])
                moved = np.linalg.norm(pose[:3, 3] - previous[:3, 3])
                turned = Rotation.from_matrix(previous[:3, :3].T @ pose[:3, :3]).magnitude()
                if moved > .025 or turned > np.deg2rad(8):
                    raise ValueError(f"計画後にアンカーが移動しました（{name}）")

        def observe(after, handover=False):
            return capture_cup(config, camera, mount, stop, after, handover=handover,
                               session=initial["session_id"])

        def recheck():
            frame, (anchors, _) = observe(time.monotonic_ns())
            verify_anchors(anchors)
            cupmovev3.record_cup_detection(output, frame, anchors["right_cup"])

        def handover(after):
            frame, (anchors, quality) = observe(after, True)
            verify_anchors({"table": anchors["table"]})
            cup = anchors["handover_cup"]
            cupmovev3.record_cup_detection(output, frame, cup, handover=True)
            return cup, dict(camera_sequence=frame["sequence"], timestamp_ns=str(frame["timestamp_ns"]),
                             cup=cup.tolist(), detections=quality)

        def replay(commands, times, stream, send):
            progress("アンカーリプレイを実行中")
            play(config, output, reference, wrist, commands, times, stream, send, stop, observe_handover=handover)

        check_stop(stop)
        progress("制御PCへ接続・初期姿勢へ移動")
        execute(config, output, stop, recheck, replay, return_home=True, on_observation=wrist.observations.add_joint)
        return json.loads((output / "execution.json").read_text())


def run_step(executor, profile, mode, output, stop, progress):
    config = load_config(profile)
    reference = load_reference(config)
    check_stop(stop)
    if executor == "reference_home":
        if mode == "recorded":
            return dict(status="complete", robot_commands_sent=False, joints=len(reference.joints[0]))
        progress("初期姿勢へ移動中")
        home(config, reference.joints[0], output, stop)
        return json.loads((output / "execution.json").read_text())
    if executor != "anchor_replay":
        raise ValueError(f"Unknown executor: {executor}")
    if mode == "live":
        return live_replay(config, reference, output, stop, progress)
    if mode != "recorded":
        raise ValueError(f"Unknown mode: {mode}")
    progress("教示軌道とIKを照合中")
    report = plan(config, reference, None, output, {"kind": "bundled_smoke"})
    check_stop(stop)
    progress("録画で左右の手首DPを照合中")
    checks = recorded_predictions(config, stop)
    return dict(status="complete", frames=report["frames"], recorded_predictions=checks, robot_commands_sent=False)
