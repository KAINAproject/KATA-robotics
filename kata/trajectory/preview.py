"""Display copies produced by the skill that owns the reference section or DP output."""
import base64
import json
import logging
from time import monotonic_ns, time_ns

import numpy as np

from kata.modules import read, run_dir, step_dir, write


def residual_warning(motion, stamp, label, *checks):
    """Report an out-of-tolerance residual once at handoff, never in the sample loop."""
    return _warning(motion, stamp, label, "実測の静止を確認したため続行します", checks)


def position_warning(motion, observation, label, shift, threshold_m):
    """A scene translation is measured before planning, independent of arm settling."""
    distance_mm = float(np.linalg.norm(shift)) * 1000
    return _warning(motion, observation.get("monotonic_ns", 0), label, "観測位置から軌道を再計算します",
                    [("教示との位置差", distance_mm, threshold_m * 1000, "mm")])


def _warning(motion, stamp, label, action, checks):
    errors = []
    for metric, error, limit, unit in checks:
        if limit is None:
            continue
        if not np.isfinite([error, limit]).all() or limit < 0:
            raise ValueError("Invalid measured residual or tolerance")
        if abs(error) > limit:
            errors.append(dict(metric=metric, error=float(error), tolerance=float(limit), unit=unit))
    if not errors:
        return False
    detail = "、".join(f"{e['metric']} {e['error']:.5g} {e['unit']}（目安 {e['tolerance']:.5g} {e['unit']}）"
                      for e in errors)
    message = f"警告：{label}の{detail}。{action}。"
    return publish_warning(motion, message, stamp, errors)


def publish_warning(motion, message, stamp, errors=(), *, code=None):
    """Keep the operator notice and the per-step warning in sync."""
    logging.warning("%s", message)
    job = getattr(motion, "job", None)
    if isinstance(job, dict) and job.get("run_id") and job.get("step"):
        try:
            row = dict(level="warning", message=message, observed_ns=int(stamp), errors=errors)
            if code:
                row["code"] = code
            with (step_dir(job) / "convergence-warnings.jsonl").open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if job.get("mode") == "live":
                path = run_dir(job) / "recovery-notices.json"
                notices = read(path) if path.exists() else []
                notices.append(dict(id=str(monotonic_ns()), message=message, time_ms=time_ns() // 1_000_000))
                write(path, notices[-16:])
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            logging.warning("Cannot publish residual warning", exc_info=True)
    return True


def convergence(motion, stamp, distance, tolerance, *, final=False, metric="収束誤差"):
    """Publish measured task-space error, independently of joint command compensation."""
    job = getattr(motion, "job", None)
    if not isinstance(job, dict) or job.get("mode") != "live" or not job.get("run_id") or not job.get("step"):
        return
    if distance is None or not np.isfinite(distance) or not np.isfinite(tolerance):
        return
    previous = getattr(motion, "_error_preview_ns", None)
    if not final and isinstance(previous, int) and 0 <= stamp-previous < 100_000_000:
        return
    try:
        row = dict(step=job["step"], time_ns=time_ns(), observed_ns=int(stamp), metric=metric,
                   error_mm=float(distance)*1000, tolerance_mm=float(tolerance)*1000)
        with (run_dir(job) / "operator-convergence.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        motion._error_preview_ns = int(stamp)
    except (OSError, ValueError):
        logging.warning("Cannot publish convergence telemetry", exc_info=True)


def kettle_grasp(job, shot):
    """Publish the accepted depth sample before computing or playing the approach."""
    try:
        write(run_dir(job) / "operator-kettle-grasp.json", shot)
    except OSError:
        logging.exception("Cannot publish the operator kettle grasp observation")


def section(job, segment_id, times, commands, first_frame):
    directory = step_dir(job)
    try:
        stage = directory / "operator-section.tmp"
        with stage.open("wb") as handle:
            np.savez(handle, segment_id=segment_id, times=times, commands=commands,
                     first_frame=-1 if first_frame is None else first_frame)
        stage.replace(directory / "operator-section.npz")
    except OSError:
        logging.exception("Cannot publish the operator reference section")


def prediction(job, side, points, stamp, *, reference_frame=None, fixture=False):
    try:
        write(step_dir(job) / "operator-prediction.json", dict(side=side, points=np.asarray(points).tolist(),
              timestamp_ns=str(stamp), reference_frame=reference_frame, fixture=fixture))
    except OSError:
        logging.exception("Cannot publish the operator DP prediction")


def ik_command(job, segment_id, side, target_xyz, command, *, tracking_tolerance_m=None):
    """Keep the exact IK target and accepted endpoint together, including on operator stop."""
    row = dict(segment_id=segment_id, side=side, target_xyz_m=np.asarray(target_xyz).tolist(),
               joints=np.asarray(command).tolist())
    if tracking_tolerance_m is not None:
        row["tracking_tolerance_m"] = tracking_tolerance_m
    try:
        with (step_dir(job) / "ik-commands.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    except OSError:
        logging.exception("Cannot publish the operator IK endpoint")


def mask_inputs(job, side, target, masks, *, shape=(224, 392), layers=1):
    if not masks:
        return
    try:
        write(run_dir(job) / f"operator-dp-masks-{side}.json",
              dict(target=target, step=job["step"], timestamp_ns=time_ns(), shape=shape, layers=layers, masks=masks))
    except OSError:
        logging.exception("Cannot publish the operator DP masks")


def bowl_cloud(directory, side, stamp, cloud, mask, center, axes, hand_points,
               threshold, streak, required, entering):
    """Display the actual sampled points, with the pre-sampling hand count."""
    try:
        xyz = np.empty((0, 3)) if cloud is None else cloud @ axes.T + center
        packed = np.rint(xyz * 1000).astype('<i2')
        rgb = np.empty((len(xyz), 3), dtype='u1')
        if len(xyz):
            rgb[mask] = [40, 202, 255]
            rgb[~mask] = [255, 132, 24]
        data = dict(side=side, hand_points=hand_points, threshold=threshold,
                    streak=streak, required=required, entering=entering)
        write(directory / 'operator-bowl-cloud.json',
              dict(timestamp_ns=str(time_ns()), monotonic_ns=str(stamp), bowl=data,
                   cloud=dict(count=len(xyz), xyz_mm_le=base64.b64encode(packed).decode(),
                              rgb=base64.b64encode(rgb).decode())))
    except (OSError, ValueError):
        logging.exception("Cannot publish bowl DP3 point cloud")
