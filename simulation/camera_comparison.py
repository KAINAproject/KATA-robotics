"""Compare a recorded wrist frame with the simulated camera at its measured joint pose."""

import cv2
import mujoco
import numpy as np

from kata import taught

from .scene import scene_objects


def save_comparison(output, config, spec, model, sim, wrist):
    if not (taught.ROOT / spec["wrist_path"]).is_file():
        return dict(available=False, reason="recorded_wrist_unavailable")
    recording = taught.arrays(spec["wrist_path"], spec["wrist_sha256"])
    origin = taught.bundle(config)["origin_ns"]
    period = 10**9 // config["reference"]["fps"]
    frame = spec["start_frame"]
    expected = origin + frame * period
    index = int(np.abs(recording["stamps"] - expected).argmin())
    stamp = int(recording["stamps"][index])
    if abs(stamp - expected) > period:
        return dict(available=False, reason="no_synchronized_teaching_image")
    a, b = recording["offsets"][index:index+2]
    jpeg = recording["jpegs"][a:b]
    native = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    real_input = wrist.policy.decode(jpeg, wrist.hand)

    # Build this view from the measured pose and tracked props; trial offsets and
    # policy commands belong only to the independent rollout.
    data = mujoco.MjData(model)
    data.qpos[sim.qpos] = sim.signs * recording["joints"][index]
    scene_stamp, objects = scene_objects(config, (stamp-origin)/period)
    for joint in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
        data.qpos[model.jnt_qposadr[joint]+2] = -10  # out of view until observed at this stamp
    for obj in objects:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, obj["id"] + "_free")
        if joint < 0:
            continue
        at = model.jnt_qposadr[joint]
        data.qpos[at:at+3] = obj["position_m"]
        data.qpos[at+3:at+7] = np.roll(obj["orientation_xyzw"], 1)
    mujoco.mj_forward(model, data)
    rendered, model_input, _ = wrist.capture(data)
    t = (stamp - origin) * 1e-9
    canvas = np.full((594, 960, 3), (28, 31, 33), np.uint8)
    for x, camera, raw, rect in ((0, "Recorded", native, real_input),
                                 (480, "MuJoCo", rendered[:, :, ::-1], model_input[:, :, ::-1])):
        for y, part, im, height in ((0, "native fisheye", raw, 270), (299, "policy input", rect, 265)):
            text = f"{camera}  |  {wrist.side}  |  {part}  |  {t:.1f}s"
            cv2.putText(canvas, text, (x + 8, y + 20), cv2.FONT_HERSHEY_SIMPLEX, .48,
                        (231, 237, 234), 1, cv2.LINE_AA)
            # Preserve the recorded aspect ratio in both panels.
            width = min(480, int(round(im.shape[1] * height / im.shape[0])))
            h = int(round(width * im.shape[0] / im.shape[1]))
            left = x + (480 - width)//2
            canvas[y+26:y+26+h, left:left+width] = cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(output / "camera-comparison.jpg"), canvas):
        raise OSError("Could not write the wrist camera comparison")
    return dict(available=True, frame=frame, recorded_stamp_ns=stamp, scene_stamp_ns=int(scene_stamp),
                image_to_entry_ms=(stamp - expected) / 1e6, joints="recorded_interpolated",
                placement="recorded", wrist_recording_sha256=spec["wrist_sha256"])
