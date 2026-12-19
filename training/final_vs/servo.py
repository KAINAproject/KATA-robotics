"""Offline terminal servo. Input lengths are metres, root poses are measured (not IK commands)."""

import numpy as np


def cap(v, length):
    return v * min(1.0, length / max(1e-12, np.linalg.norm(v)))


def preclose(name, action):
    # Label only. Some cloth demos start with a flexed index, so use relative excursion.
    f = action[:, 9:16].mean(1) if name == "kettle" else action[:, 16]
    base = np.median(f[1:4])
    if name == "chakin":
        f = action[:, 19]
        base = np.median(f[1:4])
    if f[-1] <= base + 0.12:
        f = action[:, 16]
        base = np.median(f[1:4])
    i = np.flatnonzero(f[1:] < base + 0.20 * (f[-1] - base))
    if not len(i) or i[-1] + 1 < 2:
        raise ValueError("No open-hand interval")
    return i[-1] + 1


def local_rotation(action):
    x, y = action[..., 3:6], action[..., 6:9]
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def visual(rgb):
    # No temporal interpolation, future frames, other arm or image metadata.
    crop = rgb[:, 32:128, 32:224].astype(float) / 255
    pixels = crop.reshape(len(rgb), 12, 8, 24, 8, 3).mean((2, 4))
    luminance = pixels.mean(-1)
    return np.concatenate(
        [luminance, np.diff(luminance, axis=2), pixels[..., 0] - pixels[..., 2]], 2
    ).reshape(len(rgb), -1)


def moments(cloud):
    return (
        np.concatenate(
            [
                np.quantile(cloud, [0.1, 0.5, 0.9], axis=1)
                .transpose(1, 0, 2)
                .reshape(len(cloud), 9),
                cloud.mean(1),
                cloud.std(1),
            ],
            axis=1,
        )
        * 1000
    )


def features(position, rotation, origin, cloud, rgb, ts, good):
    """All local features at i depend on observations at 0..i only. Row 0 is the anchor."""
    pos = position * 1000
    rot = rotation.reshape(len(pos), 9)
    wrist = visual(rgb)
    wrist[~good] = 0.0
    cloud_stat = moments(cloud)
    v = np.zeros_like(pos)
    dt = np.diff(ts) * 1e-9
    v[2:] = np.diff(pos[1:], axis=0) * (0.1 / np.maximum(dt[1:, None], 0.05))
    prev = np.r_[0, 1, np.arange(1, len(pos) - 1)]
    return {
        "p": pos,
        "r": rot,
        "base": np.broadcast_to(origin * 1000, pos.shape),
        "v": v,
        "cloud": cloud_stat,
        "ref": np.broadcast_to(cloud_stat[0], cloud_stat.shape),
        "rgb": wrist,
        "flow": (wrist - wrist[prev]) * (good & good[prev])[:, None],
    }


def matrix(f, keys):
    return np.concatenate([f[k] for k in keys.split("+")], axis=1)


def fit(x, y, weights, blocks, lam):
    """Ridge with one scale per modality and equal total weight per demonstration."""
    w = weights / weights.sum()
    mean = w @ x
    bias = w @ y
    scale = np.concatenate(
        [
            np.full(b, max(0.0001, np.sqrt(w @ np.sum(a * a, axis=1))))
            for b, a in zip(blocks, np.split(x - mean, np.cumsum(blocks)[:-1], axis=1))
        ]
    )
    z = (x - mean) / scale
    a = z * np.sqrt(w[:, None])
    b = (y - bias) * np.sqrt(w[:, None])
    if a.shape[1] > a.shape[0]:
        coef = a.T @ np.linalg.solve(a @ a.T + lam * np.eye(len(a)), b)
    else:
        coef = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b)
    return {"mean": mean, "scale": scale, "coef": coef, "bias": bias}


def predict(model, x):
    return (x - model["mean"]) / model["scale"] @ model["coef"] + model["bias"]


def correction(
    measured,
    command,
    goal,
    normal,
    height,
    minimum=None,
    gain=0.65,
    step=0.004,
    budget=0.012,
):
    """Feedback correction about the last sent command. Never issue robot commands."""
    xyz = np.asarray([measured, command, goal, normal])
    if (
        xyz.shape != (4, 3)
        or not np.isfinite(xyz).all()
        or abs(np.linalg.norm(normal) - 1) > 0.001
    ):
        raise ValueError("invalid pose/normal")
    if not np.isfinite(height):
        raise ValueError("invalid table height")
    # Saturate tracking bias to avoid windup or extrapolating from a stuck joint.
    bias = cap(command - measured, budget)
    delta = cap(gain * (goal + bias - command), step)
    if minimum is not None:
        # Do not consume a pre-existing positive command lead twice.
        required = (
            minimum + 0.002 - min(height, height + float((command - measured) @ normal))
        )
        dz = delta @ normal
        lift = min(step, max(dz, required))
        delta = lift * normal + cap(
            delta - dz * normal, np.sqrt(max(0.0, step**2 - lift**2))
        )
    return command + delta
