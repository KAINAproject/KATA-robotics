"""Point-only conditioning. The first observation is fixed even after occlusion."""
import numpy as np


def sample(episode, index, horizon=16):
    ref, now = episode['pairs'][index]
    target = episode['action']
    future = now + 1 + np.arange(horizon)
    valid = future < len(target)
    ids = future.clip(max=len(target)-1)
    return dict(point_cloud=episode['point_cloud'][[ref, now]],
                action=target[ids], valid=valid,
                dt_s=(episode['timestamp_ns'][ids]-episode['timestamp_ns'][now])*1e-9)
