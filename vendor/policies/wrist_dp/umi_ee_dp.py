"""YOLO mask DP conditioned on UMI-style bimanual proprioception."""

import json
from pathlib import Path

import numpy as np
import torch

from .color_mask_resnet import create_policy
from .ee_mask_resnet import observations, precision_context
from .ee_relative_objects import POSE_NAMES
from .joint_mask_dp import decode_features


SCHEMA = 'yolo_union_white_umi_ee_dp_v1'
STATE_DIMENSION = 60
PALM_STATE_DIMENSION = 36
CAMERAS = ['wrist_left', 'wrist_right', 'gemini336']


def pose_features(transforms):
    rotation_rows = transforms[..., :2, :3].reshape(*transforms.shape[:-2], 6)
    return np.concatenate((transforms[..., :3, 3], rotation_rows), axis=-1)


def proprioception(measured_palms, measured_fingers=None):
    """Return the two palm histories, with finger angles when supplied."""
    palms = np.asarray(measured_palms, dtype=np.float64)
    if palms.shape[-4:] != (2, 2, 4, 4):
        raise ValueError('Expected two right/left palm transforms per history')
    inverse_latest = np.linalg.inv(palms[..., -1, :, :, :])
    own = inverse_latest[..., None, :, :, :] @ palms
    other = inverse_latest[..., None, ::-1, :, :] @ palms
    features = [pose_features(own), pose_features(other)]
    dimension = PALM_STATE_DIMENSION
    if measured_fingers is not None:
        fingers = np.asarray(measured_fingers, dtype=np.float32)
        if fingers.shape != palms.shape[:-3] + (24,):
            raise ValueError('Expected 24 finger angles per history step')
        features.append(fingers.reshape(*palms.shape[:-2], 12))
        dimension = STATE_DIMENSION
    state = np.concatenate(features, axis=-1).reshape(*palms.shape[:-3], dimension).astype(np.float32)
    if not np.isfinite(state).all():
        raise ValueError('Expected finite UMI-style observations')
    return state


def build(config, device='cuda'):
    if (config['schema'] != SCHEMA or config['action_names'] != POSE_NAMES
            or config['cameras'] != CAMERAS or config['obs_steps'] != 2
            or config['predict_fingers'] or config['proprioception_dimension'] != STATE_DIMENSION):
        raise ValueError('Unexpected image, state, or palm-delta contract')
    return create_policy(config, device=device, initialize_pretrained=False,
                         action_dimension=len(POSE_NAMES), proprioception_dimension=STATE_DIMENSION).to(device)


def load_policy(folder, device='cuda'):
    folder = Path(folder)
    metadata = json.loads((folder / 'umi_ee_policy.json').read_text())
    policy = build(metadata['config'], device)
    weights = torch.load(folder / 'policy.pt', map_location='cpu', weights_only=True, mmap=True)
    policy.load_state_dict(weights, strict=True)
    return policy.to(device).eval(), metadata


def cached_condition(policy, image_features, state):
    """Match the upstream encoder's per-tick concatenation of image and low-dimensional observations."""
    normalized_state = policy.normalizer['proprioception'].normalize(state)
    return torch.cat((image_features, normalized_state), dim=-1).flatten(1)


@torch.inference_mode()
def predict_ee_deltas(policy, packed, state, config, *, generator=None):
    """Return [batch, 20, 12] palm-local xyz (m) and rotvec (rad), right then left."""
    state = torch.as_tensor(state, dtype=torch.float32, device=policy.device)
    if (packed.shape[1] != policy.n_obs_steps
            or state.shape != (len(packed), policy.n_obs_steps, STATE_DIMENSION)
            or not torch.isfinite(state).all()):
        raise ValueError('Expected two complete synchronized image and proprioception observations')
    inputs = observations(packed, policy.device, config=config)
    inputs['proprioception'] = policy.normalizer['proprioception'].normalize(state)
    with precision_context(config):
        features = policy.obs_encoder({name: tensor.flatten(0, 1) for name, tensor in inputs.items()})
    return decode_features(policy, features.reshape(len(packed), -1).float(), config, generator)
