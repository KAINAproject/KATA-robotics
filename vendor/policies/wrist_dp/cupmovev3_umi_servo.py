"""CupMovev3 pre-close palm correction conditioned on the KAINA UMI observations."""

import json

import numpy as np
import torch
from torch import nn

from .color_mask_resnet import encoder
from .ee_mask_resnet import observations, precision_context
from .umi_ee_dp import CAMERAS, PALM_STATE_DIMENSION, STATE_DIMENSION, proprioception


SCHEMA = 'kaina-cupmovev3-umi-servo-dp-v1'
HISTORY = 2
CAMERA_FEATURES = 512
IMAGE_SIZE = 512
DENOISE_STEPS = (31, 21, 10, 0)
INFERENCE_SEED = 156


def load_umi_encoder(checkpoint, device):
    config = json.loads((checkpoint / 'umi_ee_policy.json').read_text())['config']
    if (config['cameras'] != CAMERAS or config['image_size_hw'] != [IMAGE_SIZE, IMAGE_SIZE]
            or config['mask_rendering'] != 'union_rgb_v1' or config['obs_steps'] != HISTORY
            or config['proprioception_dimension'] != STATE_DIMENSION):
        raise ValueError('The frozen encoder must come from the KAINA UMI WristDP input contract')
    shape = dict(obs={name: dict(shape=[3, IMAGE_SIZE, IMAGE_SIZE], type='rgb') for name in CAMERAS})
    visual = encoder(shape, device=device, initialize=False, config=config)
    weights = torch.load(checkpoint / 'policy.pt', map_location='cpu', weights_only=True, mmap=True)
    visual.load_state_dict({key.removeprefix('obs_encoder.'): value for key, value in weights.items()
                            if key.startswith('obs_encoder.')}, strict=True)
    return visual.eval().requires_grad_(False), config


@torch.inference_mode()
def encode_masks(visual, config, packed):
    """Encode [N, camera, class, bytes] in camera order, using the UMI renderer."""
    device = next(visual.parameters()).device
    inputs = observations(torch.as_tensor(packed)[:, None], device, config=config)
    with precision_context(config):
        encoded = [visual.key_model_map[name](visual.key_transform_map[name](inputs[name][:, 0]))
                   for name in CAMERAS]
    return torch.stack(encoded, dim=1).float()


class CupMoveUmiServoDP(nn.Module):
    def __init__(self, *, use_proprioception=True, finger_input=True):
        super().__init__()
        self.use_proprioception = use_proprioception
        self.finger_input = finger_input
        self.state_dimension = STATE_DIMENSION if finger_input else PALM_STATE_DIMENSION
        self.vision = nn.Sequential(nn.Linear(CAMERA_FEATURES, 48), nn.LayerNorm(48), nn.SiLU())
        self.state = None
        if use_proprioception:
            self.state = nn.Sequential(nn.Linear(self.state_dimension, 48), nn.LayerNorm(48), nn.SiLU())
        self.side = nn.Embedding(2, 12)
        width = HISTORY * (len(CAMERAS) * 48 + (48 if use_proprioception else 0)) + 12
        self.context = nn.Sequential(nn.Linear(width, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(.12))
        self.denoise = nn.Sequential(nn.Linear(160 + 6 + 16, 192), nn.LayerNorm(192), nn.SiLU(),
                                     nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 6))
        self.register_buffer('alpha', torch.cos((torch.arange(32) / 31 + .008) / 1.008 * torch.pi / 2)
                             .square().clamp(.0001, .9999))
        self.register_buffer('frequencies', 2 ** torch.arange(8) * torch.pi)
        self.register_buffer('image_mean', torch.zeros(len(CAMERAS), CAMERA_FEATURES))
        self.register_buffer('image_scale', torch.ones(len(CAMERAS), CAMERA_FEATURES))
        self.register_buffer('state_mean', torch.zeros(self.state_dimension))
        self.register_buffer('state_scale', torch.ones(self.state_dimension))
        self.register_buffer('center', torch.zeros(6))
        self.register_buffer('scale', torch.ones(6))
        self.register_buffer('initial_noise', torch.randn((1, 6), generator=torch.Generator().manual_seed(INFERENCE_SEED)))

    def condition(self, images, state, side):
        images = self.vision((images - self.image_mean) / self.image_scale)
        parts = [images.flatten(1), self.side(side)]
        if self.state is not None:
            parts.append(self.state((state - self.state_mean) / self.state_scale).flatten(1))
        return self.context(torch.cat(parts, dim=-1))

    def clean(self, action, tick, condition):
        angle = tick[:, None] * self.frequencies / 31
        return self.denoise(torch.cat((condition, action, angle.cos(), angle.sin()), dim=-1))

    def sample(self, images, state, side, noise=None):
        condition = self.condition(images, state, side)
        action = self.initial_noise.expand(len(side), -1) if noise is None else noise
        for tick, next_tick in zip(DENOISE_STEPS[:-1], DENOISE_STEPS[1:], strict=True):
            current = self.alpha[tick]
            following = self.alpha[next_tick]
            clean = self.clean(action, torch.full_like(side, tick), condition)
            epsilon = (action - current.sqrt() * clean) / (1 - current).sqrt()
            action = following.sqrt() * clean + (1 - following).sqrt() * epsilon
        return self.center + self.scale * self.clean(action, torch.full_like(side, DENOISE_STEPS[-1]), condition)


def load_servo(checkpoint, device='cuda'):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['schema'] != SCHEMA:
        raise ValueError('Unexpected CupMovev3 UMI servo checkpoint contract')
    policy = CupMoveUmiServoDP(use_proprioception=saved['use_proprioception'], finger_input=saved.get('finger_input', True))
    policy.load_state_dict(saved['model'], strict=True)
    return policy.to(device).eval(), saved


@torch.inference_mode()
def predict_encoded(servo, features, measured_palms, measured_fingers, side):
    """Reuse an encoded previous tick when estimating the next correction."""
    if side not in (0, 1) or features.shape != (HISTORY, len(CAMERAS), CAMERA_FEATURES):
        raise ValueError('Expected a side ID and two complete UMI feature triplets')
    state = proprioception(measured_palms, measured_fingers if servo.finger_input else None)
    if state.shape != (HISTORY, servo.state_dimension):
        raise ValueError('Expected a single synchronized proprioception history')
    return servo.sample(features[None], torch.from_numpy(state[None]).to(features.device),
                        torch.tensor([side], device=features.device))[0].cpu().numpy()


@torch.inference_mode()
def predict(servo, visual, config, packed_history, measured_palms, measured_fingers, side):
    """Return one palm-local XYZ/rotvec from two aligned three-view observations."""
    if np.shape(packed_history) != (HISTORY, len(CAMERAS), 2, IMAGE_SIZE**2 // 8):
        raise ValueError('Expected two complete UMI mask triplets')
    features = encode_masks(visual, config, packed_history)
    return predict_encoded(servo, features, measured_palms, measured_fingers, side)
