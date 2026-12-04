"""Camera-only Diffusion Policy with body-frame relative palm poses and fingers."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.wrist_dp.native_model import upstream, predict_actions

FINGERS = list(range(7, 19)) + list(range(26, 38))
POSE_NAMES = [f'{side}_{axis}' for side in ('right', 'left')
              for axis in ('dx_m', 'dy_m', 'dz_m', 'drot_x_rad', 'drot_y_rad', 'drot_z_rad')]


def action_names(config):
    return POSE_NAMES + ([KAINA_COMMAND_NAMES[i] + '_delta_rad' for i in FINGERS]
                         if config['predict_fingers'] else [])


def relative_pose(reference, targets):
    """Delta T = inverse(T_measured_now) @ T_teacher for every future target."""
    reference, targets = np.asarray(reference, np.float64), np.asarray(targets, np.float64)
    assert reference.shape == (2, 4, 4) and targets.shape[1:] == (2, 4, 4)
    inverse_rotation = reference[:, :3, :3].transpose(0, 2, 1)
    translations = np.einsum('sij,tsj->tsi', inverse_rotation,
                             targets[:, :, :3, 3] - reference[None, :, :3, 3])
    rotations = inverse_rotation[None] @ targets[:, :, :3, :3]
    rotvec = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 2, 3)
    return np.concatenate((translations, rotvec), axis=-1).reshape(-1, 12).astype(np.float32)


def reconstruct_poses(reference, delta):
    """Compose every target with ONE shared current-palm reference, never integrate."""
    delta = np.asarray(delta, np.float64).reshape(-1, 2, 6)
    reference = np.asarray(reference, np.float64)
    out = np.broadcast_to(np.eye(4), (len(delta), 2, 4, 4)).copy()
    out[:, :, :3, 3] = reference[None, :, :3, 3] + np.einsum('sij,tsj->tsi', reference[:, :3, :3], delta[..., :3])
    rotation = Rotation.from_rotvec(delta[..., 3:].reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
    out[:, :, :3, :3] = reference[None, :, :3, :3] @ rotation
    return out


def relative_targets(episode, start, config):
    current = start + config['obs_steps'] - 1
    stop = start + config['horizon']
    target = relative_pose(episode['measured_pose'][current], episode['teacher_pose'][start:stop])
    if config['predict_fingers']:
        fingers = episode['teacher_fingers'][start:stop] - episode['measured_fingers'][current]
        target = np.concatenate([target, fingers], axis=-1)
    assert target.shape == (config['horizon'], len(action_names(config))) and np.isfinite(target).all()
    return target.astype(np.float32)


class ImageOnlyEncoder(nn.Module):
    def __init__(self, projection_dim=256):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(3456, projection_dim), nn.LayerNorm(projection_dim), nn.SiLU())
        self.projection_dim = projection_dim

    def output_shape(self):
        return (2 * self.projection_dim,)

    def forward(self, observations):
        if set(observations) != {'wrist_left_features', 'wrist_right_features'}:
            raise ValueError('Camera-only DP must not receive robot state, EE pose or other cameras')
        return torch.cat([self.projection(observations['wrist_left_features']),
                          self.projection(observations['wrist_right_features'])], dim=-1)



class GeminiResidualEncoder(ImageOnlyEncoder):
    """Add Gemini to the existing wrist condition, preserving parent dimensions."""
    def __init__(self, projection_dim=256):
        super().__init__(projection_dim)
        self.gemini_projection = nn.Sequential(nn.Linear(3456, projection_dim), nn.LayerNorm(projection_dim), nn.SiLU())
        self.gemini_to_condition = nn.Linear(projection_dim, 2 * projection_dim)
        nn.init.zeros_(self.gemini_to_condition.weight)
        nn.init.zeros_(self.gemini_to_condition.bias)

    def forward(self, observations):
        expected = {'wrist_left_features', 'wrist_right_features', 'gemini336_features'}
        if set(observations) != expected:
            raise ValueError('Expected only left/right wrist and Gemini image features')
        wrists = super().forward({k:observations[k] for k in ('wrist_left_features','wrist_right_features')})
        gemini = self.gemini_to_condition(self.gemini_projection(observations['gemini336_features']))
        return wrists + gemini


def camera_names(config):
    return config.get('cameras', ['wrist_left','wrist_right'])


def create_policy(config):
    upstream()
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    from diffusers import DDIMScheduler
    action_dim = len(action_names(config))
    shape = dict(action=dict(shape=[action_dim]), obs={view+'_features':dict(shape=[3456], type='low_dim') for view in camera_names(config)})
    scheduler = DDIMScheduler(num_train_timesteps=100, beta_start=.0001, beta_end=.02,
        beta_schedule='squaredcos_cap_v2', clip_sample=True, set_alpha_to_one=True,
        steps_offset=0, prediction_type='epsilon')
    return DiffusionUnetImagePolicy(shape_meta=shape, noise_scheduler=scheduler,
        obs_encoder=(GeminiResidualEncoder() if config.get('add_gemini') else ImageOnlyEncoder()), horizon=config['horizon'], n_obs_steps=config['obs_steps'],
        n_action_steps=config['action_steps'], num_inference_steps=config['inference_steps'],
        obs_as_global_cond=True, diffusion_step_embed_dim=128, down_dims=tuple(config['unet_dims']),
        kernel_size=5, n_groups=8, cond_predict_scale=True)


def fit_normalizer(train):
    upstream()
    from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
    normalizer = LinearNormalizer()
    targets = np.concatenate([relative_targets(train.episodes[e], s, train.config) for e, s in train.indices])
    normalizer['action'] = SingleFieldLinearNormalizer.create_fit(targets)
    for view in camera_names(train.config):
        normalizer[view + '_features'] = SingleFieldLinearNormalizer.create_identity()
    return normalizer


def observations(features, device='cuda'):
    if features.shape[2] not in (2,3):
        raise ValueError('Expected exactly two wrist views or three wrist/Gemini views')
    names = ['wrist_left','wrist_right'] + (['gemini336'] if features.shape[2] == 3 else [])
    return {name+'_features':features[:,:,i].to(device).float() for i,name in enumerate(names)}


@torch.inference_mode()
def predict_deltas(policy, features, noise=None):
    policy.noise_scheduler.alphas_cumprod = policy.noise_scheduler.alphas_cumprod.to(policy.device)
    policy.noise_scheduler.final_alpha_cumprod = policy.noise_scheduler.final_alpha_cumprod.to(policy.device)
    return predict_actions(policy, observations(features, policy.device), noise=noise)


def load_policy(checkpoint, device='cuda'):
    checkpoint = Path(checkpoint)
    metadata = json.loads((checkpoint / 'ee_camera_only.json').read_text())
    if metadata['action_representation'] != 'current_palm_local_xyz_rotvec_delta':
        raise ValueError('Incompatible relative EE representation')
    if metadata['policy_input'] not in ('masked_wrist_images_only','masked_wrist_and_gemini_images_only'):
        raise ValueError('Expected image-only policy')
    policy = create_policy(metadata['config'])
    policy.load_state_dict(torch.load(checkpoint / 'policy.pt', map_location='cpu', weights_only=True), strict=True)
    return policy.to(device).eval(), metadata
