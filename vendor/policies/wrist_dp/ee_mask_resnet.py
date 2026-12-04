"""Pinned original DP / ResNet18 with two-channel binary SAM512 observations."""
import json
from pathlib import Path
import torch
from torch import nn

from policies.wrist_dp.native_model import upstream, predict_actions
from policies.wrist_dp.ee_relative_objects import action_names, camera_names

UPSTREAM_PROFILE = 'upstream_image_ddpm_masks512_v2'


def uses_upstream_profile(config):
    profile = config.get('dp_profile', 'legacy_small_ddim_v1')
    if profile not in ('legacy_small_ddim_v1', UPSTREAM_PROFILE, 'upstream_image_ddpm_color_masks512_v1'):
        raise ValueError(f'Unknown DP implementation profile: {profile}')
    return profile != 'legacy_small_ddim_v1'


def precision_context(config):
    return torch.autocast('cuda', dtype=torch.bfloat16,
        enabled=config.get('precision', 'bf16') == 'bf16')


def create_policy(config, *, device=None, initialize_pretrained=True):
    from policies.wrist_dp.color_mask_resnet import enabled
    if enabled(config):
        from policies.wrist_dp.color_mask_resnet import create_policy as create_color_policy
        return create_color_policy(config, device=device, initialize_pretrained=initialize_pretrained)
    upstream()
    from diffusion_policy.model.vision.model_getter import get_resnet
    from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    from diffusers import DDIMScheduler, DDPMScheduler
    original = uses_upstream_profile(config)
    if original:
        assert config['unet_dims'] == [512, 1024, 2048]
        assert config['inference_steps'] == 100
        assert config['precision'] == 'fp32'
    assert config['image_size_hw'] == [512, 512] and config['mask_channels'] == 2
    shape = dict(action=dict(shape=[len(action_names(config))]),
        obs={v: dict(shape=[2, 512, 512], type='rgb') for v in camera_names(config)})
    resnet = get_resnet('resnet18', weights=None)
    resnet.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
    nn.init.kaiming_normal_(resnet.conv1.weight, mode='fan_out', nonlinearity='relu')
    encoder = MultiImageObsEncoder(shape_meta=shape, rgb_model=resnet,
        random_crop=False, use_group_norm=True, share_rgb_model=False, imagenet_norm=False)
    if config.get('encoder_weights') and initialize_pretrained and str(device) != 'meta':
        from policies.wrist_dp.pretrained_mask_resnet import initialize_encoder
        initialize_encoder(encoder, config)
    for model in encoder.key_model_map.values():
        model.to(memory_format=torch.channels_last)
    # Run the upstream shape probe on GPU, matching this project's native DP path.
    if device is not None:
        encoder = encoder.to(device)
    elif torch.cuda.is_available():
        encoder = encoder.cuda()
    scheduler_args = dict(num_train_timesteps=100, beta_start=.0001, beta_end=.02,
        beta_schedule='squaredcos_cap_v2', clip_sample=True, prediction_type='epsilon')
    scheduler = (DDPMScheduler(**scheduler_args, variance_type='fixed_small') if original else
        DDIMScheduler(**scheduler_args, set_alpha_to_one=True, steps_offset=0))
    return DiffusionUnetImagePolicy(shape_meta=shape, noise_scheduler=scheduler, obs_encoder=encoder,
        horizon=config['horizon'], n_obs_steps=config['obs_steps'], n_action_steps=config['action_steps'],
        num_inference_steps=config['inference_steps'], obs_as_global_cond=True,
        diffusion_step_embed_dim=128, down_dims=tuple(config['unet_dims']), kernel_size=5,
        n_groups=8, cond_predict_scale=True)


def fit_normalizer(data):
    upstream()
    from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
    from policies.common.training_contract import sha256
    config = data.config
    checkpoint = Path(config['baseline_checkpoint']) / 'policy.pt'
    assert sha256(checkpoint) == config['baseline_sha256']
    baseline_metadata = json.loads(checkpoint.with_name('ee_camera_only.json').read_text())
    assert baseline_metadata['split_episode_ids']['train'] == [r['episode_id'] for r in data.rows]
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    prefix = 'normalizer.params_dict.action.'
    state = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    assert state
    normalizer = LinearNormalizer()
    normalizer['action'] = SingleFieldLinearNormalizer.create_manual(
        scale=state['scale'], offset=state['offset'],
        input_stats_dict={k: state['input_stats.' + k] for k in ('min', 'max', 'mean', 'std')})
    for name in camera_names(config):
        normalizer[name] = SingleFieldLinearNormalizer.create_identity()
    normalizer.requires_grad_(False)
    return normalizer


def observations(packed, device='cuda', config=None):
    if packed.dtype != torch.uint8 or packed.ndim != 5 or packed.shape[2:] != (3, 2, 32768):
        raise ValueError('Expected packed binary masks [batch, history, 3 cameras, 2 objects, 32768 bytes]')
    b, t = packed.shape[:2]
    value = packed.to(device, non_blocking=True)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    masks = ((value[..., None] >> shifts) & 1).reshape(b, t, 3, 2, 512, 512).float()
    from policies.wrist_dp.color_mask_resnet import enabled, render
    if enabled(config):
        masks = render(masks, config=config)
    channels = masks.shape[3]
    names = ['wrist_left', 'wrist_right', 'gemini336']
    return {name: masks[:, :, i].reshape(b*t, channels, 512, 512).contiguous(memory_format=torch.channels_last).reshape(b, t, channels, 512, 512)
        for i, name in enumerate(names)}


@torch.inference_mode()
def predict_deltas(policy, packed, noise=None, generator=None):
    policy.noise_scheduler.alphas_cumprod = policy.noise_scheduler.alphas_cumprod.to(policy.device)
    if hasattr(policy.noise_scheduler, 'final_alpha_cumprod'):
        policy.noise_scheduler.final_alpha_cumprod = policy.noise_scheduler.final_alpha_cumprod.to(policy.device)
        return predict_actions(policy, observations(packed, policy.device, config=getattr(policy,'mask_rendering_config',None)), noise=noise)
    obs = observations(packed, policy.device, config=getattr(policy,'mask_rendering_config',None))
    if noise is None and generator is None:
        return policy.predict_action(obs)['action']
    # Same upstream conditional sampler, with optional supplied initial noise.
    # DDPM also draws reverse-step noise; keep it explicit for reproducible tests.
    from diffusion_policy.common.pytorch_util import dict_apply
    normalized = policy.normalizer.normalize(obs)
    batch = next(iter(normalized.values())).shape[0]
    cond = policy.obs_encoder(dict_apply(normalized,
        lambda x: x[:, :policy.n_obs_steps].reshape(-1, *x.shape[2:]))).reshape(batch, -1)
    if noise is None:
        empty = torch.zeros((batch, policy.horizon, policy.action_dim), device=policy.device)
        sample = policy.conditional_sample(empty, torch.zeros_like(empty, dtype=torch.bool),
            global_cond=cond, generator=generator)
    else:
        if tuple(noise.shape) != (batch, policy.horizon, policy.action_dim):
            raise ValueError('Supplied initial noise shape does not match the policy')
        if generator is None:
            generator = torch.Generator(device=policy.device).manual_seed(42)
        sample = noise.to(policy.device).clone()
        policy.noise_scheduler.set_timesteps(policy.num_inference_steps)
        for t in policy.noise_scheduler.timesteps:
            sample = policy.noise_scheduler.step(policy.model(sample, t, global_cond=cond),
                t, sample, generator=generator).prev_sample
    actions = policy.normalizer['action'].unnormalize(sample)
    start = policy.n_obs_steps - 1
    return actions[:, start:start + policy.n_action_steps]


def load_policy(checkpoint, device='cuda'):
    checkpoint = Path(checkpoint)
    metadata = json.loads((checkpoint / 'ee_camera_only.json').read_text())
    assert metadata['config']['visual_encoder'] in ['resnet18_groupnorm_original_dp_masks512','resnet18_imagenet_fixed_color_masks512']
    assert metadata['action_representation'] == 'current_palm_local_xyz_rotvec_delta'
    policy = create_policy(metadata['config'], device=device, initialize_pretrained=False)
    policy.load_state_dict(torch.load(checkpoint / 'policy.pt', map_location='cpu', weights_only=True), strict=True)
    return policy.to(device).eval(), metadata
