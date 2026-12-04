"""Fixed RGB toy masks and ImageNet ResNet18 with frozen BN statistics."""
import torch
from torch import nn

PROFILE = 'upstream_image_ddpm_color_masks512_v1'
ENCODER = 'resnet18_imagenet_fixed_color_masks512'
from policies.wrist_dp.mask_rendering import (
    PALETTE, UNION_RGB, enabled, palette, rendering_config, rendering_mode)


def render(masks, config=None):
    """Render versioned class colors, or one white foreground for their union."""
    palette(config)
    if masks.ndim < 3 or masks.shape[-3] != 2:
        raise ValueError('Expected meat/mushroom channels before RGB rendering')
    if rendering_mode(config) == UNION_RGB:
        union = masks.bool().any(dim=-3, keepdim=True).to(masks.dtype)
        return union.expand(*union.shape[:-3], 3, *union.shape[-2:])
    return torch.stack((masks[...,0,:,:], masks[...,1,:,:], torch.zeros_like(masks[...,0,:,:])), dim=-3)


def encoder(shape, *, device='cpu', initialize=True, config=None):
    from policies.wrist_dp.native_model import upstream
    upstream()
    from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from diffusion_policy.model.vision.model_getter import get_resnet

    class FrozenStatisticsEncoder(MultiImageObsEncoder):
        def train(self, mode=True):
            super().train(mode)
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
            return self

    class ImageNetNormalization(nn.Module):
        def forward(self, image):
            mean = image.new_tensor([.485,.456,.406]).view(1,3,1,1)
            std = image.new_tensor([.229,.224,.225]).view(1,3,1,1)
            return (image-mean)/std

    model = get_resnet('resnet18', weights=None)
    result = FrozenStatisticsEncoder(shape_meta=shape, rgb_model=model,
        random_crop=False, use_group_norm=False, share_rgb_model=False, imagenet_norm=False)
    for transform in result.key_transform_map.values():
        transform[-1] = ImageNetNormalization()
    if initialize and str(device) != 'meta':
        from policies.wrist_dp.pretrained_mask_resnet import pretrained_state
        official = pretrained_state(config)
        for net in result.key_model_map.values():
            values = net.state_dict()
            assert all(k.endswith('num_batches_tracked') for k in values if k not in official)
            net.load_state_dict({k:official.get(k,v) for k,v in values.items()}, strict=True)
    from policies.wrist_dp.spatial_mask_resnet import enabled as spatial_enabled, install
    if spatial_enabled(config):
        install(result,config)
    for net in result.key_model_map.values():
        net.to(memory_format=torch.channels_last)
    result.train()
    return result.to(device)


def create_policy(config, *, device=None, initialize_pretrained=True, action_dimension=None,
                  proprioception_dimension=None):
    from policies.wrist_dp.native_model import upstream
    from policies.wrist_dp.ee_relative_objects import camera_names, action_names
    upstream()
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    from diffusers import DDPMScheduler
    assert config['dp_profile'] == PROFILE
    assert config['model_image_channels'] == 3 and config['image_size_hw'] == [512,512]
    assert config['unet_dims'] == [512,1024,2048] and config['inference_steps'] == 100
    assert config['precision'] in ['fp32','bf16']
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device is None else device
    action_dimension = len(action_names(config)) if action_dimension is None else action_dimension
    shape = dict(action=dict(shape=[action_dimension]), obs={
        name:dict(shape=[3,512,512],type='rgb') for name in camera_names(config)})
    if proprioception_dimension is not None:
        shape['obs']['proprioception'] = dict(shape=[proprioception_dimension], type='low_dim')
    visual = encoder(shape,device=device,initialize=initialize_pretrained,config=config)
    scheduler = DDPMScheduler(num_train_timesteps=100,beta_start=.0001,beta_end=.02,
        beta_schedule='squaredcos_cap_v2',variance_type='fixed_small',clip_sample=True,prediction_type='epsilon')
    policy = DiffusionUnetImagePolicy(shape_meta=shape,noise_scheduler=scheduler,obs_encoder=visual,
        horizon=config['horizon'],n_obs_steps=config['obs_steps'],n_action_steps=config['action_steps'],
        num_inference_steps=config['inference_steps'],obs_as_global_cond=True,diffusion_step_embed_dim=128,
        down_dims=tuple(config['unet_dims']),kernel_size=5,n_groups=8,cond_predict_scale=True)
    policy.mask_rendering_config = rendering_config(config)
    return policy


def verify_encoder(visual, config):
    from policies.wrist_dp.pretrained_mask_resnet import pretrained_state
    official = pretrained_state(config)
    from policies.wrist_dp.spatial_mask_resnet import enabled as spatial_enabled
    spatial = spatial_enabled(config)
    visual.train()
    for name, net in visual.key_model_map.items():
        assert net.conv1.weight.shape == (64,3,7,7)
        for key,value in net.state_dict().items():
            if spatial and key.startswith(('avgpool.','fc.')):
                continue
            if key in official:
                torch.testing.assert_close(value.cpu(),official[key],rtol=0,atol=0)
            else:
                assert key.endswith('num_batches_tracked') and int(value)==0
        assert all(not m.training for m in net.modules() if isinstance(m,nn.BatchNorm2d))
        assert not any(isinstance(m,nn.GroupNorm) for m in net.modules())
    return dict(status='passed',source=config['encoder_weights'],original_three_channel_stem=True,
        all_official_weights_and_running_statistics_bitwise_equal=True,batchnorm_statistics_frozen=True,
        imagenet_normalization=True,palette=palette(config),encoder_parameters_trainable=True)


def input_contract(config=None):
    result = dict(channels=['red','green','blue'], palette=palette(config),
        input_values='RGB float 0..1, then ImageNet mean/std exactly once',
        feature_backbone='ImageNet ResNet18; original RGB stem and frozen BN statistics',
        pooling='global average pooling, as pinned generic DP encoder',
        source_cache='two packed SAM class masks; lossless fixed RGB rendering at model input',
        batchnorm_statistics='frozen; convolution and affine parameters trainable')
    if rendering_mode(config) == UNION_RGB:
        result.update(mask_rendering=UNION_RGB, class_identity_discarded=True,
            foreground_rule='logical OR of both SAM candidates; white including overlap; black background',
            source_cache='two packed SAM candidate masks; class-agnostic white union at model input')
    from policies.wrist_dp.spatial_mask_resnet import enabled as spatial_enabled, contract
    if spatial_enabled(config):
        result.update(contract(config))
    return result
