"""YOLO union-mask diffusion policy predicting absolute native joint commands in radians."""
import json
from pathlib import Path
import torch
from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES
from policies.wrist_dp.color_mask_resnet import create_policy
from policies.wrist_dp.ee_mask_resnet import observations, precision_context

SCHEMA = 'yolo_union_white_absolute_joint_dp_v1'
def build(config, device='cuda'):
    if config['schema'] != SCHEMA or config['action_names'] != list(KAINA_COMMAND_NAMES):
        raise ValueError('Expected absolute joint commands in the recorded 38-channel order')
    return create_policy(config, device=device, initialize_pretrained=False,
                         action_dimension=len(KAINA_COMMAND_NAMES)).to(device)

def load_joint_policy(folder, device='cuda'):
    folder=Path(folder)
    metadata=json.loads((folder/'joint_policy.json').read_text())
    policy=build(metadata['config'],device)
    policy.load_state_dict(torch.load(folder/'policy.pt',map_location='cpu',weights_only=True,mmap=True))
    return policy.eval(),metadata

@torch.inference_mode()
def encode_history(policy, packed, config):
    if packed.shape[1] != policy.n_obs_steps:
        raise ValueError('Expected the previous and current YOLO mask observation')
    obs=observations(packed,policy.device,config=config)
    with precision_context(config):
        vectors=policy.obs_encoder({name:v.flatten(0,1) for name,v in obs.items()})
    return vectors.reshape(len(packed),-1).float()

@torch.inference_mode()
def decode_features(policy, features, config, generator):
    scheduler=policy.noise_scheduler
    scheduler.alphas_cumprod=scheduler.alphas_cumprod.to(policy.device)
    scheduler.set_timesteps(policy.num_inference_steps)
    x=torch.randn((len(features),policy.horizon,policy.action_dim),device=policy.device,generator=generator)
    with precision_context(config):
        for t in scheduler.timesteps:
            residual=policy.model(x,t,global_cond=features)
            x=scheduler.step(residual.float(),t,x,generator=generator).prev_sample
    start=policy.n_obs_steps-1
    return policy.normalizer['action'].unnormalize(x[:,start:start+policy.n_action_steps])

@torch.inference_mode()
def predict_joint_angles(policy, packed, config, *, generator=None):
    """Return [batch, 20, 38] native absolute target angles, right arm/hand then left."""
    return decode_features(policy,encode_history(policy,packed,config),config,generator)
