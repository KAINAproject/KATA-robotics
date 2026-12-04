"""Pinned Stanford DP image policy for original wrist RGB observations."""
import json,sys,subprocess
from pathlib import Path
import numpy as np,torch

from .contract import ACTION_STEPS, HORIZON, OBS_STEPS, VIEWS
from .dinov2 import DinoV2Encoder, uses_dinov2

SOURCE=Path('.cache/diffusion-policy-native1280-20261124')
COMMIT='5ba07ac6661db573af695b419a7947ecb704690f'

def upstream():
 actual=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
 if actual!=COMMIT:raise ValueError('Diffusion Policy source identity differs')
 if str(SOURCE.resolve()) not in sys.path:sys.path.insert(0,str(SOURCE.resolve()))
 return SOURCE

def create_policy(preprocessing=None, *, use_dinov2=True, pretrained=True, horizon=HORIZON, action_steps=ACTION_STEPS):
    upstream()
    from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    from diffusers import DDIMScheduler
    from .native_contract import input_contract, validate_prediction_window

    validate_prediction_window(horizon, action_steps)
    hw = [720, 1280] if preprocessing is None else input_contract(preprocessing)["image_size_hw"]
    shape = {
        "action": {"shape": [38]},
        "obs": {
            **{view: {"shape": [3, *hw], "type": "rgb"} for view in VIEWS},
            "state": {"shape": [38], "type": "low_dim"},
        },
    }
    if use_dinov2:
        rgb_model = DinoV2Encoder(512, pretrained=pretrained, signed_rgb=True)
    else:
        from diffusion_policy.model.vision.model_getter import get_resnet

        rgb_model = get_resnet("resnet18", weights=None)
    encoder = MultiImageObsEncoder(
        shape, rgb_model, random_crop=False, use_group_norm=not use_dinov2,
        share_rgb_model=use_dinov2, imagenet_norm=not use_dinov2,
    )
    # Run the upstream encoder shape probe on CUDA when available.
    if torch.cuda.is_available():
        encoder = encoder.cuda()
    if not use_dinov2:
        for net in encoder.key_model_map.values():
            net.to(memory_format=torch.channels_last)

    scheduler = DDIMScheduler(
        num_train_timesteps=100, beta_start=.0001, beta_end=.02,
        beta_schedule="squaredcos_cap_v2", clip_sample=True, set_alpha_to_one=True,
        steps_offset=0, prediction_type="epsilon",
    )
    return DiffusionUnetImagePolicy(
        shape_meta=shape, noise_scheduler=scheduler, obs_encoder=encoder,
        horizon=horizon, n_obs_steps=OBS_STEPS, n_action_steps=action_steps, num_inference_steps=100,
        obs_as_global_cond=True, diffusion_step_embed_dim=128, down_dims=(512, 1024, 2048),
        kernel_size=5, n_groups=8, cond_predict_scale=True,
    )

def fit_normalizer(episodes):
 upstream()
 from diffusion_policy.model.common.normalizer import LinearNormalizer,SingleFieldLinearNormalizer
 from diffusion_policy.common.normalize_util import get_image_range_normalizer
 n=LinearNormalizer();n['action']=SingleFieldLinearNormalizer.create_fit(np.concatenate([x[1] for x in episodes]));n['state']=SingleFieldLinearNormalizer.create_fit(np.concatenate([x[0] for x in episodes]))
 for v in ['wrist_left','wrist_right']:n[v]=get_image_range_normalizer()
 return n

def model_inputs(states,images,device):
 rgb=images.to(device=device,dtype=torch.float32).permute(0,1,2,5,3,4).div_(255)
 return dict(state=states.to(device),wrist_left=rgb[:,:,0],wrist_right=rgb[:,:,1])

@torch.inference_mode()
def predict_actions(policy,obs,noise=None):
 # Same upstream predict_action path; allow paired supplied noise for diagnostics.
 if noise is None:return policy.predict_action(obs)['action']
 normalized=policy.normalizer.normalize(obs);n=next(iter(normalized.values()));b=n.shape[0]
 from diffusion_policy.common.pytorch_util import dict_apply
 cond=policy.obs_encoder(dict_apply(normalized,lambda x:x[:,:policy.n_obs_steps].reshape(-1,*x.shape[2:]))).reshape(b,-1)
 sample=noise.clone();scheduler=policy.noise_scheduler;scheduler.set_timesteps(policy.num_inference_steps)
 for t in scheduler.timesteps:sample=scheduler.step(policy.model(sample,t,global_cond=cond),t,sample).prev_sample
 actions=policy.normalizer['action'].unnormalize(sample)
 start = policy.n_obs_steps - 1
 return actions[:, start:start + policy.n_action_steps]

def load_policy(checkpoint, device="cuda"):
    from .native_contract import checkpoint_input_contract

    metadata = json.loads((checkpoint / "wrist_dp.json").read_text())
    contract = checkpoint_input_contract(metadata)
    if metadata["upstream_commit"] != COMMIT:
        raise ValueError("Native DP upstream commit differs")
    policy = create_policy(
        metadata["preprocessing"], use_dinov2=uses_dinov2(metadata), pretrained=False,
        horizon=contract["horizon"], action_steps=contract["n_action_steps"],
    )
    weights = torch.load(checkpoint / "policy.pt", map_location="cpu", weights_only=True)
    policy.load_state_dict(weights, strict=True)
    return policy.to(device).eval(), metadata
