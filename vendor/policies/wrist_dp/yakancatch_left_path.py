"""Left-wrist / left-palm diffusion policy for measured approach waypoints."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .cupmovev3_umi_servo import load_umi_encoder
from .ee_mask_resnet import precision_context
from .native_model import upstream
from .umi_ee_dp import pose_features

PROFILE = 'yakancatch_left_path_20x6_v1'
HORIZONS = {PROFILE: 20, 'yakancatch_left_path_5x6_v1': 5, 'yakancatch_left_path_10x6_v1': 10,
            'chakincatch_right_path_10x6_v1': 10, 'cup_pick_right_path_10x6_v1': 10,
            'cup_pick_left_path_10x6_v1': 10}


def palm_state(palms):
    palms = np.asarray(palms)
    if palms.shape[-3:] != (2,4,4) or not np.isfinite(palms).all():
        raise ValueError('Expected two measured left-palm SE(3) matrices in the native root')
    return pose_features(palms).astype(np.float32)


def load_wrist_encoder(path, device, side):
    if side not in ('left','right'):
        raise ValueError('Expected a left or right wrist')
    encoder,config = load_umi_encoder(Path(path),device)
    name=f'wrist_{side}'
    return nn.Sequential(encoder.key_transform_map[name],
                         encoder.key_model_map[name]).eval().requires_grad_(False), config


def load_left_encoder(path, device):
    return load_wrist_encoder(path,device,'left')


@torch.inference_mode()
def left_feature(encoder, config, mask):
    if mask.shape!=(224,392) or mask.dtype!=np.bool_:
        raise ValueError('Expected a rectified 224x392 binary kettle mask')
    device=next(encoder.parameters()).device
    plane=cv2.resize(mask.astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST)
    image=torch.as_tensor(plane,device=device,dtype=torch.float32)[None,None].expand(1,3,512,512)
    with precision_context(config):
        return encoder(image.contiguous(memory_format=torch.channels_last)).float()


@torch.inference_mode()
def left_features(encoder, config, masks):
    masks = np.asarray(masks)
    if masks.shape!=(2,224,392) or masks.dtype!=np.bool_:
        raise ValueError('Expected two rectified 224x392 binary kettle masks')
    return torch.cat([left_feature(encoder, config, mask) for mask in masks])


class LeftPathDP(nn.Module):
    def __init__(self, config):
        super().__init__()
        upstream()
        from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
        self.horizon=config['horizon']
        self.grasp_side=config.get('grasp_side','left')
        self.velocity_decay = config.get('velocity_decay', 0.)
        if HORIZONS.get(config['profile']) != self.horizon:
            raise ValueError('Unexpected left-path profile or horizon')
        stride = 2 ** (len(config['unet_dims']) - 1)
        self.right_pad = (-self.horizon) % stride
        self.ticks=config['ddim_ticks']
        self.vision=nn.Sequential(nn.Linear(512,64),nn.LayerNorm(64),nn.SiLU())
        self.pose=nn.Sequential(nn.Linear(9,32),nn.LayerNorm(32),nn.SiLU())
        self.denoiser=ConditionalUnet1D(6,global_cond_dim=2*(64+32),diffusion_step_embed_dim=64,
            down_dims=config['unet_dims'],kernel_size=3,n_groups=8,cond_predict_scale=True)
        n=config['diffusion_steps']
        self.register_buffer('alpha',torch.cos((torch.arange(n)/(n-1)+.008)/1.008*torch.pi/2).square().clamp(.0001,.9999))
        for name,dim in [('image',512),('state',9),('action',6)]:
            shape = (self.horizon, dim) if name == 'action' and self.velocity_decay else (dim,)
            self.register_buffer(name+'_mean',torch.zeros(shape))
            self.register_buffer(name+'_scale',torch.ones(shape))
        if self.velocity_decay:
            times = self.velocity_decay ** torch.arange(1, self.horizon+1, dtype=torch.float32)
            self.register_buffer('motion_weights', times.cumsum(0).view(1, -1, 1))

    def motion_prior(self, state):
        # One observed palm displacement, transported into the current palm's axes.
        rows = state[...,3:].reshape(-1, 2, 2, 3)
        third = torch.linalg.cross(rows[:,:,0], rows[:,:,1])
        rotations = torch.cat((rows, third[:,:,None,:]), dim=2)
        prev, now = rotations[:,0], rotations[:,1]
        displacement = now.transpose(1,2) @ (state[:,1,:3] - state[:,0,:3]).unsqueeze(-1)
        turn = prev.transpose(1,2) @ now
        axis = .5 * torch.stack((turn[:,2,1]-turn[:,1,2], turn[:,0,2]-turn[:,2,0],
                                  turn[:,1,0]-turn[:,0,1]), dim=-1)
        sine = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
        cosine = .5 * (turn.diagonal(dim1=1, dim2=2).sum(-1,keepdim=True)-1)
        angle = torch.atan2(sine, cosine)
        rotvec = axis * torch.where(sine > 1e-6, angle / sine.clamp_min(1e-6), 1.)
        return torch.cat((displacement.squeeze(-1), rotvec), dim=-1)[:,None] * self.motion_weights

    def condition(self,image,state):
        if image.shape[1:]!=(2,512) or state.shape!=(len(image),2,9):
            raise ValueError('Expected [batch,2,512] left mask features and [batch,2,9] left palm features')
        visual=self.vision((image-self.image_mean)/self.image_scale)
        measured=self.pose((state-self.state_mean)/self.state_scale)
        return torch.cat([visual,measured],dim=-1).flatten(1)

    def denoise(self, action, time, cond):
        # U-Net down/up sampling needs a multiple of its total stride.
        if self.right_pad:
            action = torch.cat((action, action[:, -1:].expand(-1, self.right_pad, -1)), dim=1)
        return self.denoiser(action,time,global_cond=cond)[:, :self.horizon]

    def sample_with_noise(self,image,state,noise):
        cond=self.condition(image,state)
        action=noise.expand(len(image),-1,-1)
        for i,tick in enumerate(self.ticks):
            ts=torch.full((len(image),),tick,dtype=torch.long,device=image.device)
            clean=self.denoise(action,ts,cond)
            if i+1<len(self.ticks):
                a,b=self.alpha[tick],self.alpha[self.ticks[i+1]]
                epsilon=(action-a.sqrt()*clean)/(1-a).sqrt()
                action=b.sqrt()*clean+(1-b).sqrt()*epsilon
        path = self.action_mean + self.action_scale*clean
        return path + self.motion_prior(state) if self.velocity_decay else path

    @torch.inference_mode()
    def sample(self,image,state,seed=156):
        noise=torch.randn((1,self.horizon,6),generator=torch.Generator(device='cpu').manual_seed(seed))
        return self.sample_with_noise(image,state,noise.to(image))


def load_path(checkpoint,device='cuda'):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['profile'] not in HORIZONS or saved['config']['profile']!=saved['profile']:
        raise ValueError('Unexpected left-palm path checkpoint')
    model=LeftPathDP(saved['config'])
    model.load_state_dict(saved['weights'],strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict_path(model,encoder,encoder_config,masks,left_palms,seed=156):
    image=left_features(encoder,encoder_config,masks)[None]
    state=torch.as_tensor(palm_state(left_palms),device=image.device)[None]
    return model.sample(image,state,seed)[0].cpu().numpy()
