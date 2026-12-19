"""Left-wrist / left-palm diffusion policy for measured approach waypoints."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .anchor_grasp_io import ABSOLUTE_PALM, BOWL_IN_PALM, CHAKIN_IN_PALM, CHASEN_IN_PALM, KETTLE_IN_PALM, OBJECT_POSITION_POSES, FINAL_GRASP_XYZ, RELATIVE_PALM
from .cupmovev3_umi_servo import load_umi_encoder
from .ee_mask_resnet import precision_context
from .native_model import upstream
from .umi_ee_dp import pose_features

PROFILE = 'yakancatch_left_path_20x6_v1'
BOWL_FAMILY = 'bowl_family_final_xyz_v1'
BOWL_HANDS = {'right-cup': 'right', 'left-cup': 'left', 'tall-tea-bowl': 'right',
              'flat-tea-bowl': 'right', 'left-bowl-approach': 'left'}
HORIZONS = {PROFILE: 20, 'yakancatch_left_path_5x6_v1': 5, 'yakancatch_left_path_10x6_v1': 10,
            'chakincatch_right_path_10x6_v1': 10, 'cup_pick_right_path_10x6_v1': 10,
            'cup_pick_left_path_10x6_v1': 10,
            'chakincatch_right_path_20x6_v1': 20, 'cup_pick_right_path_20x6_v1': 20,
            'cup_pick_left_path_20x6_v1': 20, 'cup_pick_right_final_xyz_v1': 1, 'cup_pick_left_final_xyz_v1': 1,
            'yakancatch_left_final_xyz_v1': 1, BOWL_FAMILY: 1,
            'chakin_right_final_xyz_v1': 1, 'chasen_right_final_xyz_v1': 1}


def palm_state(palms, observation_pose=ABSOLUTE_PALM):
    palms = np.asarray(palms, dtype=np.float64)
    if palms.shape[-3:] != (2,4,4) or not np.isfinite(palms).all():
        raise ValueError('Expected two measured grasp-palm SE(3) matrices in the native root')
    if observation_pose == RELATIVE_PALM:
        relative = np.linalg.solve(palms[..., -1:, :, :], palms)
        relative[..., -1, :, :] = np.eye(4)
        palms = relative
    elif observation_pose != ABSOLUTE_PALM:
        raise ValueError(f'Unknown grasp-palm observation frame: {observation_pose}')
    return pose_features(palms).astype(np.float32)


def bowl_in_latest_palm(latest_palm, bowl_xyz):
    """UMI inter-EEF translation, with the bowl observed in the latest grasp-palm frame."""
    palm = np.asarray(latest_palm, dtype=np.float64)
    xyz = np.asarray(bowl_xyz, dtype=np.float64)
    if palm.shape[-2:] != (4, 4) or xyz.shape != (*palm.shape[:-2], 2, 3):
        raise ValueError('Expected one latest palm transform and two measured bowl centers per window')
    if not np.isfinite(palm).all() or not np.isfinite(xyz).all():
        raise ValueError('Missing palm transform or D435 bowl position')
    return ((xyz - palm[..., None, :3, 3]) @ palm[..., :3, :3]).astype(np.float32)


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
def gemini_rgb_features(visual, config, jpegs):
    frames = []
    for jpeg in jpegs:
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Invalid external camera color JPEG')
        image = cv2.resize(image, (512,512), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    backbone = visual.key_model_map['gemini336']
    transform = visual.key_transform_map['gemini336']
    device = next(backbone.parameters()).device
    rgb = torch.as_tensor(np.stack(frames), device=device).permute(0,3,1,2).float().div_(255)
    with precision_context(config):
        return backbone(transform(rgb)).float()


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
        self.action_target = config.get('action_target', 'future_palm_path')
        self.pickup_skill = config.get('pickup_skill')
        self.bowl_kinematics = config.get('bowl_kinematics')
        self.ee_kinematics = config.get('ee_kinematics', self.bowl_kinematics)
        self.bowl_offsets = config.get('bowl_offsets_root_m')
        self.bowl_task = None
        if (self.bowl_offsets is not None) != (config['profile'] == BOWL_FAMILY):
            raise ValueError('The joint bowl policy requires its task-specific offsets')
        if self.bowl_offsets is not None:
            if (config.get('bowl_task_order') != list(BOWL_HANDS) or set(self.bowl_offsets) != set(BOWL_HANDS)
                    or any(np.shape(v) != (3,) or not np.isfinite(v).all() for v in self.bowl_offsets.values())):
                raise ValueError('Invalid bowl task conditioning or reference offsets')
        self.reference_grasp_offset = config.get('reference_grasp_offset_root_m')
        if self.reference_grasp_offset is not None:
            offset = np.asarray(self.reference_grasp_offset, dtype=float)
            if self.action_target != FINAL_GRASP_XYZ or offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError('Expected a finite demonstrated object-to-grasp XYZ')
        self.action_dim = 3 if self.action_target == FINAL_GRASP_XYZ else 6
        self.observation_pose = config.get('observation_pose', ABSOLUTE_PALM)
        self.wrist_encoding = config.get('wrist_encoding')
        self.scene_camera = config.get('scene_camera')
        self.image_dim = 1024 if self.scene_camera else 512
        self.velocity_decay = config.get('velocity_decay', 0.)
        self.state_dim = 3 if self.observation_pose in OBJECT_POSITION_POSES else 9
        if self.bowl_offsets is not None:
            self.state_dim += len(BOWL_HANDS)
        self.ablate_bowl_position = config.get('ablate_bowl_position', False)
        if self.observation_pose in OBJECT_POSITION_POSES and (self.scene_camera or self.velocity_decay):
            raise ValueError('Object-relative DP requires a single wrist view and direct action prediction')
        if self.ablate_bowl_position and self.observation_pose != BOWL_IN_PALM:
            raise ValueError('Bowl-position ablation requires a bowl-relative policy')
        if HORIZONS.get(config['profile']) != self.horizon:
            raise ValueError('Unexpected left-path profile or horizon')
        if self.horizon == 1 or self.action_target != 'future_palm_path':
            expected = {'cup_pick_right_final_xyz_v1': ('right', BOWL_IN_PALM),
                        BOWL_FAMILY: ('both', BOWL_IN_PALM),
                        'cup_pick_left_final_xyz_v1': ('left', BOWL_IN_PALM),
                        'yakancatch_left_final_xyz_v1': ('left', KETTLE_IN_PALM),
                        'chakin_right_final_xyz_v1': ('right', CHAKIN_IN_PALM),
                        'chasen_right_final_xyz_v1': ('right', CHASEN_IN_PALM)}
            if (self.horizon != 1 or self.action_target != FINAL_GRASP_XYZ or self.ablate_bowl_position
                    or expected.get(config['profile']) != (self.grasp_side, self.observation_pose)):
                raise ValueError('Final grasp XYZ requires the matching hand and object position')
        stride = 2 ** (len(config['unet_dims']) - 1)
        self.right_pad = (-self.horizon) % stride
        self.ticks=config['ddim_ticks']
        self.vision=nn.Sequential(nn.Linear(self.image_dim,64),nn.LayerNorm(64),nn.SiLU())
        self.pose=nn.Sequential(nn.Linear(self.state_dim,32),nn.LayerNorm(32),nn.SiLU())
        self.denoiser=ConditionalUnet1D(self.action_dim,global_cond_dim=2*(64+32),diffusion_step_embed_dim=64,
            down_dims=config['unet_dims'],kernel_size=3,n_groups=8,cond_predict_scale=True)
        n=config['diffusion_steps']
        self.register_buffer('alpha',torch.cos((torch.arange(n)/(n-1)+.008)/1.008*torch.pi/2).square().clamp(.0001,.9999))
        for name,dim in [('image',self.image_dim),('state',self.state_dim),('action',self.action_dim)]:
            shape = (self.horizon, dim) if name == 'action' and self.velocity_decay else (dim,)
            self.register_buffer(name+'_mean',torch.zeros(shape))
            self.register_buffer(name+'_scale',torch.ones(shape))
        if self.velocity_decay:
            times = self.velocity_decay ** torch.arange(1, self.horizon+1, dtype=torch.float32)
            self.register_buffer('motion_weights', times.cumsum(0).view(1, -1, 1))

    def select_bowl_task(self, task):
        """Bind shared weights to the requested wrist encoder, end-point prior and task code."""
        if self.bowl_offsets is None or task not in self.bowl_offsets:
            raise ValueError(f'Unknown task for joint bowl checkpoint: {task}')
        self.bowl_task = task
        self.grasp_side = BOWL_HANDS[task]
        self.pickup_skill = None if task == self.grasp_side + '-cup' else task
        self.reference_grasp_offset = self.bowl_offsets[task]

    def state_features(self, palms, bowl_xyz=None):
        if self.observation_pose in OBJECT_POSITION_POSES:
            xyz = bowl_in_latest_palm(palms[..., -1, :, :], bowl_xyz)
            if self.bowl_offsets is None:
                return xyz
            if self.bowl_task is None:
                raise ValueError('Select the bowl task before predicting')
            task = np.zeros((*xyz.shape[:-1], len(BOWL_HANDS)), dtype=np.float32)
            task[..., list(BOWL_HANDS).index(self.bowl_task)] = 1
            return np.concatenate((xyz, task), axis=-1)
        return palm_state(palms, self.observation_pose)

    def grasp_offset_in_palm(self, palms):
        rotation = palms[..., -1, :3, :3]
        return np.einsum('i,...ij->...j', self.reference_grasp_offset, rotation)[...,None,:].astype(np.float32)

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
        if image.shape[1:]!=(2,self.image_dim) or state.shape!=(len(image),2,self.state_dim):
            raise ValueError('Unexpected grasp camera or observation state shape')
        visual=self.vision((image-self.image_mean)/self.image_scale)
        normalized = (state-self.state_mean)/self.state_scale
        measured=self.pose(torch.zeros_like(normalized) if self.ablate_bowl_position else normalized)
        return torch.cat([visual,measured],dim=-1).flatten(1)

    def denoise(self, action, time, cond):
        # U-Net down/up sampling needs a multiple of its total stride.
        if self.right_pad:
            action = torch.cat((action, action[:, -1:].expand(-1, self.right_pad, -1)), dim=1)
        return self.denoiser(action,time,global_cond=cond)[:, :self.horizon]

    def sample_with_noise(self,image,state,noise,*,grasp_offset=None):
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
        if self.action_target == FINAL_GRASP_XYZ:
            goal = state[:, -1:, :3] + path
            if self.reference_grasp_offset is not None:
                if grasp_offset is None or grasp_offset.shape != goal.shape:
                    raise ValueError('Missing demonstrated grasp offset in the latest palm')
                goal = goal + grasp_offset
            return goal
        return path + self.motion_prior(state) if self.velocity_decay else path

    @torch.inference_mode()
    def sample(self,image,state,seed=156,*,grasp_offset=None):
        noise=torch.randn((1,self.horizon,self.action_dim),generator=torch.Generator(device='cpu').manual_seed(seed))
        return self.sample_with_noise(image,state,noise.to(image),grasp_offset=grasp_offset)


def load_path(checkpoint,device='cuda',*,bowl_task=None):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['profile'] not in HORIZONS or saved['config']['profile']!=saved['profile']:
        raise ValueError('Unexpected left-palm path checkpoint')
    model=LeftPathDP(saved['config'])
    model.load_state_dict(saved['weights'],strict=True)
    if bowl_task is not None:
        model.select_bowl_task(bowl_task)
    return model.to(device).eval()


@torch.inference_mode()
def predict_path(model,encoder,encoder_config,masks,left_palms,seed=156):
    image=left_features(encoder,encoder_config,masks)[None]
    state=torch.as_tensor(model.state_features(left_palms),device=image.device)[None]
    return model.sample(image,state,seed)[0].cpu().numpy()
