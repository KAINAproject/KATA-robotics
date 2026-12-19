"""GPU service for the pinned object-frame chasen DP3."""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import json

import numpy as np
import torch
from torch import nn
from kata.chasen_dp3 import unpack_pair
from policies.wrist_dp import native_model

if Path('/source/assets/upstream').is_dir():
    native_model.SOURCE = Path('/source/assets/upstream')
native_model.upstream()
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D

class Policy(nn.Module):
    sample_shape = (16, 21)

    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(3,64),nn.ReLU(),nn.Linear(64,128),nn.ReLU(),
                                   nn.Linear(128,256),nn.LayerNorm(256),nn.ReLU())
        self.net=ConditionalUnet1D(21,global_cond_dim=512,diffusion_step_embed_dim=64,
                down_dims=[64,128,256],kernel_size=3,n_groups=8,cond_predict_scale=True)
        self.register_buffer('mean',torch.zeros(21))
        self.register_buffer('scale',torch.ones(21))
        self.register_buffer('alpha',torch.cos((torch.arange(100)/99+.008)/1.008*torch.pi/2).square().clamp(.0001,.9999))

    def encode(self,x):
        return self.encoder(x*10).amax(2).flatten(1)

    @torch.no_grad()
    def predict(self,x,generator=None):
        cond=self.encode(x)
        y=torch.randn(len(x),*self.sample_shape,device=x.device,generator=generator)
        ticks=torch.linspace(99,0,10).round().long().tolist()
        for i,t in enumerate(ticks):
            clean=self.net(y,torch.full((len(x),),t,device=x.device),global_cond=cond)
            noise=(y-self.alpha[t].sqrt()*clean)/(1-self.alpha[t]).sqrt()
            if t:
                a=self.alpha[ticks[i+1]]
                y=a.sqrt()*clean+(1-a).sqrt()*noise
        return clean*self.scale+self.mean


class TableXYPolicy(Policy):
    """Inference-only table conditioning, using the training checkpoint's fixed frame."""
    def __init__(self, table):
        super().__init__()
        self.table = np.asarray(table, dtype=float)
        if self.table.shape != (4, 4) or not np.isfinite(self.table).all():
            raise ValueError("Invalid DP3 training table")
        self.project = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 512, bias=False))
        self.register_buffer("center", torch.zeros(2))
        self.register_buffer("spread", torch.ones(2))

    def encode(self, x):
        features = super().encode(x[:, :-2].reshape(-1, 2, 1024, 3))
        return features + self.project(((x[:, -2:] - self.center) / self.spread).clamp(-3, 3))

    def table_xy(self, origin):
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("Missing or invalid DP3 object origin")
        return ((origin - self.table[:3, 3]) @ self.table[:3, :2]).astype(np.float32)


class PalmXYZPolicy(TableXYPolicy):
    """16-step policy conditioned on the current object-relative palm."""
    def __init__(self, table):
        super().__init__(table)
        self.ee_project = nn.Sequential(nn.Linear(3,32), nn.SiLU(), nn.Linear(32,512,bias=False))
        self.register_buffer('ee_center', torch.zeros(3))
        self.register_buffer('ee_spread', torch.ones(3))

    def encode(self, x):
        xyz = (x[:, -3:] - self.ee_center) / self.ee_spread
        return super().encode(x[:, :-3]) + self.ee_project(xyz.clamp(-3, 3))


class CupPosePolicy(PalmXYZPolicy):
    """One object-relative palm position and two rotation columns."""
    sample_shape = (1, 9)

    def __init__(self, table):
        super().__init__(table)
        self.net = ConditionalUnet1D(9, global_cond_dim=512, diffusion_step_embed_dim=64,
                down_dims=[64,128,256], kernel_size=1, n_groups=8, cond_predict_scale=True)
        for block in [*self.net.down_modules, *self.net.up_modules]:
            block[-1] = nn.Identity()
        self.mean, self.scale = torch.zeros(9), torch.ones(9)


class EndpointPolicy(TableXYPolicy):
    def __init__(self, table):
        super().__init__(table)
        del self.net
        self.head = nn.Sequential(nn.Linear(512, 128), nn.SiLU(), nn.Dropout(.15), nn.Linear(128, 3))

    def forward(self, x):
        return self.head(self.encode(x)) * self.scale[:3] + self.mean[:3]


class CommandClosurePolicy(TableXYPolicy):
    """A single D435 pair, measured palm and joints, with the last command as pose origin."""
    def __init__(self, table, bounds):
        super().__init__(table)
        self.bounds = bounds
        self.state_project = nn.Sequential(nn.Linear(28, 96), nn.SiLU(), nn.Dropout(.1),
                                           nn.Linear(96, 512, bias=False))
        self.register_buffer('state_center', torch.zeros(28))
        self.register_buffer('state_scale', torch.ones(28))
        self.mean = torch.zeros(16, 21)
        self.scale = torch.ones(16, 21)

    def encode(self, x):
        state = ((x[:, -28:] - self.state_center) / self.state_scale).clamp(-3, 3)
        return super().encode(x[:, :-28]) + self.state_project(state)

    @staticmethod
    def rotation(x):
        u = x[..., 3:6]
        n = np.cross(u, x[..., 6:9])
        if min(np.linalg.norm(u, axis=-1).min(), np.linalg.norm(n, axis=-1).min()) < .5:
            raise ValueError('Invalid chasen closure rotation')
        u = u / np.linalg.norm(u, axis=-1, keepdims=True)
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        return np.stack((u, np.cross(n, u), n), axis=-1)

    def decode(self, prediction, base):
        # Training predicts a left rotation increment from the last command.
        # Finger channels are already absolute, with no feedback offset to add.
        rotation = self.rotation(prediction) @ self.rotation(base)
        raw = np.column_stack((prediction[:, :3] + base[:3], rotation[:, :, 0],
                               rotation[:, :, 1], prediction[:, 9:]))
        command = raw.copy()
        command[:, 9:] = np.clip(raw[:, 9:], *self.bounds)
        return dict(closure_command=command.tolist(), raw_fingers_rad=raw[:, 9:].tolist(),
                    clipped_values=int(np.count_nonzero(command[:, 9:] != raw[:, 9:])))


@lru_cache(maxsize=2)
def load_command_closure(path, digest, epoch, duration):
    from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES
    if (digest != 'a07196df6fa0929190230868730110e149c2ab1e091254a72be311716394eaf7'
            or sha256(path.read_bytes()).hexdigest() != digest):
        raise ValueError('茶筅の指令予測DP3の重みが異なります')
    ranges = path.with_suffix('.json').read_bytes()
    if sha256(ranges).hexdigest() != '4f6b2ffc0af2e459b49b0566b1cfa1c4461398464f54b6e47271d22663bfaac0':
        raise ValueError('茶筅の指令予測DP3の指の学習範囲が異なります')
    limits = json.loads(ranges)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ck['config']
    data = cfg['contract']
    pose = ['x_m','y_m','z_m','R00','R10','R20','R01','R11','R21']
    if (cfg['kind'] != 'chasen-command-dp3' or cfg['pose_anchor'] != 'last_command'
            or data['version'] != 'chasen-command-closure-v1' or data['duration_s'] != duration
            or cfg['manifest_sha256'] != 'b6cd81d8d8c2db2ac8d0532586ffa5d5e77ed1544679a4a5624cff30df6476ec'
            or ck['epoch'] != epoch or data['horizon'] != 16 or data['crop_radius_m'] != .1
            or data['state'] != pose + list(KAINA_POLICY_JOINT_NAMES[:19])
            or data['action'] != pose + list(KAINA_COMMAND_NAMES[7:19])
            or limits['manifest_sha256'] != cfg['manifest_sha256'] or limits['units'] != 'radian'
            or limits['names'] != data['action'][9:]):
        raise ValueError('茶筅の指令予測DP3の入出力契約が異なります')
    bounds = np.array([limits['lower'], limits['upper']], dtype=np.float32)
    model = CommandClosurePolicy(cfg['table'], bounds)
    model.load_state_dict(ck['model'], strict=True)
    return model.cuda().eval()


@lru_cache(maxsize=8)
def load_policy(path, digest, epoch, kettle=False, target=None, variant=None, endpoint=False):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("茶筅DP3の重みが異なります")
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ck['config']
    if endpoint:
        manifests = {
            'chasen': 'b254ab842367951f41eb3825abe4fe71a780a37ac6f67020e34c107236d6bcba',
            'chakin': 'e2e8d020fa717d45df17ead60af15d6f16324896f5e70ea87fb823b16f25b3f3',
            'caddy': '137a7938948fa7f48600e4b5e0eca9eece76a2e2e164cd91e9918661b139764b',
        }
        if (target not in manifests or cfg.get('kind') != 'vs' or ck['epoch'] != epoch
                or cfg.get('manifest') != manifests[target]):
            raise ValueError('Invalid utensil pregrasp endpoint checkpoint')
        model = EndpointPolicy(cfg['table'])
        model.load_state_dict(ck['model'], strict=True)
        return model.cuda().eval()
    if variant == 'cup_pose':
        pins = {
            'right-cup': ('5c3fa9ad9ae6ec38595914d86f482c0a5e7c080cf1b88f0434d7ac10d5c02abe', 5),
            'left-cup': ('b432454011ad5b8bd288c6a814ffd4bc261ace82b98d17a8ae5b705ca6670cfd', 4),
        }
        if pins.get(target) != (digest, epoch):
            raise ValueError('Unexpected CupCatchReal weights or hand')
        if (ck['epoch'] != epoch or cfg['horizon'] != 1 or cfg['eval_seed'] != 43
                or cfg['inputs'] != ['initial_xyz_1024', 'current_xyz_1024', 'table_center_xy_m',
                                     f'current_{target[:-4]}_ee_minus_initial_cup_center_table_axes_m']
                or cfg['action'] != ['x','y','z','R00','R10','R20','R01','R11','R21']):
            raise ValueError('Invalid CupCatchReal pose contract')
        model = CupPosePolicy(cfg['table'])
        model.load_state_dict(ck['model'], strict=True)
        return model.cuda().eval()
    bowl_manifests = {
        'right-cup': '5bedead7fad7ac31a9313353793ad27821af3ef213b7dad7577a507569c8d14c',
        'left-cup': '5131f3065add71b3eb8d4f8fdfe79aab17ae5d1ec0d47bc3885e1f7fc2e01e40',
    }
    if target in bowl_manifests:
        if (variant != 'weighted' or cfg.get('kind') != variant or ck['epoch'] != epoch
                or cfg.get('manifest') != bowl_manifests[target]):
            raise ValueError('Invalid hand-specific bowl DP3 checkpoint')
        model = TableXYPolicy(cfg['table'])
        model.load_state_dict(ck['model'], strict=True)
        return model.cuda().eval()
    contract = cfg['contract']
    if contract.get('target') != (target if target in ('chakin', 'caddy') else None):
        raise ValueError('Object DP3 checkpoint target mismatch')
    fingers = slice(26,38) if kettle else slice(7,19)
    if kettle and (contract.get('crop_center') != 'initial_handle' or contract['entry_ee_radius_m'] != .125):
        raise ValueError('Invalid kettle crop')
    if variant is not None:
        if (variant not in ('jitter', 'plain', 'ee_xyz') or cfg.get('variant') != variant
                or cfg.get('target') != target or kettle):
            raise ValueError('Invalid DP3 table XY checkpoint')
    elif cfg.get('task') != 'sadocompletev2.7' or cfg.get('horizon') != 16:
        raise ValueError('Invalid point-only DP3 checkpoint')
    if (ck['epoch'] != epoch
            or contract['min_hand_points'] != 16 or contract['crop_radius_m'] != .1
            or contract['action'][:9] != ['x_m','y_m','z_m','R00','R10','R20','R01','R11','R21']
            or contract['action'][9:] != contract['joint_order'][fingers]):
        raise ValueError("茶筅DP3の入出力契約が異なります")
    if variant == 'ee_xyz':
        if target != 'chakin' or epoch != 25 or digest != 'f5ccca022fc8a4791463598751c931bfbd3dcbe5cfae77c4c01528af3b2d33c7':
            raise ValueError('Unexpected chakin EE checkpoint')
        model = PalmXYZPolicy(cfg['table'])
    else:
        model = TableXYPolicy(cfg["table"]) if variant is not None else Policy()
    model.load_state_dict(ck['model'], strict=True)
    return model.cuda().eval()


@lru_cache(maxsize=2)
def load_closure(path, digest, epoch, duration):
    if (digest != '1d5bad3b5627ad1a5ac684e6dc31db50701eee0bd41beb01c50bc17660986504'
            or sha256(path.read_bytes()).hexdigest() != digest):
        raise ValueError('茶筅の握り込みDP3の重みが異なります')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ck['config']
    data = cfg['contract']
    if (cfg['kind'] != 'dp3' or cfg['finger_target'] != 'delta_rad_from_start'
            or data['version'] != 'chasen-relative-closure-v1' or data['duration_s'] != duration
            or cfg['manifest_sha256'] != 'ce7d69f7c06852a3afe37e57c3aa3c87131ee2c2b3f90a5a13e0ba3f589ddfd8'
            or ck['epoch'] != epoch or data['horizon'] != 16 or data['crop_radius_m'] != .1
            or data['action'][9:] != data['joint_order'][7:19]):
        raise ValueError('茶筅の握り込みDP3の入出力契約が異なります')
    model = TableXYPolicy(cfg['table'])
    model.load_state_dict(ck['model'], strict=True)
    return model.cuda().eval()


@torch.inference_mode()
def infer(rule, pair, root=Path('/sadocomplete'), *, origin=None, pregrasp=False, closure=False,
          measured_state=None, base_pose=None):
    if closure:
        if (closure is not True or pregrasp or rule['output_frame'] != 'initial_chasen'
                or not rule.get('endpoint_only') or 'closure' not in rule):
            raise ValueError('Unexpected closure DP3 request')
        rule = {**rule, **rule['closure']}
    if pregrasp:
        if rule['output_frame'] != 'initial_chasen' or 'pregrasp' not in rule:
            raise ValueError('Unexpected pregrasp DP3 request')
        rule = {**rule, **rule['pregrasp']}
    name = rule['checkpoint']
    kettle = rule['output_frame'] == 'initial_kettle'
    if name != Path(name).name or rule['output_frame'] not in {'initial_chasen','initial_kettle','initial_chakin','initial_caddy','initial_right-cup','initial_left-cup'}:
        raise ValueError("Invalid chasen checkpoint")
    target = rule['output_frame'].removeprefix('initial_')
    if closure:
        loader = load_command_closure if rule.get('output') == 'absolute_command' else load_closure
        net = loader(root/name, rule['sha256'], rule['epoch'], rule['duration_s'])
    else:
        net = load_policy(root/name, rule['sha256'], rule['epoch'], kettle, target, rule.get('table_xy'), rule.get('endpoint_only', False))
    x = unpack_pair(pair)
    if x.shape != (2,1024,3) or not np.isfinite(x).all() or np.linalg.norm(x,axis=-1).max() > (.24 if kettle else .100001):
        raise ValueError("Invalid chasen point cloud")
    extra = {}
    if isinstance(net, TableXYPolicy):
        xy = net.table_xy(origin)
        x = np.concatenate((x.reshape(-1), xy))
        extra["table_xy_m"] = xy.tolist()
    if isinstance(net, PalmXYZPolicy):
        state = np.asarray(measured_state, np.float32)
        if state.shape != (3,) or not np.isfinite(state).all() or base_pose is not None:
            raise ValueError('Expected object-relative palm XYZ')
        x = np.concatenate((x, state))
    elif isinstance(net, CommandClosurePolicy):
        state = np.asarray(measured_state, np.float32)
        base = np.asarray(base_pose, np.float32)
        if (state.shape != (28,) or base.shape != (9,)
                or not np.isfinite(state).all() or not np.isfinite(base).all()):
            raise ValueError('Invalid chasen measured state or last commanded pose')
        net.rotation(state)
        x = np.concatenate((x, state))
    elif measured_state is not None or base_pose is not None:
        raise ValueError('Unexpected state for the selected DP3')
    if isinstance(net, EndpointPolicy):
        xyz = net(torch.from_numpy(x[None]).cuda())[0].cpu().numpy()
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError('Invalid pregrasp endpoint')
        return dict(endpoint_xyz_m=xyz.tolist(), sha256=rule['sha256'], **extra)
    gen = torch.Generator(device='cuda').manual_seed(43)
    result = net.predict(torch.from_numpy(x[None]).cuda(), generator=gen)[0].cpu().numpy()
    if result.shape != net.sample_shape or not np.isfinite(result).all():
        raise ValueError("Invalid chasen prediction")
    if isinstance(net, CupPosePolicy):
        return dict(action=result[0].tolist(), sha256=rule["sha256"], **extra)
    if isinstance(net, CommandClosurePolicy):
        return dict(**net.decode(result, base), sha256=rule['sha256'], **extra)
    if closure:
        return dict(closure_delta=result.tolist(), sha256=rule['sha256'], **extra)
    return dict(action=result.tolist(), sha256=rule['sha256'], **extra)
