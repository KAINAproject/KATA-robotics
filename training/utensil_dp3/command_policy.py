"""D435 + measured-state DP3 for a single absolute chasen command trajectory."""
from train_xy import XYPolicy, torch, nn, table_xy, np, Path, SOURCE, json
from eval_xy import rot

def inputs(cloud, origin, state):
    cloud=np.asarray(cloud,dtype=np.float32)
    state=np.asarray(state,dtype=np.float32)
    if cloud.shape!=(2,1024,3) or state.shape!=(28,) or np.linalg.norm(cloud,axis=-1).max()>.100001:
        raise ValueError('Bad measured observation shape or crop')
    x=np.r_[cloud.reshape(-1),table_xy(origin),state].astype('f')
    if x.shape!=(6174,) or not np.isfinite(x).all():
        raise ValueError('Invalid DP3 observation')
    return x

def pack(position,r,finger):
    return torch.cat((position,r[...,0],r[...,1],finger),-1)

def relative(y,anchor):
    """Invertible command normalization around the causal anchor pose. Fingers stay absolute."""
    start=anchor[:,None,:9]
    return pack(y[...,:3]-start[...,:3],rot(y)@rot(start).transpose(-1,-2),y[...,9:])

def absolute(z,anchor):
    start=anchor[:,None,:9]
    return pack(z[...,:3]+start[...,:3],rot(z)@rot(start),z[...,9:])

class CommandDP3(XYPolicy):
    def __init__(self,anchor='measured'):
        super().__init__()
        if anchor not in ('measured','last_command'):
            raise ValueError('Unknown EE pose anchor')
        self.anchor=anchor
        self.state_project=nn.Sequential(nn.Linear(28,96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,512,bias=False))
        self.register_buffer('state_center',torch.zeros(28))
        self.register_buffer('state_scale',torch.ones(28))
        # Per-phase normalization preserves the raw command timing and closed plateaus.
        self.mean=torch.zeros(16,21)
        self.scale=torch.ones(16,21)

    def encode(self,x):
        cond=super().encode(x[:,:-28])
        state=((x[:,-28:]-self.state_center)/self.state_scale).clamp(-3,3)
        return cond+self.state_project(state)

    def pose_origin(self,x,base):
        # Never feed the handoff command to the network or use a future target.
        if self.anchor=='measured':
            return x[:,-28:-19]
        if base is None or base.shape!=(len(x),21):
            raise ValueError('Expected last command at observation time, in the same frame')
        return base[:,:9]

    def fit_normalization(self,x,y,base=None):
        state=x[:,-28:]
        xy=x[:,-30:-28]
        self.center.copy_(xy.mean(0))
        self.spread.copy_(xy.std(0,unbiased=False).clamp_min(.015))
        self.state_center.copy_(state.mean(0))
        floor=x.new_tensor([.005]*3+[.025]*6+[.025]*7+[.1]*12)
        self.state_scale.copy_(torch.maximum(state.std(0,unbiased=False),floor))
        origin=self.pose_origin(x,base)
        z=relative(y,origin)
        self.mean.copy_(z.quantile(.5,dim=0))
        self.scale.copy_(z.std(0,unbiased=False).clamp_min(.0001))
        torch.testing.assert_close(absolute(z,origin),y,atol=1e-5,rtol=1e-5)
        return (z-self.mean)/self.scale

    @torch.inference_mode()
    def command(self,x,seed=43,*,base=None):
        """Return xyz in initial object frame, 6D command orientation, 12 absolute finger targets."""
        from closure_train import infer
        return absolute(infer(self,x,'dp3',seed),self.pose_origin(x,base))

def load_checkpoint(path,device='cuda'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=ck['config']
    if (cfg['kind']!='chasen-command-dp3' or cfg['contract']['version']!='chasen-command-closure-v1'
            or cfg['contract']['state'][9:]!=cfg['contract']['joint_order'][:19]
            or cfg['contract']['action'][9:]!=cfg['contract']['command_names'][7:19]
            or cfg['contract']['horizon']!=16):
        raise ValueError('Wrong closure policy contract')
    from train_xy import TABLE
    np.testing.assert_array_equal(np.asarray(cfg['table']),TABLE)
    model=CommandDP3(cfg.get('pose_anchor','measured'))
    model.load_state_dict(ck['model'],strict=True)
    return model.to(device).eval(),ck
