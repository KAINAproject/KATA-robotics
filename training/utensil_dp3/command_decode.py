"""Offline candidate loader. No device I/O, inverse kinematics or motion API."""
import json
from pathlib import Path
from closure_train import sha, torch, np
from command_policy import load_checkpoint, inputs

class OfflineClosure:
    def __init__(self,folder=Path('anchored'),device='cuda'):
        folder=Path(folder)
        self.device=device
        cfg=json.loads((folder/'config.json').read_bytes())
        limits=json.loads((folder/'finger_range.json').read_bytes())
        path=folder/'best.pt'
        if sha(path)!=cfg['checkpoint_sha256']:
            raise ValueError('Checkpoint digest mismatch')
        self.model,ck=load_checkpoint(path,device)
        data=ck['config']['contract']
        if (self.model.anchor!='last_command' or ck['epoch']!=cfg['epoch']
                or limits['manifest_sha256']!=ck['config']['manifest_sha256']
                or limits['names']!=data['command_names'][7:19] or limits['units']!='radian'):
            raise ValueError('Wrong command decoder contract')
        self.bounds=np.array([limits['lower'],limits['upper']],dtype='f')
        if (self.bounds.shape!=(2,12) or not np.isfinite(self.bounds).all()
                or not np.all(self.bounds[0]<=self.bounds[1])):
            raise ValueError('Invalid training ranges')

    @torch.inference_mode()
    def predict(self,cloud,origin,state,base_command,seed=43):
        """Return raw and train-range-bounded (16,21) commands. EE is absolute in both."""
        x=torch.as_tensor(inputs(cloud,origin,state)[None],device=self.device)
        base=np.asarray(base_command,dtype='f')
        if base.shape!=(21,) or not np.isfinite(base).all():
            raise ValueError('Expected the last 21D command in object coordinates')
        y=self.model.command(x,seed,base=torch.as_tensor(base[None],device=self.device))[0].cpu().numpy()
        if y.shape!=(16,21) or not np.isfinite(y).all():
            raise ValueError('Invalid prediction')
        bounded=y.copy()
        bounded[:,9:]=np.clip(y[:,9:],*self.bounds)
        return y,bounded
