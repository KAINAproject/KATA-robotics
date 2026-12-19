"""Decode the v2.7 candidate on unseen episodes in the initial chasen frame."""
from train import Policy, torch, np, Path, json, hashlib, sample
from torch.nn.functional import normalize

def orientation(x):
    u = normalize(x[..., 3:6], dim=-1)
    w = normalize(torch.cross(u, x[..., 6:9], dim=-1), dim=-1)
    return torch.stack([u, torch.cross(w, u, dim=-1), w], -1)

task = json.loads(Path('/source/library/tasks/sadocompletev2.7.json').read_bytes())
spec = task['chasen_dp3']
path = Path('/source/assets/sadocomplete') / spec['checkpoint']
assert hashlib.sha256(path.read_bytes()).hexdigest() == spec['sha256']
ck = torch.load(path, map_location='cpu', weights_only=True)
assert ck['epoch'] == spec['epoch'] and ck['config']['task'] == task['id']
assert hashlib.sha256(Path('dataset/manifest.json').read_bytes()).hexdigest() == ck['config']['manifest_sha256']
net = Policy()
net.load_state_dict(ck['model'])
net.cuda().eval()
torch.set_float32_matmul_precision('high')
torch.manual_seed(43)
errors = []
out = Path(task['id'])
for row in ck['config']['contract']['episodes']:
    if row['split'] != 'test':
        continue
    ep = row['episode']
    d = dict(np.load(f'dataset/{ep}.npz'))
    samples = [sample(d,i) for i in range(row['samples'])]
    x,y,m = [torch.as_tensor(np.stack([s[k] for s in samples]),device='cuda') for k in ('point_cloud','action','valid')]
    pred = torch.cat([net.predict(b) for b in x.split(32)])
    rot = orientation(pred)
    assert torch.isfinite(pred).all() and (torch.linalg.det(rot)-1).abs().max()<1e-4
    angle = (((rot*orientation(y)).sum((-1,-2))-1)/2).clamp(-1,1).acos().rad2deg()
    errors.append(torch.stack([(pred-y)[...,:3].norm(dim=-1)*1000,angle,(pred-y)[...,9:].abs().mean(-1)],-1)[m])
    np.savez(out/f'test-{ep}.npz',ee_xyz_chasen_m=pred[...,:3].cpu().numpy(),ee_rotation_chasen=rot.cpu().numpy(),
             finger_rad=pred[...,9:].cpu().numpy(),valid=m.cpu().numpy(),teacher=y.cpu().numpy(),
             observation_ns=d['timestamp_ns'][d['pairs'][:,1]],origin=d['origin'],axes=d['axes'])
e=torch.cat(errors)
result=dict(seed=43,episodes=len(errors),valid_steps=len(e),mean_xyz_mm=e[:,0].mean().item(),
            mean_orientation_deg=e[:,1].mean().item(),finger_mae_rad=e[:,2].mean().item())
print(result)
(out/'test.json').write_text(json.dumps(result,indent=2))
