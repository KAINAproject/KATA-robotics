"""Run the deployed frozen DP3 on the last four pre-contact observations."""
from train import Path, json, sha, torch
from eval_xy import XYPolicy, predict, np
from train_xy import table_xy

for side in ('right', 'left'):
    root = Path('/source/runs/bowl-dp3-' + side)
    data = root/'dataset'
    model = XYPolicy()
    ck = torch.load(root/'weighted.pt', map_location='cpu', weights_only=True)
    assert ck['config']['manifest'] == sha(data/'manifest.json')
    model.load_state_dict(ck['model'])
    model.cuda().eval()
    inputs, ids = [], []
    for r in json.loads((data/'manifest.json').read_bytes())['episodes']:
        if r['group'] != side+'-cup':
            continue
        ep = r['episode']
        path = data/f'{ep}.npz'
        assert sha(path) == r['sha256']
        with np.load(path) as d:
            for pair in d['pairs'][-4:]:
                inputs.append(np.r_[d['point_cloud'][pair].ravel(), table_xy(d['origin'])])
                ids.append(ep)
    pred = predict(model, torch.tensor(np.stack(inputs), device='cuda')).cpu().numpy()
    np.savez(side+'-features.npz', ids=ids, pred=pred, sha256=sha(root/'weighted.pt'))
