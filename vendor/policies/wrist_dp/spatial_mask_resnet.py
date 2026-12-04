"""Position-preserving ResNet pooling for fixed-color512 DP; opt-in only."""
import torch
from torch import nn

POOLING = 'spatial_softmax_v1'

def enabled(config):
    value = (config or {}).get('visual_pooling', 'global_average')
    if value not in ('global_average', POOLING):
        raise ValueError(f'Unsupported visual pooling: {value}')
    return value == POOLING

def spatial_expectation(logits, temperature=1.0):
    """Expected (x,y) in [-1,1], x rightward and y downward, one pair per keypoint."""
    if logits.ndim != 4 or temperature <= 0:
        raise ValueError('Expected BCHW logits and positive temperature')
    b,k,h,w = logits.shape
    probabilities = torch.softmax(logits.float().flatten(2)/temperature, dim=-1)
    y,x = torch.meshgrid(torch.linspace(-1,1,h,device=logits.device,dtype=torch.float32),
                         torch.linspace(-1,1,w,device=logits.device,dtype=torch.float32),indexing='ij')
    return torch.stack(((probabilities*x.flatten()).sum(-1),
                        (probabilities*y.flatten()).sum(-1)),dim=-1)

class SpatialSoftmaxPool(nn.Module):
    def __init__(self, channels=512, keypoints=32, temperature=1.0):
        super().__init__()
        if keypoints < 1 or temperature <= 0:
            raise ValueError('Invalid spatial softmax configuration')
        self.keypoints, self.temperature = keypoints, float(temperature)
        self.logits = nn.Conv2d(channels,keypoints,kernel_size=1)
    def forward(self, feature_map):
        coordinates = spatial_expectation(self.logits(feature_map),self.temperature)
        return coordinates.flatten(1).unsqueeze(-1).unsqueeze(-1)

def install(visual, config):
    spec=config['spatial_softmax']
    assert spec == dict(keypoints=32,temperature=1.0,learnable_temperature=False,
                        coordinate_order='xy',coordinate_range=[-1,1],output_dim=512)
    # Head initialization must not perturb the baseline backbone/UNet RNG stream.
    for index,(name,net) in enumerate(visual.key_model_map.items()):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(config['seed']+1000+index)
            net.avgpool = SpatialSoftmaxPool(512,spec['keypoints'],spec['temperature'])
            net.fc = nn.Linear(spec['keypoints']*2,spec['output_dim'])

def head_parameters(visual):
    return [p for net in visual.key_model_map.values()
            for module in (net.avgpool,net.fc) for p in module.parameters()]

def contract(config):
    return dict(pooling='Spatial Softmax32: expected normalized(x,y), then Linear64->512',
                visual_pooling=POOLING,spatial_softmax=dict(config['spatial_softmax']),
                pooling_arithmetic='FP32 probabilities and expected coordinates; backbone/linear BF16 autocast',
                prepool_feature_shape=[512,16,16],camera_output_dim=512)
