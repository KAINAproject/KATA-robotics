"""Fit visible bamboo masks on the reference demonstration; hold out the other tea recording."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from geometry import Camera
from rosbags.rosbag2 import Reader

from kata.modules import read, write
from kata.recorded_grasps import checked, digest
from kaina_policy.integrations.ros2_cdr import Ros2CdrCodec
from training.wrist_dp.grasp_mask import KettleMask


def samples(group, config):
    session = Path('/recordings') / group['session']
    manifest = read(session/'manifest.json')
    if manifest['cameras']['wrist_right']['serial'] != config['cameras']['wrist']['right_serial']:
        raise ValueError('Wrong wrist serial for whisk labels')
    segments = sorted((s for s in manifest['segments'] if s['episode_index']==group['episode']),
                      key=lambda s:s['first_timestamp_ns'])
    origin = segments[0]['first_timestamp_ns']
    camera, codec = Camera(), Ros2CdrCodec()
    images, masks, receipts = [], [], []
    for seg in segments:
        times = [(int(sec), vertices) for sec, vertices in group['frames'].items()
                 if seg['first_timestamp_ns'] <= origin+int(sec)*10**9 <= seg['last_timestamp_ns']]
        if not times:
            continue
        path = session/seg['name']
        checked(next(path.glob('*.mcap')), seg['sha256'])
        with Reader(path) as bag:
            ch, = [c for c in bag.connections if c.topic=='/camera/wrist/right/rgb']
            for sec, vertices in times:
                _, stamp, msg = next(bag.messages([ch], start=origin+sec*10**9))
                image = camera.decode(codec.deserialize_compressed_image(msg)['data'],0)
                mask = np.zeros(image.shape[:2], np.uint8)
                if vertices:
                    cv2.fillPoly(mask, [np.array(vertices, np.int32)], 1)
                images.append(image[:,:,::-1].copy())
                masks.append(mask)
                receipts.append(dict(second=sec,stamp_ns=stamp,mcap_sha256=seg['sha256']))
    if len(masks) != len(group['frames']):
        raise ValueError('Missing annotated exposure')
    return images, masks, receipts


def main():
    dest = Path('/work')
    out = dest/'chasen-mask.pt'
    if out.exists():
        raise FileExistsError(out)
    cfg = read(Path('/source/library/profiles/sadocomplete.json'))
    labels = Path('/source/training/chasen-mask-polygons.json')
    groups = read(labels)
    checked(Path('/reference/visual_servo_dp/camera.json'), cfg['camera_sha256'])
    images, masks, train_receipts = samples(groups['train'],cfg)
    rng = np.random.default_rng(156)
    torch.manual_seed(156)
    torch.set_num_threads(2)
    model = KettleMask().cuda().to(memory_format=torch.channels_last)
    init = checked(Path('/sadocomplete/kettle-mask.pt'),cfg['grasps']['kettle']['mask_sha256'])
    model.load_state_dict(torch.load(init, map_location='cpu', weights_only=True)['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00028)
    model.train()
    for _ in range(240):
        x, y = [], []
        for i in rng.integers(len(images), size=6):
            transform = cv2.getRotationMatrix2D((196,112),rng.uniform(-12,12),rng.uniform(.83,1.16))
            transform[:,2] += rng.uniform([-21,-14],[21,14])
            rgb = cv2.warpAffine(images[i],transform,(392,224),borderMode=cv2.BORDER_REPLICATE)
            target = cv2.warpAffine(masks[i],transform,(392,224),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
            rgb = np.clip(rgb*rng.uniform(.80,1.17)+rng.uniform(-10,10,size=3),0,255).astype(np.uint8)
            if rng.random() < .5:
                rgb, target = rgb[:,::-1], target[:,::-1]
            x.append(rgb)
            y.append(target)
        logits = model(torch.from_numpy(np.stack(x)).cuda().permute(0,3,1,2))
        target = torch.from_numpy(np.stack(y)).cuda().float()
        prob = logits.sigmoid()
        loss = F.binary_cross_entropy_with_logits(logits,target) + 1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    torch.save(dict(model=model.state_dict()),out)
    images, masks, receipts = samples(groups['test'],cfg)
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.float16):
        pred = (model(torch.from_numpy(np.stack(images)).cuda().permute(0,3,1,2))>0).cpu().numpy()
    truth = np.stack(masks).astype(bool)
    iou = (pred & truth).sum((1,2))/(pred | truth).sum((1,2))
    write(dest/'mask-training.json',dict(train=train_receipts,test=receipts,test_iou=iou.tolist(),
          labels_sha256=digest(labels),checkpoint_sha256=digest(out),initial_sha256=digest(init),seed=156,steps=240))
    print('held-out whisk mask IoU',iou,flush=True)


if __name__ == '__main__':
    main()
