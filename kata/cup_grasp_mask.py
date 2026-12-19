"""Grasp-side cup masks in the calibrated wrist view, shared by training and KATA."""
import numpy as np


def cup_masks(detector, jpegs, hand, *, confidence=.25):
    images = [detector.camera.decode(jpeg, hand) for jpeg in jpegs]
    return rectified_cup_masks(detector.model, images, confidence=confidence)


def rectified_cup_masks(model, images, *, confidence=.25):
    results = model.predict(images, imgsz=320, device=0, half=True, conf=confidence,
                                     retina_masks=True, rect=False, verbose=False)
    masks = np.zeros((len(images), 224, 392), dtype=bool)
    for i, result in enumerate(results):
        if result.masks is None:
            continue
        indices = np.flatnonzero(result.boxes.cls.int().cpu().numpy() == 0)
        if len(indices):
            masks[i] = result.masks.data[int(indices[0])].bool().cpu().numpy()
    return masks
