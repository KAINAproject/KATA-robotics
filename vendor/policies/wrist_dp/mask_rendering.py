"""Versioned SAM-mask rendering shared by model inputs and image previews.

The packed cache keeps its two candidate masks. union_rgb_v1 discards their
class membership: either candidate marks the same white foreground.
"""
import copy

FIXED_RGB = 'fixed_rgb_v1'
UNION_RGB = 'union_rgb_v1'
PALETTE = dict(background=[0,0,0], meat_toy=[255,0,0], mushroom_toy=[0,255,0], overlap=[255,255,0])
UNION_PALETTE = dict(background=[0,0,0], meat_toy=[255,255,255], mushroom_toy=[255,255,255], overlap=[255,255,255])


def enabled(config):
    mode = (config or {}).get('mask_rendering')
    if mode is not None and mode not in (FIXED_RGB, UNION_RGB):
        raise ValueError(f'Unknown mask rendering: {mode}')
    return mode is not None


def rendering_mode(config=None):
    enabled(config)
    return (config or {}).get('mask_rendering') or FIXED_RGB


def palette(config=None):
    value = UNION_PALETTE if rendering_mode(config) == UNION_RGB else PALETTE
    declared = (config or {}).get('rgb_palette')
    if declared is not None and declared != value:
        raise ValueError('rgb_palette does not match the selected mask_rendering')
    return copy.deepcopy(value)


def rendering_config(config):
    return dict(mask_rendering=rendering_mode(config), rgb_palette=palette(config))


def render_numpy(masks, config=None):
    """Render [..., 2, H, W] binary candidates to [..., 3, H, W], values 0/1."""
    import numpy as np
    if masks.ndim < 3 or masks.shape[-3] != 2:
        raise ValueError('Expected two candidate masks before RGB rendering')
    palette(config)
    if rendering_mode(config) == UNION_RGB:
        union = np.any(masks, axis=-3, keepdims=True).astype(masks.dtype)
        return np.repeat(union, 3, axis=-3)
    return np.concatenate((masks, np.zeros_like(masks[..., :1, :, :])), axis=-3)
