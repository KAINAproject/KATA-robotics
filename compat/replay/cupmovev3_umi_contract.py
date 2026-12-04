"""Host-side identity for the CupMovev3 UMI inference service."""

NAME = 'wrist_umi_visual_servo_dp'
SCHEMA = 'kaina-cupmovev3-umi-servo-dp-v1'
CAMERAS = ('wrist_left', 'wrist_right', 'gemini336')
SEED = 156


def service_identity(manifest):
    identity = dict(name=NAME, task='cupmovev3', schema=SCHEMA, action_steps=1, seed=SEED, requires_visible_cup=True,
                checkpoint_sha256=manifest['policy_sha256'], detector_sha256=manifest['detector_sha256'],
                encoder_sha256=manifest['encoder_sha256'], input_cameras=list(CAMERAS), history_steps=2)
    if 'finger_input' in manifest:
        identity['finger_input'] = manifest['finger_input']
    return identity
