"""Standard input and output metadata for a grasping hand's AnchorReplay DP."""


def anchor_grasp_io(grasp_side):
    palm_links = {'left': 'L_hand_base_ver.6', 'right': 'R_hand_base_ver.6'}
    if grasp_side not in palm_links:
        raise ValueError("grasp_side must be 'left' or 'right'")
    return {
        'schema': 'kaina-anchor-grasp-path-v1',
        'grasp_side': grasp_side,
        'camera': f'wrist_{grasp_side}',
        'palm_link': palm_links[grasp_side],
        'inputs': ['whole_target_binary_mask', 'measured_palm_pose_in_robot_root'],
        'history_steps': 2,
        'history_order': 'oldest_first',
        'history_gap_ms': [75, 125],
        'action_frame': 'latest_measured_grasp_palm',
        'action_order': ['dx_m', 'dy_m', 'dz_m', 'rotvec_x_rad', 'rotvec_y_rad', 'rotvec_z_rad'],
        'output_shape': [10, 6],
        'future_ms': list(range(100, 1001, 100)),
        'inference_period_ms': 100,
    }
