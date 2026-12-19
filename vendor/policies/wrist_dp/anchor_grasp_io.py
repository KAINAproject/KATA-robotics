"""Standard input and output metadata for a grasping hand's AnchorReplay DP."""

RELATIVE_PALM = 'latest_grasp_palm'
ABSOLUTE_PALM = 'robot_root'
BOWL_IN_PALM = 'd435_bowl_xyz_in_latest_grasp_palm'
KETTLE_IN_PALM = 'd435_kettle_body_xyz_in_latest_grasp_palm'
CHAKIN_IN_PALM = 'd435_cloth_xyz_in_latest_grasp_palm'
CHASEN_IN_PALM = 'd435_whisk_xyz_in_latest_grasp_palm'
OBJECT_POSITION_POSES = (BOWL_IN_PALM, KETTLE_IN_PALM, CHAKIN_IN_PALM, CHASEN_IN_PALM)
FINAL_GRASP_XYZ = 'final_grasp_xyz_in_latest_palm'


def anchor_grasp_io(grasp_side):
    palm_links = {'left': 'L_hand_base_ver.6', 'right': 'R_hand_base_ver.6'}
    if grasp_side not in palm_links:
        raise ValueError("grasp_side must be 'left' or 'right'")
    return {
        'schema': 'kaina-anchor-grasp-path-v2',
        'grasp_side': grasp_side,
        'camera': f'wrist_{grasp_side}',
        'palm_link': palm_links[grasp_side],
        'inputs': ['whole_target_binary_mask', 'measured_palm_pose_relative_to_latest_grasp_palm'],
        'observation_pose': RELATIVE_PALM,
        'palm_input_shape': [2, 9],
        'history_steps': 2,
        'history_order': 'oldest_first',
        'history_gap_ms': [75, 125],
        'action_frame': 'latest_measured_grasp_palm',
        'action_order': ['dx_m', 'dy_m', 'dz_m', 'rotvec_x_rad', 'rotvec_y_rad', 'rotvec_z_rad'],
        'output_shape': [10, 6],
        'future_ms': list(range(100, 1001, 100)),
        'inference_period_ms': 100,
    }
