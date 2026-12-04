"""Canonical KAINA policy and robot joint ordering."""

KAINA_COMMAND_NAMES = (
    "right_shoulder_pitch", "right_shoulder_roll", "right_upperarm", "right_elbow",
    "right_forearm", "right_wrist_pitch", "right_wrist_yaw", "right_pinky_pip",
    "right_pinky_mp", "right_ring_mp", "right_ring_pip", "right_middle_mp",
    "right_middle_pip", "right_index_mp", "right_index_pip", "right_thumb_cm",
    "right_thumb_mpa", "right_thumb_mpf", "right_thumb_pip", "left_shoulder_pitch",
    "left_shoulder_roll", "left_upperarm", "left_elbow", "left_forearm",
    "left_wrist_pitch", "left_wrist_yaw", "left_pinky_pip", "left_pinky_mp",
    "left_ring_mp", "left_ring_pip", "left_middle_mp", "left_middle_pip",
    "left_index_mp", "left_index_pip", "left_thumb_cm", "left_thumb_mpa",
    "left_thumb_mpf", "left_thumb_pip",
)

# Order used by KainaACT observation.state and action tensors.
KAINA_POLICY_JOINT_NAMES = (
    "Base_link-v1_Revolute-15", "R_shoulder_1_Revolute-16",
    "R_shoulder_2_Revolute-17", "R_upper_arm_Revolute-18", "R_elbow_Revolute-19",
    "R_forearm_Revolute-20", "R_wrist_Revolute-29", "Rpinky_3rd_v5_Revolute-48",
    "Rpinky_base_Revolute-47", "Rring_base_Revolute-43", "Rring_3rd_v5_Revolute-44",
    "Rmiddle_base_Revolute-39", "Rmiddle_3rd_v5_Revolute-40", "Rindex_base_Revolute-35",
    "Rindex_3rd_v5_Revolute-36", "R_handbase_v5-v1_Revolute-30",
    "R_thumb_CM_v5-v1_Revolute-31", "Rthumb_base_v5_Revolute-32",
    "Rthumb_2nd_v5_Revolute-33", "Base_link-v1_Revolute-22",
    "L_shoulder_1_Revolute-23", "L_shoulder_2_Revolute-24", "L_upperarm_Revolute-25",
    "L_elbow_Revolute-26", "L_forearm_Revolute-27", "L_wrist_Revolute-50",
    "Lpinky_3rd_v5_Revolute-69", "Lpinky_base_Revolute-68", "Lring_base_Revolute-64",
    "Lring_3rd_v5_Revolute-65", "Lmiddle_base_Revolute-60",
    "Lmiddle_3rd_v5_Revolute-61", "Lindex_base_Revolute-56",
    "Lindex_3rd_v5_Revolute-57", "L_handbase_v5-v2_Revolute-51",
    "L_thumb_CM_v5-v2_Revolute-52", "Lthumb_base_v5_Revolute-53",
    "Lthumb_2nd_v5_Revolute-54",
)
