"""Original wrist JPEG DP, optionally resized with its aspect ratio preserved."""
import base64,binascii
import cv2,numpy as np
from .contract import VIEWS,IMAGE_KEYS,OBS_STEPS,HORIZON,ACTION_STEPS,FPS,ROTATION_DEGREES,SOURCE_HW
from kaina_policy.interfaces.kaina import KAINA_POLICY_JOINT_NAMES,KAINA_COMMAND_NAMES
from kaina_policy.integrations.wrist_cameras import DEFAULT_SERIALS

# At 10 Hz these match the 20 Hz DP3 training horizon and command duration.
TRAIN_HORIZON = 24
TRAIN_ACTION_STEPS = 20


def validate_prediction_window(horizon, action_steps):
    # The temporal U-Net has two stride-2 downsampling stages.
    if type(horizon) is not int or horizon < 4 or horizon % 4:
        raise ValueError('Native Wrist DP horizon must be a positive multiple of four')
    if type(action_steps) is not int or not 1 <= action_steps <= horizon - OBS_STEPS + 1:
        raise ValueError('Native Wrist DP action steps must fit the prediction window')


def validate_preprocessing(c):
 if c.get('schema_version') not in (8,9) or c.get('mask_backend')!='none' or c.get('fisheye_correction') is not False or c.get('crop') is not None:raise ValueError('Requires original wrist RGB without fisheye correction, crop or masks')
 if c['schema_version']==8:
  if c.get('resize') is not None or c.get('image_size_hw')!=list(SOURCE_HW):raise ValueError('Schema8 requires original1280x720 RGB')
 else:
  h,w=c.get('image_size_hw',[0,0]);resize=c.get('resize')
  if type(h) is not int or type(w) is not int or not (0<h<SOURCE_HW[0] and 0<w<SOURCE_HW[1]) or h*SOURCE_HW[1]!=w*SOURCE_HW[0]:raise ValueError('Resized images must preserve the original16:9 aspect ratio')
  if resize!=dict(size_hw=[h,w],interpolation='area',keep_aspect_ratio=True):raise ValueError('Requires an explicit aspect-preserving INTER_AREA resize')
 if any(k in c for k in ['segmentation','hand_roi','max_depth_m','depth_backend','rectified_horizontal_fov_degrees','rgb_long_edge']):raise ValueError('Native input cannot carry geometry, ROI or depth processing')
 if c.get('rotation_degrees')!=180 or c.get('rotation_applied_by')!='camera_capture':raise ValueError('Recorded and live capture already supply180deg camera orientation')
 if set(c['cameras'])!=set(VIEWS):raise ValueError('Requires two wrist cameras')
 for v in VIEWS:
  if c['cameras'][v]['serial']!=DEFAULT_SERIALS[v.removeprefix('wrist_')]:raise ValueError('Camera serial differs')
 return c

def input_contract(c, *, horizon=HORIZON, action_steps=ACTION_STEPS):
 validate_preprocessing(c)
 validate_prediction_window(horizon, action_steps)
 processing='Decode original JPEG RGB at1280x720; no pixel selection, geometric warp, resampling or byte LUT'
 if c['resize'] is not None:
  h,w=c['image_size_hw'];processing=f'Decode original JPEG RGB at1280x720, then resize the complete frame to{w}x{h} with OpenCV INTER_AREA; no crop, mask, geometric warp or byte LUT'
 return dict(source_size_hw=list(SOURCE_HW),image_size_hw=list(c['image_size_hw']),rotation_degrees=180,rotation_applied_by='camera_capture',mask_backend='none',fisheye_correction=False,resize=c['resize'],crop=None,image_keys=list(IMAGE_KEYS),fps=FPS,n_obs_steps=OBS_STEPS,horizon=horizon,n_action_steps=action_steps,state_names=list(KAINA_POLICY_JOINT_NAMES),action_names=list(KAINA_COMMAND_NAMES),action_representation='absolute_radians',image_processing=processing,image_normalization=dict(kind='original_real_image_chain',jpeg_to_float_scale=1/255,image_range_scale=2.,image_range_offset=-1.,encoder_mean=[.485,.456,.406],encoder_std=[.229,.224,.225]))


def checkpoint_input_contract(metadata):
    saved = metadata['input_contract']
    expected = input_contract(
        metadata['preprocessing'], horizon=saved['horizon'], action_steps=saved['n_action_steps'],
    )
    if saved != expected:
        raise ValueError('Native DP checkpoint input contract differs')
    return expected

def decode_jpeg_bytes(data):
 if not data.startswith(b'\xff\xd8'):raise ValueError('Expected original wrist JPEG')
 bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
 if bgr is None or bgr.shape!=(*SOURCE_HW,3):raise ValueError('Expected1280x720 native wrist image')
 return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

def prepare_jpeg_bytes(data,preprocessing):
 validate_preprocessing(preprocessing)
 rgb=decode_jpeg_bytes(data)
 if preprocessing['resize'] is not None:
  h,w=preprocessing['image_size_hw'];rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
 return rgb

def decode_native_jpeg(encoded,preprocessing=None):
 if not isinstance(encoded,str):raise ValueError('Expected base64 wrist JPEG')
 try:data=base64.b64decode(encoded,validate=True)
 except binascii.Error as e:raise ValueError('Invalid base64 wrist JPEG') from e
 return decode_jpeg_bytes(data) if preprocessing is None else prepare_jpeg_bytes(data,preprocessing)
