"""Fail-closed contracts for explicit trained-policy inference profiles."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob('*') if p.is_file()):
        digest.update(item.relative_to(path).as_posix().encode())
        digest.update(bytes.fromhex(sha256(item)))
    return digest.hexdigest()


def equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f'training contract mismatch: {label}: expected {expected!r}, got {actual!r}')


def vector(value: Any, size: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f'{label} must contain exactly {size} values')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError(f'{label} must contain finite numbers (boolean is not numeric)')
    return [float(v) for v in value]


class TrainingContract:
    def __init__(self, profile_path: str | Path, *, verify_dataset: bool = False):
        self.path = Path(profile_path).resolve()
        self.root = self.path.parents[1]
        self.profile = json.loads(self.path.read_text())
        self.name = self.profile['runtime']['default_policy']
        self.spec = self.profile['policies'][self.name]
        self.training = self.spec['training_contract']
        equal(self.training['required'], True, 'mandatory validation')
        equal(self.name in ('act', 'dp3'), True, 'supported trained policy')
        for relative, expected in self.training['files_sha256'].items():
            equal(sha256(self.root / relative), expected, f'SHA-256 {relative}')
        if verify_dataset:
            relative = self.training['dataset_path']
            equal(tree_sha256(self.root / relative), self.training['dataset_sha256'], f'dataset SHA-256 {relative}')
        self.dataset_contract = json.loads((self.root / self.training['dataset_contract']).read_text())
        from kaina_policy.interfaces.kaina import KAINA_COMMAND_NAMES, KAINA_POLICY_JOINT_NAMES
        equal(self.dataset_contract['policy_joint_names'], list(KAINA_POLICY_JOINT_NAMES), 'platform state joint order')
        equal(self.dataset_contract['action_names'], list(KAINA_COMMAND_NAMES), 'platform action joint order')
        equal(self.dataset_contract['units'], 'rad', 'units')
        equal(self.dataset_contract['action_mode'], 'absolute_joint_position', 'action mode')
        override = self.spec.get('action_override')
        if override is not None:
            equal(self.name, 'dp3', 'fixed action policy')
            equal(self.dataset_contract.get('dataset_version'), 'v1.1', 'fixed action dataset version')
            equal(self.dataset_contract.get('parent_dataset'), 'pick_place_v1', 'fixed action parent dataset')
            equal(override.get('scope'), 'pick_place_v1_1_only', 'fixed action dataset scope')
            equal(override.get('units'), 'rad', 'fixed action units')
            equal(override.get('mode') in ('initial_state', 'constant'), True, 'fixed action mode')
            action_name = override.get('action_name')
            equal(action_name in self.dataset_contract['action_names'], True, 'fixed action name')
            action_index = self.dataset_contract['action_names'].index(action_name)
            equal(override.get('action_index'), action_index, 'fixed action index')
            equal(self.dataset_contract['policy_joint_names'][action_index],
                  override.get('state_joint_name'), 'fixed action state joint')
            if override['mode'] == 'constant':
                value = override.get('value_rad')
                equal(isinstance(value, (int, float)) and not isinstance(value, bool)
                      and math.isfinite(value), True, 'fixed action constant value')
                equal(self.profile['runtime']['action_min'] <= value <= self.profile['runtime']['action_max'],
                      True, 'fixed action runtime bounds')
        if self.name == 'act':
            equal(self.spec.get('action_execution'), 'chunk_ensemble', 'ACT configured-rate temporal ensembling')
            ensemble = self.spec.get('temporal_ensemble', {})
            equal(ensemble.get('mode'), 'full_overlap', 'ACT Hub ensemble mode')
            equal(ensemble.get('order'), 'newest_first', 'ACT Hub ensemble order')
            equal(ensemble.get('age_by_action_step'), True, 'ACT Hub ensemble action age')
            equal(ensemble.get('coeff_per_action_step'), 0.01, 'ACT Hub ensemble coefficient')
            equal(ensemble.get('max_candidates'), 20, 'ACT Hub ensemble candidate limit')
            from policies.act.state_input import constant_state_features
            stats = json.loads((self.root / self.training['stats_path']).read_text())
            self.constant_state_features = constant_state_features(
                stats['observation.state'], self.dataset_contract['policy_joint_names'])
            override = self.spec['preprocessing'].get('checkpoint_specific_state_input_override', {})
            equal(override.get('scope'), 'one_pinned_checkpoint_only', 'ACT state override scope')
            equal(override.get('applies_to_checkpoint_sha256'), self.training['checkpoint_sha256'],
                  'ACT state override checkpoint digest')
            equal(override.get('trigger'),
                  'the ACT training split has state statistics with min exactly equal to max',
                  'ACT state override trigger')
            equal(override.get('operation'),
                  'replace these values in the ACT model input before MEAN_STD normalization',
                  'ACT state override operation')
            equal(override.get('raw_observation_preserved'), True, 'ACT raw state telemetry preservation')
            equal(override.get('reuse_for_other_checkpoints'), False, 'ACT state override checkpoint-only reuse')
            equal(override.get('reuse_warning'),
                  'One-off exception for the SHA-256 above. Re-audit training statistics and justify a new override for every other checkpoint; this is not a general ACT preprocessing rule.',
                  'ACT state override warning')
            equal(override.get('incident'),
                  'This checkpoint trained L_wrist_Revolute-50 at 0.0523633957 rad only. A live value of 0.2434015274 rad normalized to about 6,780,036 and reduced the predicted arm motion by about six times.',
                  'ACT state override evidence')
            equal(override.get('features'),
                  self.constant_state_features, 'ACT constant state features from training stats')
            info = json.loads((self.root / self.training['dataset_path'] / 'meta/info.json').read_text())
            equal(info['fps'], 20, 'ACT training FPS')
            equal(info['features']['observation.state']['names'], self.dataset_contract['policy_joint_names'], 'ACT training state order')
            equal(info['features']['action']['names'], self.dataset_contract['action_names'], 'ACT training output order')
            equal(info['features']['observation.images.front']['shape'], [360, 640, 3], 'ACT dataset image shape')
        equal(self.profile['runtime']['action_dimension'], 38, 'runtime dimension')
        equal(self.profile['control_loop']['max_hz'], 20, 'control rate')
        equal(self.profile['control_loop']['history_steps'], self.training['history_steps'], 'Hub history')
        equal(self.spec['observation_hz'], 20, 'observation rate')
        equal(self.spec['require_checkpoint'], True, 'required checkpoint')
        equal(self.spec['model_path'], self.training['model_path'], 'selected checkpoint')
        equal(self.spec['preprocessing'], self.training['preprocessing'], 'preprocessing')
        equal(self.spec['service_environment'], self.training['service_environment'], 'effective service settings')
        if self.name == 'dp3':
            crop_bounds = self.spec['preprocessing']['crop_bounds']
            default_crop = {'x': (-1.0, 1.0), 'y': (-1.0, 1.0), 'z': (0.1, 0.7)}
            for axis in ('x', 'y', 'z'):
                lower_key = f'KAINA_DP3_CROP_{axis.upper()}_MIN'
                upper_key = f'KAINA_DP3_CROP_{axis.upper()}_MAX'
                effective_lower = self.spec['service_environment'].get(
                    lower_key, str(default_crop[axis][0]))
                effective_upper = self.spec['service_environment'].get(
                    upper_key, str(default_crop[axis][1]))
                equal(float(effective_lower),
                      float(crop_bounds[axis][0]), f'DP3 {axis} crop minimum')
                equal(float(effective_upper),
                      float(crop_bounds[axis][1]), f'DP3 {axis} crop maximum')
        equal(self.profile['joint_state_filter'], self.training['joint_state_filter'], 'state filtering')
        equal(self.spec['io_contract'], {
            'action_names': self.dataset_contract['action_names'], 'action_units': 'rad',
            'action_mode': 'absolute_joint_position', 'action_period_ns': 50_000_000,
        }, 'Hub output contract')
        self.last_input: dict[str, Any] = {}
        self.successful_requests = 0

    def check_environment(self) -> None:
        import os
        equal(os.environ.get('KAINA_MODEL_PATH'), str(self.root / self.spec['model_path']), 'effective model path')
        equal(os.environ.get('KAINA_REQUIRE_CHECKPOINT'), 'true', 'effective checkpoint requirement')
        equal(os.environ.get('KAINA_ACTION_DIMENSION'), '38', 'effective action dimension')
        equal(os.environ.get('KAINA_DEVICE'), self.spec['device'], 'effective device')
        for key, expected in self.spec['service_environment'].items():
            equal(os.environ.get(key), str(expected), f'effective {key}')

    def history(self, observation: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
        count = self.training['history_steps']
        history = observation.get('history', [observation] if count == 1 else None)
        if not isinstance(history, list) or len(history) != count or not all(isinstance(item, dict) for item in history):
            raise ValueError(f'observation.history must contain {count} real frames; no implicit duplication')
        capture_stamps = []
        for item in history:
            equal(item.get('joint_names'), self.dataset_contract['policy_joint_names'], 'input joint_names')
            equal(item.get('joint_units'), 'rad', 'input units')
            state = item.get('state', item.get('joint_positions', item.get('observation.state')))
            vector(state, 38, 'input state')
            rgbd = item.get('rgbd', {})
            camera_stamp = item.get('camera_timestamp_ns', rgbd.get('device_timestamp_ns', item.get('timestamp_ns')))
            joint_stamp = item.get('joint_state_stamp_ns')
            if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (camera_stamp, joint_stamp)):
                raise ValueError('input requires camera and joint capture timestamps in ns')
            if abs(camera_stamp - joint_stamp) > 30_000_000:
                raise ValueError('camera/state capture stamps exceed training tolerance (30 ms)')
            capture_stamps.append(camera_stamp)
            if abs(item.get('sync_delta_ns', 0)) > 30_000_000:
                raise ValueError('camera/state synchronization exceeds training tolerance (30 ms)')
        if count > 1:
            stamps = capture_stamps
            if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in stamps):
                raise ValueError('each history frame requires a positive capture timestamp_ns')
            if any(not 10_000_000 <= b - a <= 90_000_000 for a, b in zip(stamps, stamps[1:])):
                raise ValueError('history must be distinct, ordered 20 Hz frames (50 ms ±40 ms)')
            sessions = [item.get('rgbd', {}).get('session_id', item.get('session_id', 0)) for item in history]
            if len(set(sessions)) != 1:
                raise ValueError('history must stay within one capture session')
        for key in ('observation_hz', 'control_hz'):
            if key in context:
                equal(context[key], 20, key)
        if 'action_chunk_size' in context:
            equal(context['action_chunk_size'], 40, 'requested action chunk')
        if context.get('rtc'):
            raise ValueError('RTC is not part of this trained-profile evaluation contract')
        return history

    def output(self, result: dict[str, Any]) -> None:
        vector(result.get('action'), 38, 'output action')
        actions = result.get('actions')
        if not isinstance(actions, list) or len(actions) != 40:
            raise ValueError('output actions must have shape [40,38]')
        for row in actions:
            vector(row, 38, 'output chunk')
            if any(v < self.profile['runtime']['action_min'] or v > self.profile['runtime']['action_max'] for v in row):
                raise ValueError('trained output exceeds runtime range; silent clipping is forbidden')
        equal(result['action'], actions[0], 'first chunk action')
        equal(result.get('action_period_ns'), 50_000_000, 'output action period')
        equal(result.get('action_names'), self.dataset_contract['action_names'], 'output joint order')
        equal(result.get('action_units'), 'rad', 'output units')
        equal(result.get('action_mode'), 'absolute_joint_position', 'output mode')

    def health(self) -> dict[str, Any]:
        return {'required': True, 'status': 'passed', 'profile': self.path.name,
                'checkpoint_sha256': self.training['checkpoint_sha256'],
                'dataset_sha256': self.training['dataset_sha256'],
                'input': self.last_input, 'successful_requests': self.successful_requests,
                'state_dimension': 38, 'action_shape': [40, 38], 'hz': 20,
                'units': 'rad', 'action_mode': 'absolute_joint_position'}
