"""CPU-only inference from one measured FL leg and nine recorded MuJoCo joint channels."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from .config import RobotRLConfig
from .pd import compute_target_positions
from .policy import TorchScriptPolicy


JOINT_NAMES = tuple(f'{leg}_{axis}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
                    for axis in ('hip', 'thigh', 'calf'))


@dataclass(frozen=True)
class LegPolicyOutput:
    target_rad: np.ndarray
    raw_action: np.ndarray
    phase_index: int


def _triple(value, name):
    a = np.asarray(value, dtype=np.float32)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f'{name} must contain three finite FL hip/thigh/calf values')
    return a


def _select_loop(frames):
    # Search the settled portion for repeated q, dq and previous-action waveforms
    # on the nine recorded joints. Compare five samples spanning each seam.
    steady_start = 100  # 2 s at 50 Hz
    channels = np.r_[12:21, 24:33, 36:45]
    motion = frames[:, channels].astype(np.float64)
    motion /= np.maximum(motion[steady_start:].std(axis=0), 0.01)
    best = None
    for period in range(15, 61):
        residual = motion[steady_start:-period] - motion[steady_start + period:]
        if len(residual) < 5:
            break
        mismatch = np.convolve(np.mean(residual**2, axis=1), np.ones(5) / 5, mode='valid')
        idx = int(mismatch.argmin())
        candidate = (float(mismatch[idx]), period, steady_start + idx + 2)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError('trajectory needs at least 120 frames for a settled loop')
    _, period, start = best
    return start, start + period


class PrimuusLegPolicy:
    """Call step once per 20 ms. Targets are joint radians before any downstream limits."""

    @classmethod
    def from_files(cls, policy_path, yaml_path, trajectory_path, *, trajectory_sha256=None):
        cfg = RobotRLConfig.from_yaml(yaml_path, policy_path=policy_path)
        if (cfg.robot_name != 'primuus' or cfg.obs_mode != 'quadruped_history_45x6'
                or cfg.joint_names != JOINT_NAMES or not np.isclose(cfg.simulation_dt * cfg.control_decimation, .02)):
            raise ValueError('expected the 50 Hz Primuus 45x6 configuration in FL/FR/RL/RR order')
        trajectory_path = Path(trajectory_path)
        if trajectory_sha256 is not None and hashlib.sha256(trajectory_path.read_bytes()).hexdigest() != trajectory_sha256:
            raise ValueError('trajectory SHA256 mismatch')
        policy_hash = hashlib.sha256(cfg.policy_path.read_bytes()).hexdigest()
        with np.load(trajectory_path, allow_pickle=False) as trace:
            if str(trace['policy_sha256'].item()) != policy_hash:
                raise ValueError('policy SHA256 mismatch')
            if tuple(trace['joint_names'].tolist()) != cfg.joint_names:
                raise ValueError('trajectory joint order mismatch')
            for key, expected in (
                ('default_angles_rad', cfg.default_angles), ('command_scale', cfg.command_scale),
                ('obs_scale_dof_pos', cfg.obs_scale_dof_pos), ('obs_scale_dof_vel', cfg.obs_scale_dof_vel),
                ('obs_scale_ang_vel', cfg.obs_scale_ang_vel), ('action_scale_rad', cfg.action_scale),
            ):
                recorded = trace[key]
                if recorded.shape != np.shape(expected) or not np.allclose(recorded, expected, rtol=1e-6, atol=0):
                    raise ValueError(f'trajectory configuration mismatch at {key}')
            frames = trace['obs45']
            times = trace['time_s']
        if frames.ndim != 2 or frames.shape[1] != 45 or frames.dtype != np.float32 or not np.isfinite(frames).all():
            raise ValueError('expected finite float32 obs45 frames with 45 columns')
        if times.shape != (len(frames),) or not np.allclose(times, .02 * np.arange(len(frames)), atol=1e-7, rtol=0):
            raise ValueError('expected contiguous 50 Hz frames starting at time zero')
        return cls(cfg, TorchScriptPolicy(cfg.policy_path, device='cpu', cpu_threads=1), frames)

    def __init__(self, cfg, policy, frames):
        self.cfg = cfg
        self._policy = policy
        self._frames = frames
        self.loop_start, self.loop_end = _select_loop(frames)
        self.reset()

    def reset(self):
        self._phase = 0
        self._history = np.zeros(270, dtype=np.float32)
        self._previous = np.zeros(3, dtype=np.float32)

    def step(self, joint_pos_rad, joint_vel_rad_s, *, previous_action=None):
        """previous_action optionally supplies the last applied (dimensionless) FL action."""
        q = _triple(joint_pos_rad, 'joint_pos_rad')
        dq = _triple(joint_vel_rad_s, 'joint_vel_rad_s')
        prev = self._previous if previous_action is None else _triple(previous_action, 'previous_action')
        cfg = self.cfg
        frame = self._frames[self._phase].copy()
        frame[3:9] = (0, 0, 0, 0, 0, -1)
        frame[9:12] = (q - cfg.default_angles[:3]) * cfg.obs_scale_dof_pos
        frame[21:24] = dq * cfg.obs_scale_dof_vel
        frame[33:36] = np.clip(prev, -cfg.clip_actions, cfg.clip_actions)
        history = np.concatenate((frame, self._history[:-45]))
        raw = self._policy.infer(np.clip(history, -cfg.clip_observations, cfg.clip_observations))
        if raw.shape != (12,) or not np.isfinite(raw).all():
            raise ValueError('expected 12 finite actions from the quadruped actor')
        clipped = np.clip(raw, -cfg.clip_actions, cfg.clip_actions)
        target = compute_target_positions(clipped, cfg)[:3].copy()
        result = LegPolicyOutput(target, raw[:3].copy(), self._phase)
        self._history = history
        self._previous = clipped[:3].copy()
        self._phase += 1
        if self._phase == self.loop_end:
            self._phase = self.loop_start
        return result
