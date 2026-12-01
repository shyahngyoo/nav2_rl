"""Velocity command limits shared by simulation, keyboard and real deployment."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class MotionCommandLimits:
    """Limits for motions whose training range is smaller than straight forward."""

    backward: float
    diagonal: float
    moving_turn: float

    def __post_init__(self) -> None:
        for name in ('backward', 'diagonal', 'moving_turn'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0.0:
                raise ValueError(f'motion_limits.{name} must be finite and positive')

    @classmethod
    def from_mapping(cls, value: object) -> 'MotionCommandLimits | None':
        if value is None:
            return None
        if not isinstance(value, Mapping) or set(value) != {'backward', 'diagonal', 'moving_turn'}:
            raise ValueError('motion_limits must contain backward, diagonal, and moving_turn')
        return cls(**{name: float(number) for name, number in value.items()})

    def scaled(self, scale: float, *, backward: float | None = None) -> 'MotionCommandLimits':
        return MotionCommandLimits(
            self.backward * scale if backward is None else backward,
            self.diagonal * scale,
            self.moving_turn * scale,
        )


def limit_velocity_command(
    command: object,
    command_limits: np.ndarray,
    max_translation_speed: float,
    motion_limits: MotionCommandLimits | None = None,
) -> np.ndarray:
    """Limit XY without changing its direction; limit yaw independently.

    Axis limits and the translation limit must be finite and positive, as
    checked by the startup configuration or keyboard controller.
    """
    value = np.asarray(command, dtype=np.float32)
    if value.shape != (3,):
        raise ValueError(f'velocity command must have shape (3,), got {value.shape}')
    if not np.all(np.isfinite(value)):
        raise ValueError('velocity command must contain only finite values')

    vx, vy = float(value[0]), float(value[1])
    x_limit = float(command_limits[0])
    translation_limit = max_translation_speed
    if motion_limits is not None:
        if vx < 0.0:
            x_limit = min(x_limit, motion_limits.backward)
        if vx != 0.0 and vy != 0.0:
            translation_limit = min(translation_limit, motion_limits.diagonal)
        if value[2] != 0.0:
            translation_limit = min(translation_limit, motion_limits.moving_turn)
    scale = max(
        1.0,
        abs(vx) / x_limit,
        abs(vy) / float(command_limits[1]),
        math.hypot(vx, vy) / translation_limit,
    )
    limited = value.copy()
    limited[0] = vx / scale
    limited[1] = vy / scale
    limited[2] = np.clip(value[2], -command_limits[2], command_limits[2])
    return limited


@dataclass(frozen=True, slots=True)
class HeightCommandConfig:
    default: float = 0.28
    crouch: float = 0.185
    minimum: float = 0.18
    maximum: float = 0.29
    transition_rate: float = 0.10  # m/s
    low_threshold: float = 0.23
    low_speed_limit: float = 0.6

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (
            self.minimum, self.crouch, self.low_threshold, self.default,
            self.maximum, self.transition_rate, self.low_speed_limit,
        )) or not (
            0 < self.minimum <= self.crouch < self.low_threshold <= self.default <= self.maximum
            and self.transition_rate > 0 and self.low_speed_limit > 0
        ):
            raise ValueError('Invalid height command ranges or transition rate')

    def validate_height(self, value: float) -> float:
        # A float32 command may round a range endpoint by one ULP.
        if not min(self.minimum, float(np.float32(self.minimum))) <= value <= max(self.maximum, float(np.float32(self.maximum))):
            raise ValueError(f'target height must be within [{self.minimum}, {self.maximum}] m')
        return value

    @classmethod
    def from_mapping(cls, value: object, command_size: int) -> 'HeightCommandConfig | None':
        if command_size not in (3, 4):
            raise ValueError('Policy requires three or four command dimensions')
        if command_size == 3:
            if value is not None:
                raise ValueError('height_command requires a four-dimensional policy command')
            return None
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError('height_command must be a mapping')
        return cls(**value)


def resolve_policy_command(
    command: object,
    height_config: HeightCommandConfig | None,
    *,
    height: float | None = None,
) -> np.ndarray:
    value = np.asarray(command, dtype=np.float32)
    if value.shape not in ((3,), (4,)) or not np.isfinite(value).all():
        raise ValueError('Command requires three finite velocity values and an optional height')
    if height_config is None:
        if value.size != 3 or height is not None:
            raise ValueError('Target height requires a four-dimensional policy command')
        return value.copy()
    if value.size == 4:
        if height is not None:
            raise ValueError('Specify height with either --height or the fourth command value')
        height = float(value[3])
    target = height_config.default if height is None else height_config.validate_height(height)
    return np.array([*value[:3], target], dtype=np.float32)
