"""Stationary body-frame IMU used only on a supported benchtop robot."""

import time

from .base import BackendUnavailableError
from ..types import ImuState


class BenchtopFixedImuBackend:
    def __init__(self) -> None:
        self._opened = False

    def open(self) -> None:
        self._opened = True

    def read(self) -> ImuState:
        if not self._opened:
            raise BackendUnavailableError('Benchtop IMU is closed')
        return ImuState([1, 0, 0, 0], [0, 0, 0], time.monotonic())

    def close(self) -> None:
        self._opened = False
