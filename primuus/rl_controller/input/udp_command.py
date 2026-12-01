"""Nonblocking navigation commands shared by simulation and real control."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
import socket
import struct
import sys
import time

import numpy as np

from ..commands import HeightCommandConfig, MotionCommandLimits, limit_velocity_command

MAX_PACKET_BYTES = 1024
MAX_PACKETS_PER_POLL = 64
# Linux SO_TIMESTAMPNS_NEW returns a pair of 64-bit seconds/nanoseconds.
_LINUX_TIMESTAMP_NS = 64
_TIMESTAMP = struct.Struct('=qq')


def _listen_address(value: str) -> tuple[str, int]:
    host, separator, port = value.rpartition(':')
    if not separator or ':' in host or not port.isascii() or not port.isdecimal():
        raise ValueError('UDP listen address must be HOST:PORT or :PORT (IPv4)')
    number = int(port)
    if not 0 <= number <= 65535:
        raise ValueError('UDP port must be between 0 and 65535')
    return host or '127.0.0.1', number


def _positive_timeout(value: str | float) -> float:
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise argparse.ArgumentTypeError('UDP timeout must be finite and positive')
    return timeout


def add_udp_arguments(
    parser: argparse.ArgumentParser, command_group: argparse._MutuallyExclusiveGroup,
) -> None:
    command_group.add_argument('--udp-listen', metavar='HOST:PORT', help='Receive JSON navigation commands over UDP.')
    parser.add_argument('--udp-timeout', type=_positive_timeout, default=0.25, metavar='SEC',
                        help='Zero navigation speeds after this long without a valid packet (default: 0.25).')


class UdpCommandReceiver:
    def __init__(
        self,
        listen: str,
        *,
        command_limits: np.ndarray,
        max_translation_speed: float,
        motion_limits: MotionCommandLimits | None = None,
        height_config: HeightCommandConfig | None = None,
        timeout_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.timeout_s = _positive_timeout(timeout_s)
        self.command_limits = command_limits
        self.max_translation_speed = max_translation_speed
        self.motion_limits = motion_limits
        self.height_config = height_config
        self._clock = clock
        self._command = np.zeros(3 if height_config is None else 4, dtype=np.float32)
        if height_config is not None:
            self._command[3] = height_config.default
        self._last_valid_at: float | None = None
        self.invalid_packet_count = 0
        self.clamped_packet_count = 0
        self.last_warning: str | None = None

        address = _listen_address(listen)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._kernel_timestamps = False
        if sys.platform == 'linux':
            try:
                self._socket.setsockopt(socket.SOL_SOCKET, _LINUX_TIMESTAMP_NS, 1)
                self._kernel_timestamps = True
            except OSError:
                pass
        try:
            self._socket.bind(address)
            self._socket.setblocking(False)
        except (OSError, OverflowError):
            self._socket.close()
            raise

    @property
    def address(self) -> tuple[str, int]:
        return self._socket.getsockname()

    def close(self) -> None:
        self._socket.close()

    def read(self) -> np.ndarray:
        """Process pending datagrams and return a bounded command or a stationary target."""
        for _ in range(MAX_PACKETS_PER_POLL):
            try:
                packet, received_at = self._receive()
            except BlockingIOError:
                break
            except OSError as exc:
                self.last_warning = f'UDP receive failed: {exc}'
                self._last_valid_at = None
                break
            try:
                self._apply_packet(packet)
            except (ValueError, OverflowError, RecursionError) as exc:
                self.invalid_packet_count += 1
                self.last_warning = str(exc)
                continue
            self._last_valid_at = received_at
        command = self._command.copy()
        if self._last_valid_at is None or self._clock() - self._last_valid_at > self.timeout_s:
            command[:3] = 0.0
        return command

    def _receive(self) -> tuple[bytes, float]:
        if not self._kernel_timestamps:
            packet, _ = self._socket.recvfrom(MAX_PACKET_BYTES + 1)
            return packet, self._clock()

        packet, ancillary, _, _ = self._socket.recvmsg(
            MAX_PACKET_BYTES + 1, socket.CMSG_SPACE(_TIMESTAMP.size),
        )
        now = self._clock()
        for level, kind, timestamp in ancillary:
            if (level == socket.SOL_SOCKET and kind == _LINUX_TIMESTAMP_NS
                    and len(timestamp) >= _TIMESTAMP.size):
                seconds, nanoseconds = _TIMESTAMP.unpack_from(timestamp)
                age = (time.time_ns() - (seconds * 1_000_000_000 + nanoseconds)) / 1e9
                if age >= 0.0:
                    # Convert the kernel arrival's age to our monotonic time base.
                    return packet, now - age
        # A missing timestamp or a backwards wall-clock jump cannot extend
        # the navigation lease, although a valid packet may still set height.
        return packet, now - self.timeout_s - 1.0

    def _apply_packet(self, packet: bytes) -> None:
        if len(packet) > MAX_PACKET_BYTES:
            raise ValueError(f'UDP packet exceeds {MAX_PACKET_BYTES} bytes')
        payload = json.loads(packet.decode('utf-8'))
        if not isinstance(payload, dict):
            raise ValueError('UDP command must be a JSON object')
        fields = {'vx', 'vy', 'yaw'}
        height_fields = payload.keys() & {'height', 'target_height'}
        if len(height_fields) > 1 or payload.keys() - (fields | height_fields | {'command', 'stop'}):
            raise ValueError('UDP command has unknown or ambiguous fields')
        stop = payload.get('stop', False)
        if not isinstance(stop, bool):
            raise ValueError('UDP stop must be a boolean')
        if stop and payload.keys() == {'stop'}:
            self._command[:3] = 0.0
            return

        if 'command' in payload:
            values = payload['command']
            if payload.keys() & fields or not isinstance(values, list) or len(values) not in (3, 4):
                raise ValueError('UDP command array must have three or four values')
        elif fields <= payload.keys():
            values = [payload[name] for name in ('vx', 'vy', 'yaw')]
        else:
            raise ValueError('UDP command requires vx, vy and yaw')
        if height_fields:
            if len(values) == 4:
                raise ValueError('UDP command specifies height twice')
            values = [*values, payload[next(iter(height_fields))]]
        numbers = [self._finite_number(value) for value in values]
        velocity = np.asarray(numbers[:3], dtype=np.float32)
        limited = limit_velocity_command(
            velocity, self.command_limits, self.max_translation_speed, self.motion_limits,
        )
        height = None
        if len(numbers) == 4:
            if self.height_config is None:
                raise ValueError('UDP height requires a four-dimensional policy command')
            cfg = self.height_config
            height = min(cfg.maximum, max(cfg.minimum, numbers[3]))
        if not np.array_equal(limited, velocity) or (height is not None and height != numbers[3]):
            self.clamped_packet_count += 1
            self.last_warning = 'UDP command exceeded the configured velocity or height limits and was clamped'
        self._command[:3] = 0.0 if stop else limited
        if height is not None and not stop:
            self._command[3] = height

    @staticmethod
    def _finite_number(value: object) -> float:
        if type(value) not in (int, float):
            raise ValueError('UDP values must be JSON numbers')
        number = float(value)
        if not math.isfinite(number) or abs(number) > np.finfo(np.float32).max:
            raise ValueError('UDP value must be finite and representable as float32')
        return number
