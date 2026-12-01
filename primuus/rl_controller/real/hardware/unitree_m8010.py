from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import ctypes
from dataclasses import dataclass
import importlib
import platform
from pathlib import Path
import sys
import threading
import time
from types import MappingProxyType, ModuleType
from typing import Any

import numpy as np

from ..config import MotorJointConfig, RealMotorConfig, is_go_m8010_unicast_id
from ..types import JointCommand, JointState
from .motor_session import acquire_motor_ports, release_motor_ports
from .base import (
    BackendCommunicationError,
    BackendError,
    BackendUnavailableError,
)


UNITREE_BINDING_API_VERSION = 3
UNITREE_SDK_COMMIT = '5b79a42d81cd69adac1367db79efdb972a898fd1'


class _RetryableFrameError(BackendCommunicationError):
    """An empty or CRC-invalid reply to a single motor exchange."""


class _BrakeFault(BackendCommunicationError):
    """The motor reports BRAKE and a hardware fault in the same response."""


@dataclass(frozen=True, slots=True)
class _JointFeedback:
    position: float
    velocity: float
    torque: float
    temperature: float
    error: int
    timestamp: float


@dataclass(frozen=True, slots=True)
class _BusCycleResult:
    feedback: tuple[tuple[int, _JointFeedback], ...]
    timestamp: float


class UnitreeM8010Backend:
    """GO-M8010-6 backend with all values exposed in joint output units."""

    def __init__(
        self,
        config: RealMotorConfig,
    ) -> None:
        if config.backend != 'unitree_m8010':
            raise ValueError(
                'UnitreeM8010Backend requires motors.backend=unitree_m8010'
            )
        if not config.joints:
            raise ValueError('UnitreeM8010Backend requires at least one joint')

        buses = {bus.name: bus for bus in config.buses}
        if len(buses) != len(config.buses):
            raise ValueError('Motor bus names must be unique')

        joints_by_bus: dict[str, list[tuple[int, MotorJointConfig]]] = {
            name: [] for name in buses
        }
        addresses: set[tuple[str, int]] = set()
        for index, joint in enumerate(config.joints):
            if not is_go_m8010_unicast_id(joint.motor_id):
                raise ValueError(f'{joint.joint_name}: GO-M8010-6 unicast ID must be in [0, 14]')
            if joint.bus not in buses:
                raise ValueError(
                    f'Joint {joint.joint_name!r} references unknown bus {joint.bus!r}'
                )
            address = (joint.bus, joint.motor_id)
            if address in addresses:
                raise ValueError(
                    f'Duplicate motor ID {joint.motor_id} on bus {joint.bus!r}'
                )
            addresses.add(address)
            joints_by_bus[joint.bus].append((index, joint))

        unused_buses = [name for name, joints in joints_by_bus.items() if not joints]
        if unused_buses:
            raise ValueError(
                'Every configured motor bus must own at least one joint; unused: '
                + ', '.join(unused_buses)
            )
        for bus in config.buses:
            if bus.device is None or not bus.device.strip():
                raise ValueError(f'Motor bus {bus.name!r} requires a device path')

        self.config = config
        self._num_joints = len(config.joints)
        self._buses = buses
        self._joints_by_bus = joints_by_bus
        self._sdk: Any | None = None

        self._lock = threading.RLock()
        self._feedback_lock = threading.Lock()
        self._joint_feedback: list[_JointFeedback | None] = [None] * self._num_joints
        self._consecutive_comm_errors = [0] * self._num_joints
        self._comm_error_count = 0
        self._frame_retry_count = 0
        self._ports: dict[str, Any] = {}
        self._port_lease = None
        # A single owner per port also serializes braking after in-flight I/O.
        self._bus_executors: dict[str, ThreadPoolExecutor] = {}
        self._cycle_futures: dict[str, Future] = {}
        self._stop_futures: dict[str, Future] = {}
        self._stop_requested = threading.Event()
        self._motor_type: Any | None = None
        self._foc_mode: Any | None = None
        self._brake_mode: Any | None = None
        self._is_open = False
        self._safe_stopped = True
        self._last_complete_state_timestamp: float | None = None
        self._last_complete_bus_timestamps: dict[str, float] = {}
        self._bus_errors: dict[str, str | None] = {
            name: None for name in buses
        }

    @property
    def num_joints(self) -> int:
        return self._num_joints

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open

    @property
    def safe_stopped(self) -> bool:
        with self._lock:
            return self._safe_stopped

    @property
    def last_bus_timestamps(self) -> Mapping[str, float]:
        """Timestamps from the latest complete all-bus feedback cycle."""
        with self._lock:
            return MappingProxyType(self._last_complete_bus_timestamps.copy())

    @property
    def last_bus_errors(self) -> Mapping[str, str | None]:
        with self._lock:
            return MappingProxyType(self._bus_errors.copy())

    @property
    def consecutive_comm_errors(self) -> tuple[int, ...]:
        with self._feedback_lock:
            return tuple(self._consecutive_comm_errors)

    @property
    def comm_error_count(self) -> int:
        """Total empty or CRC-invalid frames, including failed retries."""
        with self._feedback_lock:
            return self._comm_error_count

    @property
    def frame_retry_count(self) -> int:
        with self._feedback_lock:
            return self._frame_retry_count

    @property
    def last_state_age_s(self) -> float | None:
        with self._lock:
            timestamp = self._last_complete_state_timestamp
        if timestamp is None:
            return None
        return max(0.0, self._read_clock() - timestamp)

    @property
    def last_bus_time_skew_s(self) -> float | None:
        with self._lock:
            timestamps = tuple(self._last_complete_bus_timestamps.values())
        if len(timestamps) != len(self._buses):
            return None
        return max(timestamps) - min(timestamps)

    def open(self) -> None:
        with self._lock:
            if self._is_open:
                return

            if self._port_lease is not None:
                raise BackendUnavailableError("Motor ports still need to be closed")
            sdk = _load_unitree_sdk()
            self._validate_sdk_api(sdk)
            motor_type = sdk.MotorType.GO_M8010_6
            sdk_ratio = float(sdk.queryGearRatio(motor_type))
            if not np.isfinite(sdk_ratio) or sdk_ratio <= 0.0:
                raise BackendUnavailableError(
                    f'Unitree SDK returned invalid GO-M8010-6 gear ratio {sdk_ratio}'
                )
            for joint in self.config.joints:
                # The SDK reports the motor's internal reducer only.
                if not np.isclose(
                    joint.gear_ratio,
                    sdk_ratio,
                    rtol=1e-4,
                    atol=1e-4,
                ):
                    raise BackendUnavailableError(
                        f'{joint.joint_name} gear_ratio={joint.gear_ratio} does not '
                        f'match Unitree SDK GO-M8010-6 ratio {sdk_ratio}'
                    )

            try:
                self._port_lease = acquire_motor_ports()
            except (OSError, RuntimeError) as exc:
                raise BackendUnavailableError(str(exc)) from exc
            try:
                for bus in self.config.buses:
                    # Reserve half the complete-cycle budget for scheduling and
                    # conversion, including the bounded retries on each bus.
                    exchanges = len(self._joints_by_bus[bus.name]) * (1 + self.config.max_frame_retries)
                    timeout_us = max(1, int(self.config.state_timeout_s * 1e6 / (2 * exchanges)))
                    self._ports[bus.name] = sdk.SerialPort(
                        bus.device, bus.baud_rate, timeout_us,
                    )
                foc_mode = sdk.queryMotorMode(
                    motor_type,
                    sdk.MotorMode.FOC,
                )
                brake_mode = sdk.queryMotorMode(
                    motor_type,
                    sdk.MotorMode.BRAKE,
                )
                bus_executors = {
                    name: ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix=f'unitree-rs485-{name}',
                    )
                    for name in self._buses
                }
            except BaseException as exc:
                self._release_ports()
                if not isinstance(exc, Exception):
                    raise
                raise BackendUnavailableError(
                    f'Failed to open Unitree motor bus: {exc}'
                ) from exc

            self._sdk = sdk
            self._motor_type = motor_type
            self._foc_mode = foc_mode
            self._brake_mode = brake_mode
            self._bus_executors = bus_executors
            self._cycle_futures.clear()
            self._stop_futures.clear()
            self._stop_requested.clear()
            self._is_open = True
            self._safe_stopped = False
            self._last_complete_state_timestamp = None
            self._last_complete_bus_timestamps.clear()
            self._bus_errors = {name: None for name in self._buses}
            with self._feedback_lock:
                self._joint_feedback = [None] * self._num_joints
                self._consecutive_comm_errors = [0] * self._num_joints
                self._comm_error_count = 0
                self._frame_retry_count = 0

    def cycle(self, command: JointCommand) -> JointState:
        self._validate_command(command)
        with self._lock:
            self._require_open()
            if self._safe_stopped or self._stop_requested.is_set():
                raise BackendError(
                    'Unitree motor backend is safe-stopped; close and reopen it '
                    'before sending FOC commands'
                )

            if not self._bus_executors:
                raise BackendError('Unitree motor bus workers are unavailable')

            cycle_start = self._read_clock()
            futures = {
                bus_name: self._bus_executors[bus_name].submit(
                    self._exchange_bus,
                    bus_name,
                    indexed_joints,
                    command,
                )
                for bus_name, indexed_joints in self._joints_by_bus.items()
            }
            self._cycle_futures = futures
            deadline = cycle_start + self.config.state_timeout_s
            results: dict[str, _BusCycleResult] = {}
            failures: list[str] = []
            for bus_name, future in futures.items():
                try:
                    results[bus_name] = future.result(
                        timeout=max(0.0, deadline - self._read_clock()),
                    )
                    self._bus_errors[bus_name] = None
                except Exception as exc:
                    self._stop_requested.set()
                    if isinstance(exc, FutureTimeoutError):
                        exc = BackendCommunicationError('motor cycle deadline exceeded')
                    message = f'Bus {bus_name!r} communication failed: {exc}'
                    self._bus_errors[bus_name] = message
                    failures.append(message)
            if failures:
                raise BackendCommunicationError(' | '.join(failures))

            position = np.empty(self._num_joints, dtype=np.float32)
            velocity = np.empty(self._num_joints, dtype=np.float32)
            torque = np.empty(self._num_joints, dtype=np.float32)
            temperature = np.empty(self._num_joints, dtype=np.float32)
            error = np.empty(self._num_joints, dtype=np.int64)
            cycle_bus_timestamps: dict[str, float] = {}
            for bus_name, result in results.items():
                cycle_bus_timestamps[bus_name] = result.timestamp
                for index, sample in result.feedback:
                    position[index] = sample.position
                    velocity[index] = sample.velocity
                    torque[index] = sample.torque
                    temperature[index] = sample.temperature
                    error[index] = sample.error

            now = self._read_clock()
            oldest_timestamp = min(cycle_bus_timestamps.values())
            state_age = now - oldest_timestamp
            cycle_duration = now - cycle_start
            if state_age < 0.0 or cycle_duration < 0.0:
                self._stop_requested.set()
                raise BackendCommunicationError('Motor backend clock moved backwards')
            if cycle_duration > self.config.state_timeout_s:
                self._stop_requested.set()
                message = (
                    f'Complete motor cycle took {cycle_duration:.6f}s; '
                    f'limit is {self.config.state_timeout_s:.6f}s'
                )
                for bus_name in cycle_bus_timestamps:
                    self._bus_errors[bus_name] = message
                raise BackendCommunicationError(message)
            if state_age > self.config.state_timeout_s:
                self._stop_requested.set()
                message = (
                    f'Complete motor state is already {state_age:.6f}s old; '
                    f'limit is {self.config.state_timeout_s:.6f}s'
                )
                for bus_name in cycle_bus_timestamps:
                    self._bus_errors[bus_name] = message
                raise BackendCommunicationError(message)

            self._last_complete_bus_timestamps = cycle_bus_timestamps
            self._last_complete_state_timestamp = oldest_timestamp
            return JointState(
                position=position,
                velocity=velocity,
                torque=torque,
                temperature=temperature,
                error=error,
                timestamp=oldest_timestamp,
            )

    def safe_stop(self) -> None:
        self._stop_requested.set()
        with self._lock:
            if not self._is_open or self._safe_stopped:
                return
            if not self._bus_executors:
                raise BackendError('Unitree motor bus workers are unavailable')
            # Queue all buses before waiting. A stuck bus cannot occupy another
            # bus's worker, and no brake races a FOC transaction on the same port.
            for bus_name, indexed_joints in self._joints_by_bus.items():
                if bus_name not in self._stop_futures:
                    self._stop_futures[bus_name] = self._bus_executors[bus_name].submit(
                        self._brake_bus, bus_name, indexed_joints,
                    )
            deadline = self._read_clock() + self.config.state_timeout_s
            failures: list[str] = []
            for bus_name, future in self._stop_futures.items():
                try:
                    bus_failures = future.result(
                        timeout=max(0.0, deadline - self._read_clock()),
                    )
                except FutureTimeoutError:
                    bus_failures = ['safe-stop deadline exceeded; brake remains queued']
                except Exception as exc:
                    bus_failures = [f'bus worker failed: {exc}']
                if bus_failures:
                    message = (
                        f'Bus {bus_name!r} safe-stop failed: '
                        + '; '.join(bus_failures)
                    )
                    self._bus_errors[bus_name] = message
                    failures.append(message)
                else:
                    self._bus_errors[bus_name] = None
            if failures:
                raise BackendCommunicationError(' | '.join(failures))
            self._safe_stopped = True

    def close(self) -> None:
        with self._lock:
            if not self._is_open:
                self._release_ports()
                return
            stop_error: BackendError | None = None
            try:
                self.safe_stop()
            except BackendError as exc:
                stop_error = exc
            pending = [
                name for name in self._buses
                if any(not future.done() for future in (
                    self._cycle_futures.get(name), self._stop_futures.get(name),
                ) if future is not None)
            ]
            if pending:
                # Native code may still own these objects. Do not close a live
                # port or cancel its queued brake; report incomplete shutdown.
                raise BackendCommunicationError(
                    'Motor I/O still active; ports left open: ' + ', '.join(pending)
                ) from stop_error
            for executor in self._bus_executors.values():
                executor.shutdown(wait=True)
            self._bus_executors.clear()
            self._is_open = False
            self._safe_stopped = stop_error is None
            self._sdk = None
            self._motor_type = None
            self._foc_mode = None
            self._brake_mode = None
            self._release_ports()
            if stop_error is not None:
                raise stop_error

    def _exchange_bus(
        self,
        bus_name: str,
        indexed_joints: list[tuple[int, MotorJointConfig]],
        command: JointCommand,
    ) -> _BusCycleResult:
        port = self._ports[bus_name]
        feedback = tuple(
            (index, self._read_joint_feedback(port, joint, command, index))
            for index, joint in indexed_joints
        )
        return _BusCycleResult(
            feedback=feedback,
            timestamp=min(sample.timestamp for _, sample in feedback),
        )

    def _read_joint_feedback(
        self, port: Any, joint: MotorJointConfig, command: JointCommand, index: int,
    ) -> _JointFeedback:
        for attempt in range(1 + self.config.max_frame_retries):
            if self._stop_requested.is_set():
                raise BackendCommunicationError('Motor cycle interrupted by stop request')
            if attempt:
                with self._feedback_lock:
                    self._frame_retry_count += 1
            try:
                data = self._exchange_joint(port, joint, command, index)
            except _RetryableFrameError as exc:
                last_error = exc
                with self._feedback_lock:
                    self._comm_error_count += 1
                continue

            received_at = self._read_clock()
            # Protocol, non-finite feedback and hardware fault codes are not
            # retried or replaced. The safety manager checks every valid sample.
            q, dq, tau = self._feedback_to_joint(data, joint)
            sample = _JointFeedback(q, dq, tau, float(data.temp), int(data.merror), received_at)
            with self._feedback_lock:
                self._joint_feedback[index] = sample
                self._consecutive_comm_errors[index] = 0
            return sample

        with self._feedback_lock:
            self._consecutive_comm_errors[index] += 1
            failures = self._consecutive_comm_errors[index]
            cached = self._joint_feedback[index]
        if cached is None:
            raise BackendCommunicationError(f'{last_error}; no valid initial feedback') from last_error
        if failures > self.config.max_consecutive_errors:
            raise BackendCommunicationError(
                f'{last_error}; {failures} consecutive communication failures',
            ) from last_error
        age = self._read_clock() - cached.timestamp
        if not 0.0 <= age <= self.config.state_timeout_s:
            raise BackendCommunicationError(
                f'{last_error}; last valid feedback age {age:.6f}s is outside the timeout',
            ) from last_error
        return cached

    def _brake_bus(
        self,
        bus_name: str,
        indexed_joints: list[tuple[int, MotorJointConfig]],
    ) -> list[str]:
        # Give every joint a first brake command before retrying unconfirmed replies.
        # A late response may still describe FOC. A new zero-gain BRAKE exchange
        # can confirm the reported mode without sending another motion command.
        port = self._ports[bus_name]
        pending = [joint for _, joint in indexed_joints]
        failures: dict[int, str] = {}
        for _ in range(2):
            retry = []
            for joint in pending:
                try:
                    self._exchange_brake(port, joint)
                except Exception as exc:
                    failures[joint.motor_id] = f'motor {joint.motor_id} ({joint.joint_name}): {exc}'
                    if not isinstance(exc, _BrakeFault):
                        retry.append(joint)
                else:
                    failures.pop(joint.motor_id, None)
            if not retry:
                break
            pending = retry
        return list(failures.values())

    def _exchange_joint(
        self,
        port: Any,
        joint: MotorJointConfig,
        command: JointCommand,
        index: int,
    ) -> Any:
        assert self._sdk is not None
        cmd = self._sdk.MotorCmd()
        data = self._sdk.MotorData()
        cmd.motorType = self._motor_type
        data.motorType = self._motor_type
        cmd.mode = self._foc_mode
        cmd.id = joint.motor_id

        ratio = joint.total_gear_ratio
        direction = float(joint.direction)
        position_from_zero = float(command.position[index]) - joint.zero_offset_rad
        cmd.q = direction * position_from_zero * ratio
        cmd.dq = direction * float(command.velocity[index]) * ratio
        cmd.kp = float(command.kp[index]) / (ratio * ratio)
        cmd.kd = float(command.kd[index]) / (ratio * ratio)
        cmd.tau = direction * float(command.torque[index]) / ratio

        result = port.sendRecv(cmd, data)
        self._validate_response(result, data, joint)
        return data

    def _exchange_brake(self, port: Any, joint: MotorJointConfig) -> None:
        assert self._sdk is not None
        cmd = self._sdk.MotorCmd()
        data = self._sdk.MotorData()
        cmd.motorType = self._motor_type
        data.motorType = self._motor_type
        cmd.mode = self._brake_mode
        cmd.id = joint.motor_id
        cmd.q = 0.0
        cmd.dq = 0.0
        cmd.kp = 0.0
        cmd.kd = 0.0
        cmd.tau = 0.0
        # BRAKE is encoded as 0; an unwritten/zero-initialized field cannot
        # serve as a positive acknowledgement.
        data.mode = 0xff
        result = port.sendRecv(cmd, data)
        self._validate_response(result, data, joint)
        reported_mode = getattr(data, 'mode', None)
        if reported_mode != self._brake_mode:
            raise BackendCommunicationError(
                f'BRAKE command answered; feedback mode={reported_mode!r}, '
                f'expected BRAKE={self._brake_mode}; brake mode unconfirmed'
            )
        if data.merror:
            raise _BrakeFault(
                f'BRAKE mode reported with hardware fault merror={data.merror}'
            )

    @staticmethod
    def _validate_response(
        result: Any,
        data: Any,
        joint: MotorJointConfig,
    ) -> None:
        if result is not None and not bool(result):
            raise _RetryableFrameError(
                f'Motor {joint.motor_id} ({joint.joint_name}) returned no frame'
            )
        if not bool(getattr(data, "correct", False)):
            raise _RetryableFrameError(
                f'Motor {joint.motor_id} ({joint.joint_name}) returned invalid CRC/frame'
            )
        if int(data.motor_id) != joint.motor_id:
            raise BackendCommunicationError(
                f'Motor {joint.motor_id} ({joint.joint_name}) received response '
                f'from ID {int(data.motor_id)}'
            )

    @staticmethod
    def _feedback_to_joint(
        data: Any,
        joint: MotorJointConfig,
    ) -> tuple[float, float, float]:
        ratio = joint.total_gear_ratio
        direction = float(joint.direction)
        joint_values = (
            direction * float(data.q) / ratio + joint.zero_offset_rad,
            direction * float(data.dq) / ratio,
            direction * float(data.tau) * ratio,
        )
        if not all(np.isfinite(value) for value in joint_values):
            raise BackendCommunicationError(
                f'Motor {joint.motor_id} ({joint.joint_name}) returned '
                'non-finite feedback'
            )
        if not np.isfinite(float(data.temp)):
            raise BackendCommunicationError(
                f'Motor {joint.motor_id} ({joint.joint_name}) returned '
                'non-finite temperature'
            )
        return joint_values

    def _validate_command(self, command: JointCommand) -> None:
        if not isinstance(command, JointCommand):
            raise TypeError('command must be a JointCommand')
        if command.num_joints != self._num_joints:
            raise ValueError(
                f'command has {command.num_joints} joints, expected {self._num_joints}'
            )

    def _require_open(self) -> None:
        if not self._is_open:
            raise BackendError('Unitree motor backend is not open')

    def _read_clock(self) -> float:
        value = float(time.monotonic())
        if not np.isfinite(value) or value < 0.0:
            raise BackendCommunicationError(
                'Unitree motor clock must return finite, non-negative time'
            )
        return value

    @staticmethod
    def _validate_sdk_api(sdk: Any) -> None:
        binding_api = getattr(sdk, '__quadruped_binding_api__', None)
        sdk_commit = getattr(sdk, '__quadruped_sdk_commit__', None)
        if (
            binding_api != UNITREE_BINDING_API_VERSION
            or sdk_commit != UNITREE_SDK_COMMIT
        ):
            raise BackendUnavailableError(
                'Unitree actuator SDK binding does not match this deployment '
                f'package (expected API {UNITREE_BINDING_API_VERSION}, commit '
                f'{UNITREE_SDK_COMMIT}; got API {binding_api!r}, commit '
                f'{sdk_commit!r}). Rebuild it with '
                'third_party/build_unitree_actuator_sdk.sh.'
            )
        required = (
            'MotorType',
            'MotorMode',
            'MotorCmd',
            'MotorData',
            'SerialPort',
            'queryGearRatio',
            'queryMotorMode',
        )
        missing = [name for name in required if not hasattr(sdk, name)]
        if missing:
            raise BackendUnavailableError(
                'Unitree actuator SDK is missing API members: '
                + ', '.join(missing)
            )

    def _release_ports(self) -> None:
        release_motor_ports(self._ports, self._port_lease)
        self._port_lease = None


def _load_unitree_sdk() -> ModuleType:
    """Load a binding built from this source tree and matching its API marker."""
    rl_package_root = Path(__file__).resolve().parents[3]
    sdk_lib = rl_package_root / 'third_party' / 'unitree_actuator_sdk' / 'lib'
    machine = platform.machine().lower()
    core_name = (
        'libUnitreeMotorSDK_Arm64.so'
        if machine in {'aarch64', 'arm64'}
        else 'libUnitreeMotorSDK_Linux64.so'
    )
    core_library = sdk_lib / core_name
    if not core_library.is_file():
        raise BackendUnavailableError(
            f'Unitree actuator SDK core library not found: {core_library}'
        )

    try:
        ctypes.CDLL(str(core_library), mode=ctypes.RTLD_GLOBAL)
        sdk_path = str(sdk_lib)
        while sdk_path in sys.path:
            sys.path.remove(sdk_path)
        sys.path.insert(0, sdk_path)
        sys.modules.pop('unitree_actuator_sdk', None)
        importlib.invalidate_caches()
        return importlib.import_module('unitree_actuator_sdk')
    except (ImportError, OSError) as exc:
        raise BackendUnavailableError(
            'Unitree actuator SDK Python binding is unavailable for this Python '
            'ABI. Run third_party/build_unitree_actuator_sdk.sh first.'
        ) from exc
