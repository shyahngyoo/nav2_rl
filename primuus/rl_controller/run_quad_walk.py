"""四足 12 电机真机闭环：趴地取零 → 2.5 s 起立 → 假水平 IMU 慢走 → 软着陆趴回。

设计要点（与已实机验证的 run_fl_walk.py 保持同一套简洁工程风格）：
- 无物理 IMU：固定喂水平四元数 [1, 0, 0, 0] 与零角速度，12 个关节位置/角速度
  全部来自 4 路串口实时反馈；
- 启动瞬间用 kp=kd=tau=0 读一次 12 电机当前角，按 --start-pose 就地生成本次上电
  的 zero_offset_rad，不读历史快照、不要求和上次断电前的转子角一致；
- 200 Hz 电机 I/O、50 Hz 策略更新（每 4 个 IO 周期一次）；
- 只保留真实硬件底线保护：merror != 0、温度 >= 55 °C、非有限值、关节角速度
  > 14 rad/s、串口连续丢包 > 5 次；急停键立即 safe_stop() 进 BRAKE。

策略：
  270 维 models/primuus/policy_fl_270.pt（3 维命令 vx/vy/yaw）
  276 维 models/primuus/policy_1.pt 或 policy_1.onnx（4 维命令，含站高）
"""
from __future__ import annotations

import argparse
import math
import os
import select
import signal
import sys
import termios
import threading
import time
import tty
from contextlib import closing, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import yaml

from rl_controller import map_all_legs as mapper
from rl_controller.commands import limit_velocity_command, resolve_policy_command
from rl_controller.core.config import RobotRLConfig
from rl_controller.core.observer import (
    GRAVITY_VECTOR, ObservationHistory, RobotState, quat_rotate_inverse,
)
from rl_controller.core.pd import compute_target_positions
from rl_controller.core.policy import load_policy
from rl_controller.real.config import (
    MotorBusConfig, MotorJointConfig, RealImuConfig, RealMotorConfig,
)
from rl_controller.real.hardware.unitree_m8010 import UnitreeM8010Backend
from rl_controller.real.hardware.yesense_yis130 import YesenseYis130Backend
from rl_controller.real.orientation import normalize_quaternion_wxyz
from rl_controller.real.types import JointCommand, JointState


ROOT = Path(__file__).resolve().parents[1]
CONSTANTS_PATH = ROOT / 'config/real/primuus_hardware_constants.yaml'
PROFILES = {
    '270': dict(profile=ROOT / 'config/primuus_fl_policy_270.yaml',
                policy=ROOT.parent / 'policies/policy.pt'),
    '276': dict(profile=ROOT / 'config/primuus.yaml',
                policy=ROOT / 'models/primuus/policy_1.pt'),
}

LEGS = ('FL', 'FR', 'RL', 'RR')
AXES = ('hip', 'thigh', 'calf')
JOINT_NAMES = tuple(f'{leg}_{axis}_joint' for leg in LEGS for axis in AXES)
LIMITS_RAD = {
    'hip': (-0.8378, 0.8378),
    'thigh': (-3.4907, 1.5708),
    'calf': (-2.7227, -0.8378),
}
INTERNAL_GEAR_RATIO = 6.33
BAUD_RATE = 4_000_000

STAND_POSE = np.array([0.0, -0.75, -1.5], dtype=np.float32)
# 实物躯干贴地全收时，折叠腿厚度大于腹底高度，四腿自然外八贴地。
# CAD 物理静置实测约：髋 -0.45 rad(-26°)、大腿 -1.15 rad(-66°)、小腿 -2.68 rad(-154°)。
PRONE_HIP_RAD = -0.45
PRONE_THIGH_RAD = -1.15
PRONE_CALF_RAD = -2.68
PRONE_POSE = np.array([PRONE_HIP_RAD, PRONE_THIGH_RAD, PRONE_CALF_RAD], dtype=np.float32)
START_POSES = {
    'prone': PRONE_POSE,                                                # 躯干落地、四腿自然外八
    'stool_folded': np.array([0.0, 0.0, -2.7227], dtype=np.float32),   # 凳上竖直垂下、膝全折
    'stool_extended': np.array([0.0, 0.0, -0.8378], dtype=np.float32), # 凳上竖直垂下、膝全伸
}

IO_HZ = 200.0
IO_DT = 1.0 / IO_HZ
DECIMATION = 4                     # 200 Hz / 4 = 50 Hz 策略
POLICY_DT = IO_DT * DECIMATION
# 两段式起立：1A 收外八拢腿 1.0 s + 1B 竖直蹬地 2.0 s，共 3.0 s。
RISE_SPLAY_DURATION_S = 1.0
RISE_EXTEND_DURATION_S = 2.0
RISE_DURATION_S = RISE_SPLAY_DURATION_S + RISE_EXTEND_DURATION_S
# 两段式软着陆：0.5 s 清零站稳 + 2.0 s 垂直蹲回 + 1.0 s 髋放回外八 + 0.2 s 保持。
LAND_ZERO_COMMAND_S = 0.5
LAND_SQUAT_DURATION_S = 2.0
LAND_SPLAY_DURATION_S = 1.0
RISE_KP_START = 15.0
RISE_KD_START = 0.8
POLICY_GAIN_BLEND_S = 0.5          # 起立切入 RL 策略时的 Kp/Kd 平滑过渡时长 [s]
MAX_TARGET_STEP_RAD = 0.06         # 200 Hz 下 12 rad/s 目标角限速（与真机验证的 run_fl_walk 一致）
MAX_JOINT_VELOCITY_RAD_S = 14.0
MAX_TEMPERATURE_C = mapper.MAX_TEMPERATURE_C
MAX_CONSECUTIVE_FRAME_ERRORS = 5
STATE_TIMEOUT_S = 0.05
# 270 模型低速死区：vx<0.35 时对角小腿目标差过小、原地蹭；正常行走用 0.55 起步。
FORWARD_SPEED = 0.55
MAX_FORWARD_SPEED = 1.0
TURN_RATE = 0.25
VX_ACCEL = 1.8
YAW_ACCEL = 0.8
STAND_HOLD_BEFORE_AUTO_S = 1.0
CROUCH_HEIGHT_M = 0.20
FAKE_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
# 真 IMU（Yesense YIS30/YIS130）在线参数。未传 --imu-device 时保留假水平兼容模式。
IMU_BAUD_CANDIDATES = (460800, 921600, 115200)
IMU_MAX_AGE_S = 0.10
IMU_TILT_LIMIT_DEG = 42.0
IMU_IDENTITY_MOUNT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
ZERO3 = np.zeros(3, dtype=np.float32)
ZERO12 = np.zeros(12, dtype=np.float32)
STOP_KEYS = (' ', 'i', 'q', '\x03')
_STOP_FLAG = False
_VIEWER_USED = False


class StopRequested(Exception):
    """现场按键或信号请求立即 BRAKE 停机。"""


def _on_signal(_signum, _frame):
    global _STOP_FLAG
    _STOP_FLAG = True


def install_stop_handlers() -> None:
    global _STOP_FLAG
    _STOP_FLAG = False
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _on_signal)


def check_health(state, cfg: RealMotorConfig) -> None:
    """真实硬件底线保护；任一触发都会走到外层 safe_stop()。"""
    for index, joint in enumerate(cfg.joints):
        error = int(state.error[index])
        if error != 0:
            raise RuntimeError(f'{joint.joint_name} 硬件故障 merror={error}')
        temperature = float(state.temperature[index])
        if temperature >= MAX_TEMPERATURE_C:
            raise RuntimeError(f'{joint.joint_name} 温度 {temperature:.1f} °C >= {MAX_TEMPERATURE_C:g} °C')
        position = float(state.position[index])
        velocity = float(state.velocity[index])
        if not (math.isfinite(position) and math.isfinite(velocity)):
            raise RuntimeError(f'{joint.joint_name} 反馈出现非有限值')
        if abs(velocity) > MAX_JOINT_VELOCITY_RAD_S:
            raise RuntimeError(f'{joint.joint_name} 角速度 {velocity:+.2f} rad/s 超过 '
                               f'{MAX_JOINT_VELOCITY_RAD_S:g} rad/s')


def motor_command(position, kp, kd, now: float) -> JointCommand:
    position = np.asarray(position, dtype=np.float32).reshape(12)
    kp_vec = (np.full(12, float(kp), dtype=np.float32) if np.isscalar(kp)
              else np.asarray(kp, dtype=np.float32).reshape(12))
    kd_vec = (np.full(12, float(kd), dtype=np.float32) if np.isscalar(kd)
              else np.asarray(kd, dtype=np.float32).reshape(12))
    return JointCommand(position, ZERO12, kp_vec, kd_vec, ZERO12, float(now))


def load_motor_config(constants: dict, kp: float, kd: float) -> RealMotorConfig:
    knee_external = float(constants['knee_external_gear_ratio'])
    legs = constants.get('legs') or {}
    missing = [leg for leg in LEGS if leg not in legs]
    if missing:
        raise ValueError(f'硬件常量表缺少 {missing} 三腿映射，请先运行 map_all_legs.py 完成识别')
    buses, joints = [], []
    for leg in LEGS:
        entry = legs[leg]
        buses.append(MotorBusConfig(name=leg, device=str(entry['device']), baud_rate=BAUD_RATE))
        for axis in AXES:
            item = entry['joints'][axis]
            lower, upper = LIMITS_RAD[axis]
            joints.append(MotorJointConfig(
                joint_name=f'{leg}_{axis}_joint',
                bus=leg,
                motor_id=int(item['motor_id']),
                direction=int(item['direction']),
                zero_offset_rad=0.0,
                gear_ratio=INTERNAL_GEAR_RATIO,
                external_gear_ratio=(knee_external if axis == 'calf' else 1.0),
                position_limits_rad=np.array([lower, upper], dtype=np.float32),
                max_target_step_rad=MAX_TARGET_STEP_RAD,
                kp=float(kp),
                kd=float(kd),
            ))
    return RealMotorConfig(
        backend='unitree_m8010',
        buses=tuple(buses),
        joints=tuple(joints),
        io_frequency_hz=IO_HZ,
        state_timeout_s=STATE_TIMEOUT_S,
        max_frame_retries=1,
        max_consecutive_errors=MAX_CONSECUTIVE_FRAME_ERRORS,
    )


def folded_pose_vector(hip_rad: float = 0.0) -> np.ndarray:
    """收外八后的竖直折叠姿态 [hip, -1.15, -2.68]×4。"""
    base = np.array([float(hip_rad), PRONE_THIGH_RAD, PRONE_CALF_RAD], dtype=np.float32)
    return np.tile(base, len(LEGS)).astype(np.float32)


def start_pose_vector(pose_name: str, prone_hip_rad: float = PRONE_HIP_RAD) -> np.ndarray:
    if pose_name == 'prone':
        base = np.array([float(prone_hip_rad), PRONE_THIGH_RAD, PRONE_CALF_RAD], dtype=np.float32)
    else:
        base = START_POSES[pose_name].astype(np.float32)
    return np.tile(base, len(LEGS)).astype(np.float32)


def joint_bounds(cfg: RealMotorConfig) -> tuple[np.ndarray, np.ndarray]:
    lower = np.array([joint.position_min_rad for joint in cfg.joints], dtype=np.float32)
    upper = np.array([joint.position_max_rad for joint in cfg.joints], dtype=np.float32)
    return lower, upper


def apply_zero_offsets(cfg: RealMotorConfig, offsets: np.ndarray) -> RealMotorConfig:
    joints = tuple(
        replace(joint, zero_offset_rad=float(offsets[index]))
        for index, joint in enumerate(cfg.joints)
    )
    return replace(cfg, joints=joints)


def compute_zero_offsets(start_pose: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """本次上电就地取零：让当前实测角恰好等于启动姿态。"""
    return (np.asarray(start_pose, dtype=np.float64)
            - np.asarray(measured, dtype=np.float64)).astype(np.float64)


def cosine_blend(begin: np.ndarray, end: np.ndarray, phase: float) -> np.ndarray:
    phase = min(1.0, max(0.0, float(phase)))
    smooth = 0.5 * (1.0 - math.cos(math.pi * phase))
    return (np.asarray(begin, dtype=np.float64)
            + smooth * (np.asarray(end, dtype=np.float64) - np.asarray(begin, dtype=np.float64)))


def slew_toward(values: np.ndarray, targets: np.ndarray, max_delta: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    return values + np.clip(targets - values, -max_delta, max_delta)


def _slew_scalar(value: float, target: float, max_delta: float) -> float:
    return value + float(np.clip(target - value, -max_delta, max_delta))


class WalkCommandState:
    """将按键或 ROS 目标转换为策略的平滑速度和站高命令。"""

    def __init__(self, height_config, forward_speed: float = FORWARD_SPEED):
        self.height_config = height_config
        self.forward_speed = float(forward_speed)
        self.forward = False
        self.cruise = False
        self.turn = 0.0
        self.height = None if height_config is None else float(height_config.default)
        self.height_target = self.height
        self.crouched = False
        self.value = np.zeros(3, dtype=np.float32)

    def begin_auto(self, vx: float) -> None:
        self.forward = True
        self.cruise = True
        self.forward_speed = float(vx)

    def handle(self, key: str) -> str | None:
        key = key.lower()
        if key in STOP_KEYS:
            return 'stop'
        if key == 'z':
            return 'land'
        if key == 's':
            self.forward = False
            self.cruise = False
            self.turn = 0.0
            return 'stop_walk'
        if key == 'w':
            self.forward = True
            self.cruise = False
            self.forward_speed = FORWARD_SPEED
            return 'forward'
        if key == 'a':
            self.turn = +TURN_RATE
            return 'turn_left'
        if key == 'd':
            self.turn = -TURN_RATE
            return 'turn_right'
        if key == 'c':
            if self.height_config is None:
                return 'no_height'
            self.crouched = not self.crouched
            self.height_target = (CROUCH_HEIGHT_M if self.crouched
                                  else float(self.height_config.default))
            return 'height'
        return None

    def advance(self, dt: float, ros_target: np.ndarray | None = None) -> None:
        if ros_target is None:
            vx = self.forward_speed if self.forward else 0.0
            vy, yaw = 0.0, self.turn
        else:
            vx, vy, yaw = ros_target
        self.value[0] = _slew_scalar(float(self.value[0]), vx, VX_ACCEL * dt)
        self.value[1] = _slew_scalar(float(self.value[1]), vy, VX_ACCEL * dt)
        self.value[2] = _slew_scalar(float(self.value[2]), yaw, YAW_ACCEL * dt)
        if self.height_config is not None:
            self.height = _slew_scalar(
                float(self.height), float(self.height_target),
                float(self.height_config.transition_rate) * dt)

    def policy_command(self, cfg: RobotRLConfig) -> np.ndarray:
        height = None if cfg.height_command is None else float(self.height)
        return resolve_policy_command(self.value, cfg.height_command, height=height)


class TerminalKeys:
    """cbreak 终端非阻塞按键；不需要 root/evdev。"""

    def __init__(self):
        self._fd = None
        self._restore = None

    def __enter__(self) -> 'TerminalKeys':
        if sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._restore = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc_info) -> None:
        if self._fd is not None and self._restore is not None:
            termios.tcsetattr(self._fd, termios.TCSANOW, self._restore)

    def poll(self) -> str | None:
        if self._fd is None:
            return None
        while select.select([self._fd], [], [], 0.0)[0]:
            data = os.read(self._fd, 1)
            if not data:
                return None
            return data.decode('utf-8', 'ignore')
        return None


class ScriptedKeys:
    """测试/无人值守用按键序列。"""

    def __init__(self, keys):
        self._keys = list(keys)

    def __enter__(self) -> 'ScriptedKeys':
        return self

    def __exit__(self, *exc_info) -> None:
        return None

    def poll(self) -> str | None:
        return self._keys.pop(0) if self._keys else None


class MujocoMotorBackend:
    """MuJoCo 预演后端：接口与 UnitreeM8010Backend 一致，不驱动真机。

    kp/kd 在仿真里按同一关节端增益、每次物理步重算 PD 力矩，模拟 GO-M8010-6
    的内部闭环；zero_offset 语义与真机一致（measured = 物理关节角 + 偏移）。
    """

    def __init__(self, cfg: RealMotorConfig, xml_path, start_pose: np.ndarray,
                 simulation_dt: float, settle_s: float = 1.0, torque_speed=None,
                 viewer: bool = False):
        try:
            import mujoco
        except ImportError as exc:  # pragma: no cover - 取决于运行环境
            raise RuntimeError('--sim 需要 mujoco：pip install mujoco') from exc
        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.opt.timestep = float(simulation_dt)
        self.data = mujoco.MjData(self.model)
        self.simulation_dt = float(simulation_dt)
        self.start_pose = np.asarray(start_pose, dtype=np.float64)
        self.cfg = cfg
        self.zero_offset = np.zeros(12, dtype=np.float64)
        self.torque_speed = None if torque_speed is None else np.asarray(torque_speed, dtype=np.float64)
        self.qpos_adr = np.array([
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in JOINT_NAMES], dtype=np.int32)
        self.qvel_adr = np.array([
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in JOINT_NAMES], dtype=np.int32)
        self.act_ids = np.array([self._actuator_for_joint(index) for index in range(12)], dtype=np.int32)
        self.torque_limits = np.array([
            float(max(abs(self.model.actuator_ctrlrange[act][0]),
                      abs(self.model.actuator_ctrlrange[act][1])))
            if bool(self.model.actuator_ctrllimited[act]) else np.inf
            for act in self.act_ids], dtype=np.float64)
        self._open = False
        self._stopped = True
        self._viewer_requested = bool(viewer)
        self._viewer = None
        self._last_sync = 0.0

    def _actuator_for_joint(self, index: int) -> int:
        joint_id = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_JOINT, JOINT_NAMES[index])
        for actuator in range(self.model.nu):
            if int(self.model.actuator_trnid[actuator][0]) == joint_id:
                return actuator
        raise RuntimeError(f'MuJoCo 模型里找不到 {JOINT_NAMES[index]} 的执行器')

    def _settled_base_height(self) -> float:
        data = self.data
        data.qpos[:] = 0.0
        data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        data.qpos[self.qpos_adr] = self.start_pose
        for height in np.arange(0.40, 0.02, -0.005):
            data.qpos[2] = height
            self._mj.mj_forward(self.model, data)
            if data.ncon > 0 and min(float(data.contact[i].dist) for i in range(data.ncon)) > -0.005:
                return float(height) + 0.001
        return 0.12

    def _apply_pd(self, target_physical: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> np.ndarray:
        q = self.data.qpos[self.qpos_adr].copy()
        dq = self.data.qvel[self.qvel_adr].copy()
        torque = kp * (target_physical - q) - kd * dq
        if self.torque_speed is not None:
            peak, knee, no_load = self.torque_speed.T
            fraction = np.clip((no_load - np.abs(dq)) / (no_load - knee), 0.0, 1.0)
            torque = np.clip(torque, -np.minimum(self.torque_limits, peak * fraction),
                             np.minimum(self.torque_limits, peak * fraction))
        else:
            torque = np.clip(torque, -self.torque_limits, self.torque_limits)
        self.data.ctrl[:] = 0.0
        self.data.ctrl[self.act_ids] = torque
        return torque

    def open(self) -> None:
        data = self.data
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        data.qpos[2] = self._settled_base_height()
        data.qpos[self.qpos_adr] = self.start_pose
        self._mj.mj_forward(self.model, data)
        # 落位稳定：保持启动姿态 1 s，等机身自然压到地面后静止。
        hold_kp = np.full(12, 60.0)
        hold_kd = np.full(12, 3.0)
        steps = int(round(1.0 / self.simulation_dt))
        for _ in range(steps):
            self._apply_pd(self.start_pose, hold_kp, hold_kd)
            self._mj.mj_step(self.model, self.data)
        self.data.ctrl[:] = 0.0
        self._open = True
        self._stopped = False
        if self._viewer_requested:
            self._start_viewer()

    def _start_viewer(self) -> None:
        try:
            from mujoco import viewer as mj_viewer
            self._viewer = mj_viewer.launch_passive(self.model, self.data)
        except Exception as exc:  # noqa: BLE001 - 需要把显示环境问题说清楚
            raise RuntimeError(
                f'无法打开 MuJoCo 可视化窗口（DISPLAY={os.environ.get("DISPLAY")}）：{exc}') from exc
        self._viewer.cam.distance = 1.4
        self._viewer.cam.elevation = -18.0
        self._viewer.cam.azimuth = 135.0
        self._sync_viewer(force=True)

    def _sync_viewer(self, force: bool = False) -> None:
        if self._viewer is None:
            return
        if not self._viewer.is_running():
            # 现场关窗口只表示不再显示，仿真继续把剩余流程（含软着陆）跑完。
            print('提示：可视化窗口已关闭，仿真转入无界面继续完成剩余流程。', flush=True)
            self._viewer = None
            return
        now = time.monotonic()
        if not force and now - self._last_sync < 1.0 / 60.0:
            return
        self._last_sync = now
        self._viewer.cam.lookat[:] = (float(self.data.qpos[0]), float(self.data.qpos[1]), 0.15)
        self._viewer.sync()

    def _close_viewer(self) -> None:
        if self._viewer is not None:
            try:
                self._viewer.close()
            finally:
                self._viewer = None

    def configure(self, cfg: RealMotorConfig) -> None:
        self.cfg = cfg
        self.zero_offset = np.array([joint.zero_offset_rad for joint in cfg.joints], dtype=np.float64)

    def cycle(self, command: JointCommand) -> JointState:
        if not self._open or self._stopped:
            raise RuntimeError('MuJoCo 后端未打开或已急停')
        target = np.asarray(command.position, dtype=np.float64) - self.zero_offset
        kp = np.asarray(command.kp, dtype=np.float64).reshape(12)
        kd = np.asarray(command.kd, dtype=np.float64).reshape(12)
        steps = max(1, int(round(IO_DT / self.simulation_dt)))
        torque = np.zeros(12)
        for _ in range(steps):
            torque = self._apply_pd(target, kp, kd)
            self._mj.mj_step(self.model, self.data)
        self._sync_viewer()
        measured = self.data.qpos[self.qpos_adr].copy() + self.zero_offset
        velocity = self.data.qvel[self.qvel_adr].copy()
        return JointState(
            position=measured, velocity=velocity, torque=torque,
            temperature=np.full(12, 30.0), error=np.zeros(12, dtype=np.int64),
            timestamp=time.monotonic())

    def base_summary(self) -> dict:
        quat = self.data.qpos[3:7]
        w, x, y, z = (float(value) for value in quat)
        roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
        return dict(height=float(self.data.qpos[2]), x=float(self.data.qpos[0]),
                    y=float(self.data.qpos[1]), roll=roll, pitch=pitch,
                    vx=float(self.data.qvel[0]), vy=float(self.data.qvel[1]))

    def safe_stop(self) -> None:
        self._stopped = True
        if self._open:
            self.data.ctrl[:] = 0.0

    def close(self) -> None:
        self._open = False
        self._close_viewer()

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def safe_stopped(self) -> bool:
        return self._stopped


def checked_action(actor, observation):
    action = actor.infer(observation)
    if np.shape(action) != (len(JOINT_NAMES),) or not np.isfinite(action).all():
        raise ValueError('策略输出须为 12 个有限动作')
    return action


def load_checked_actor(mode, path, backend, *, trials):
    cfg = RobotRLConfig.from_yaml(PROFILES[mode]['profile'], policy_path=path)
    if tuple(cfg.joint_names) != JOINT_NAMES:
        raise ValueError('配置中的关节顺序与主控 12 轴不同')
    if cfg.num_obs != int(mode) or cfg.num_actions != len(JOINT_NAMES):
        raise ValueError('配置的观测维度或动作数与所选策略不符')
    if not math.isclose(cfg.control_decimation * cfg.simulation_dt, POLICY_DT):
        raise ValueError('配置策略周期与主控周期不同')
    actor = load_policy(path, backend=backend, device='cpu', cpu_threads=1)
    stimuli = (np.zeros(cfg.num_obs, dtype=np.float32),
               np.linspace(-.25, .25, cfg.num_obs, dtype=np.float32))
    durations_ms = []
    for i in range(trials):
        start = time.perf_counter()
        checked_action(actor, stimuli[i % len(stimuli)])
        durations_ms.append((time.perf_counter() - start) * 1000)
    return cfg, actor, durations_ms


def load_actor(args) -> tuple[RobotRLConfig, object]:
    path = Path(args.policy_path) if args.policy_path else PROFILES[args.policy_mode]['policy']
    cfg, actor, _ = load_checked_actor(args.policy_mode, path, args.policy_backend, trials=8)
    return cfg, actor


def _raise_if_requested(keys) -> None:
    global _STOP_FLAG
    if _STOP_FLAG:
        raise StopRequested
    key = keys.poll()
    if key is not None and key.lower() in STOP_KEYS:
        raise StopRequested


def _tick(next_tick: float) -> float:
    now = time.monotonic()
    if next_tick > now:
        time.sleep(next_tick - now)
        return next_tick + IO_DT
    return now + IO_DT


def quat_yaw_deg(quaternion) -> float:
    w, x, y, z = (float(v) for v in quaternion)
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_roll_pitch_deg(quaternion) -> tuple[float, float]:
    w, x, y, z = (float(v) for v in quaternion)
    roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
    return roll, pitch


class ImuReader:
    """后台线程持续读取真 IMU，主循环只取最新鲜的一帧，绝不阻塞 200 Hz 电机循环。"""

    def __init__(self, device: str, baud: int | None = None, mount_quat=None,
                 max_age_s: float = IMU_MAX_AGE_S):
        self.device = str(device)
        self.baud = baud
        self.max_age_s = float(max_age_s)
        mount = IMU_IDENTITY_MOUNT if mount_quat is None else np.asarray(mount_quat, dtype=np.float64)
        self.mount_quat = normalize_quaternion_wxyz(mount, 'imu mount quaternion')
        self._backend = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = None
        self._received_at = None
        self._error = None

    def _config(self, baud: int) -> RealImuConfig:
        return RealImuConfig(
            backend='yesense_yis130',
            device=self.device,
            baud_rate=int(baud),
            quaternion_order='wxyz',
            mounting_quaternion_wxyz=self.mount_quat,
            angular_velocity_unit='deg/s',
            state_timeout_s=self.max_age_s,
        )

    def open(self) -> 'ImuReader':
        candidates = (self.baud,) if self.baud else IMU_BAUD_CANDIDATES
        problems = []
        for baud in candidates:
            backend = YesenseYis130Backend(self._config(baud))
            try:
                backend.open()
                backend.read()
            except Exception as exc:  # noqa: BLE001 - 探测下一个波特率
                problems.append(f'{baud}: {exc}')
                try:
                    backend.close()
                except Exception:  # noqa: BLE001
                    pass
                continue
            self._backend = backend
            self.baud = int(baud)
            break
        if self._backend is None:
            raise RuntimeError('IMU 自动探测波特率失败：' + ' | '.join(problems))
        self._thread = threading.Thread(target=self._run, name='imu-reader', daemon=True)
        self._thread.start()
        # 等第一帧新鲜数据，快速暴露接线问题。
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                self.latest()
                return self
            except RuntimeError:
                time.sleep(0.02)
        raise RuntimeError('IMU 已打开但 2 秒内没有新鲜数据')

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                state = self._backend.read()
            except Exception as exc:  # noqa: BLE001 - 记录后继续重试
                with self._lock:
                    self._error = str(exc)
                time.sleep(0.01)
                continue
            with self._lock:
                self._state = state
                self._received_at = time.monotonic()
                self._error = None

    def latest(self):
        with self._lock:
            state = self._state
            received_at = self._received_at
            error = self._error
        if state is None or received_at is None:
            raise RuntimeError(f'IMU 尚无有效数据：{error or "等待首帧"}')
        age = time.monotonic() - received_at
        if age > self.max_age_s:
            raise RuntimeError(f'IMU 数据超时 {age * 1000:.0f} ms > {self.max_age_s * 1000:.0f} ms')
        return state

    def attitude_deg(self) -> tuple[float, float]:
        state = self.latest()
        return quat_roll_pitch_deg(state.quaternion_wxyz)

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=1.0)
        backend, self._backend = self._backend, None
        if backend is not None:
            try:
                backend.close()
            except Exception:  # noqa: BLE001
                pass


def check_imu_guard(imu: ImuReader) -> tuple[float, float]:
    """真 IMU 倾覆/超时保护；返回当前 roll/pitch（度）。"""
    roll, pitch = imu.attitude_deg()
    if abs(roll) > IMU_TILT_LIMIT_DEG or abs(pitch) > IMU_TILT_LIMIT_DEG:
        raise RuntimeError(
            f'IMU 倾覆保护：roll={roll:+.1f}° pitch={pitch:+.1f}° 超过 ±{IMU_TILT_LIMIT_DEG:g}°，立即 BRAKE')
    return roll, pitch


def _policy_target(actor, cfg: RobotRLConfig, history: ObservationHistory,
                   last_action: np.ndarray, state: JointState,
                   command_state: WalkCommandState,
                   imu: 'ImuReader | None' = None,
                   imu_mode: str = 'full',
                   angvel_sign: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    if imu is None:
        base_quat = FAKE_QUAT.copy()
        base_ang_vel = ZERO3.copy()   # 兼容模式：假水平 + 零角速度
    else:
        imu_state = imu.latest()
        if imu_mode in ('full', 'quat'):
            base_quat = np.asarray(imu_state.quaternion_wxyz, dtype=np.float32)
        else:
            base_quat = FAKE_QUAT.copy()
        if imu_mode in ('full', 'rate'):
            base_ang_vel = np.asarray(imu_state.angular_velocity, dtype=np.float32) * angvel_sign
        else:
            base_ang_vel = ZERO3.copy()
    robot = RobotState(
        base_pos=ZERO3.copy(),
        base_quat=base_quat,
        base_lin_vel=ZERO3.copy(),
        base_ang_vel=base_ang_vel,
        joint_pos=np.asarray(state.position, dtype=np.float32),
        joint_vel=np.asarray(state.velocity, dtype=np.float32),
    )
    command = command_state.policy_command(cfg)
    observation = history.update(robot, command, last_action)
    observation = np.clip(observation, -cfg.clip_observations, cfg.clip_observations)
    raw_action = checked_action(actor, observation)
    clipped = np.clip(raw_action, -cfg.clip_actions, cfg.clip_actions).astype(np.float32)
    return compute_target_positions(clipped, cfg), clipped


def _describe_command(command_state: WalkCommandState) -> str:
    value = command_state.value
    text = f'vx={value[0]:+.2f} m/s, vy={value[1]:+.2f} m/s, yaw={value[2]:+.2f} rad/s'
    if command_state.height is not None:
        text += f', 目标站高={command_state.height:.2f} m'
    return text


def _resolve_gain_vectors(args) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (rise_kp, rise_kd, policy_kp, policy_kd) 四组 12 维关节端增益向量。"""
    rise_kp_val = float(args.kp if getattr(args, 'rise_kp', None) is None else args.rise_kp)
    rise_kd_val = float(args.kd if getattr(args, 'rise_kd', None) is None else args.rise_kd)
    rise_kp = np.full(12, rise_kp_val, dtype=np.float32)
    rise_kd = np.full(12, rise_kd_val, dtype=np.float32)
    kp_axes = getattr(args, 'policy_kp_axes', None)
    kd_axes = getattr(args, 'policy_kd_axes', None)
    policy_kp = (np.tile(np.asarray(kp_axes, dtype=np.float32), len(LEGS))
                 if kp_axes is not None else np.full(12, float(args.kp), dtype=np.float32))
    policy_kd = (np.tile(np.asarray(kd_axes, dtype=np.float32), len(LEGS))
                 if kd_axes is not None else np.full(12, float(args.kd), dtype=np.float32))
    return rise_kp, rise_kd, policy_kp, policy_kd


def rise_phase(backend, cfg: RealMotorConfig, args, keys, start_pose: np.ndarray, out) -> JointState:
    stand_pose = np.tile(STAND_POSE, len(LEGS)).astype(np.float32)
    folded_pose = folded_pose_vector(0.0)
    rise_kp, rise_kd, _, _ = _resolve_gain_vectors(args)
    out(f'阶段 1/3：两段式起立共 {RISE_DURATION_S:.1f} s：'
        f'1A 前 {RISE_SPLAY_DURATION_S:.1f} s 四髋外八→0 收拢（大腿小腿保持 -1.15/-2.68），'
        f'1B 后 {RISE_EXTEND_DURATION_S:.1f} s 竖直蹬地到站姿 [0, -0.75, -1.5]×4，'
        f'kp {RISE_KP_START:g}→{float(rise_kp[0]):g}')
    begin = time.monotonic()
    next_tick = begin
    state = None
    while True:
        _raise_if_requested(keys)
        now = time.monotonic()
        elapsed = now - begin
        if elapsed < RISE_SPLAY_DURATION_S:
            phase_a = min(1.0, max(0.0, elapsed / RISE_SPLAY_DURATION_S))
            target = cosine_blend(start_pose, folded_pose, phase_a)
        else:
            phase_b = min(1.0, max(0.0, (elapsed - RISE_SPLAY_DURATION_S) / RISE_EXTEND_DURATION_S))
            target = cosine_blend(folded_pose, stand_pose, phase_b)
        progress = min(1.0, max(0.0, elapsed / RISE_DURATION_S))
        target = target.astype(np.float32)
        kp_vec = (RISE_KP_START + progress * (rise_kp - RISE_KP_START)).astype(np.float32)
        kd_vec = (RISE_KD_START + progress * (rise_kd - RISE_KD_START)).astype(np.float32)
        state = backend.cycle(motor_command(target, kp_vec, kd_vec, now))
        check_health(state, cfg)
        next_tick = _tick(next_tick)
        if elapsed >= RISE_DURATION_S:
            return state


def land_phase(backend, actor, robot_cfg: RobotRLConfig, cfg: RealMotorConfig, args, keys,
               command_state: WalkCommandState, history: ObservationHistory,
               last_action: np.ndarray, state: JointState, out,
               imu: 'ImuReader | None' = None) -> JointState:
    lower, upper = joint_bounds(cfg)
    squat_pose = folded_pose_vector(0.0)
    prone_pose = folded_pose_vector(float(args.prone_hip_rad))
    command_state.forward = False
    command_state.cruise = False
    command_state.turn = 0.0
    command_state.value[:] = 0.0
    out(f'软着陆：先清零速度站稳 {LAND_ZERO_COMMAND_S:.1f} s，'
        f'再 {LAND_SQUAT_DURATION_S:.1f} s 垂直蹲回 [0, -1.15, -2.68]×4，'
        f'最后 {LAND_SPLAY_DURATION_S:.1f} s 四髋放回外八 {float(args.prone_hip_rad):+.2f} rad 贴地')
    hold_begin = time.monotonic()
    next_tick = hold_begin
    io_step = 0
    target = np.clip(np.asarray(state.position, dtype=np.float32), lower, upper)
    desired = target.copy()
    rise_kp, rise_kd, policy_kp, policy_kd = _resolve_gain_vectors(args)
    while time.monotonic() - hold_begin < LAND_ZERO_COMMAND_S:
        _raise_if_requested(keys)
        if imu is not None:
            check_imu_guard(imu)
        if io_step % DECIMATION == 0:
            desired, last_action = _policy_target(actor, robot_cfg, history, last_action, state,
                                                  command_state, imu, getattr(args, 'imu_mode', 'full'),
                                                  float(getattr(args, 'imu_angvel_sign', 1.0)))
            desired = np.clip(desired, lower, upper)
        target = np.clip(slew_toward(target, desired, MAX_TARGET_STEP_RAD), lower, upper).astype(np.float32)
        state = backend.cycle(motor_command(target, policy_kp, policy_kd, time.monotonic()))
        check_health(state, cfg)
        io_step += 1
        next_tick = _tick(next_tick)
    # 第一段：2.0 s 垂直蹲回竖直折叠姿态（髋保持 0）。
    begin_pose = np.clip(np.asarray(state.position, dtype=np.float32), lower, upper)
    begin = time.monotonic()
    next_tick = begin
    while True:
        _raise_if_requested(keys)
        elapsed = time.monotonic() - begin
        phase = min(1.0, max(0.0, elapsed / LAND_SQUAT_DURATION_S))
        target = np.clip(cosine_blend(begin_pose, squat_pose, phase), lower, upper).astype(np.float32)
        state = backend.cycle(motor_command(target, rise_kp, rise_kd, time.monotonic()))
        check_health(state, cfg)
        next_tick = _tick(next_tick)
        if phase >= 1.0:
            break
    # 第二段：1.0 s 把四髋放回外八角，让腹部轻贴地面。
    begin_pose = np.clip(np.asarray(state.position, dtype=np.float32), lower, upper)
    begin = time.monotonic()
    next_tick = begin
    while True:
        _raise_if_requested(keys)
        elapsed = time.monotonic() - begin
        phase = min(1.0, max(0.0, elapsed / LAND_SPLAY_DURATION_S))
        target = np.clip(cosine_blend(begin_pose, prone_pose, phase), lower, upper).astype(np.float32)
        state = backend.cycle(motor_command(target, rise_kp, rise_kd, time.monotonic()))
        check_health(state, cfg)
        next_tick = _tick(next_tick)
        if phase >= 1.0:
            break
    hold_begin = time.monotonic()
    while time.monotonic() - hold_begin < 0.2:
        _raise_if_requested(keys)
        state = backend.cycle(motor_command(prone_pose, rise_kp, rise_kd, time.monotonic()))
        check_health(state, cfg)
        next_tick = _tick(next_tick)
    return state


def run_sequence(backend, actor, cfg: RealMotorConfig, args, keys, out=print,
                 imu: 'ImuReader | None' = None, ros=None) -> str:
    global _STOP_FLAG
    lower, upper = joint_bounds(cfg)
    start_pose = start_pose_vector(args.start_pose, args.prone_hip_rad)
    state = backend.cycle(motor_command(start_pose, 0.0, 0.0, time.monotonic()))
    check_health(state, cfg)
    state = rise_phase(backend, cfg, args, keys, start_pose, out)
    if imu is not None:
        roll, pitch = check_imu_guard(imu)
        out(f'真 IMU 已接管：起立完成，roll={roll:+.1f}° pitch={pitch:+.1f}°')

    history = ObservationHistory(args.robot_cfg)
    last_action = np.zeros(args.robot_cfg.num_actions, dtype=np.float32)
    command_state = WalkCommandState(args.robot_cfg.height_command)
    target = np.clip(np.asarray(state.position, dtype=np.float32), lower, upper)
    desired = target.copy()
    if ros is None:
        out('阶段 2/3：站姿保持中，RL 策略闭环。按键：'
            f'w=前进{FORWARD_SPEED:.2f}  s=站定  a/d=左/右转  z=软着陆趴回  '
            + ('c=站高切换  ' if args.robot_cfg.height_command is not None else '')
            + '空格/i/q/Ctrl+C=急停')
    else:
        out('阶段 2/3：零速站稳后接收 /cmd_vel。z=软着陆，空格/i/q/Ctrl+C=急停。')
    ros_active = False
    stand_began = time.monotonic()
    auto_started = None
    walk_began = time.monotonic()
    rise_kp, rise_kd, policy_kp, policy_kd = _resolve_gain_vectors(args)
    next_tick = time.monotonic()
    io_step = 0
    last_log = 0.0
    imu_roll = imu_pitch = imu_yaw = 0.0
    while True:
        if _STOP_FLAG:
            raise StopRequested
        if imu is not None:
            imu_roll, imu_pitch = check_imu_guard(imu)
            imu_yaw = quat_yaw_deg(imu.latest().quaternion_wxyz)
        key = keys.poll()
        if key is not None and (ros is None or key.lower() in (*STOP_KEYS, 'z')):
            action = command_state.handle(key)
            if action == 'stop':
                raise StopRequested
            if action == 'land':
                break
            if action == 'stop_walk':
                out('  速度命令清零，原地站稳。')
            elif action == 'forward':
                out(f'  前进命令 {FORWARD_SPEED:.2f} m/s（平滑加速）。')
            elif action == 'turn_left':
                out(f'  左转命令 yaw={TURN_RATE:+.2f} rad/s。')
            elif action == 'turn_right':
                out(f'  右转命令 yaw={-TURN_RATE:+.2f} rad/s。')
            elif action == 'height':
                out(f'  目标站高切换为 {command_state.height_target:.2f} m（按 rate 平滑过渡）。')
            elif action == 'no_height':
                out('  当前 270 维模型没有站高通道，c 键忽略。')
        now = time.monotonic()
        if args.auto_walk is not None and auto_started is None and now - stand_began >= STAND_HOLD_BEFORE_AUTO_S:
            command_state.begin_auto(args.auto_walk)
            auto_started = now
            out(f'  自动行走：站稳 {STAND_HOLD_BEFORE_AUTO_S:.1f} s 后下发 vx={args.auto_walk:.2f} m/s。')
        if (auto_started is not None and args.auto_land_after is not None
                and time.monotonic() - auto_started >= args.auto_land_after):
            out(f'  --auto-land-after={args.auto_land_after:g} s 到点，自动软着陆。')
            break
        if io_step % DECIMATION == 0:
            ros_target = None
            if ros is not None:
                ros.poll()
                vx, vy, yaw = ros.command()
                forward, reverse, lateral, angular = args.ros_speed_limits
                robot_cfg = args.robot_cfg
                ros_target = limit_velocity_command(
                    (max(-reverse, min(forward, vx)),
                     max(-lateral, min(lateral, vy)),
                     max(-angular, min(angular, yaw))),
                    robot_cfg.command_limits,
                    robot_cfg.max_translation_speed,
                    robot_cfg.motion_limits,
                )
            command_state.advance(POLICY_DT, ros_target)
            desired, last_action = _policy_target(actor, args.robot_cfg, history, last_action,
                                                  state, command_state, imu, getattr(args, 'imu_mode', 'full'),
                                                  float(getattr(args, 'imu_angvel_sign', 1.0)))
            desired = np.clip(desired, lower, upper)
        target = np.clip(slew_toward(target, desired, MAX_TARGET_STEP_RAD), lower, upper).astype(np.float32)
        blend = min(1.0, max(0.0, (time.monotonic() - walk_began) / POLICY_GAIN_BLEND_S))
        cur_kp = (rise_kp + blend * (policy_kp - rise_kp)).astype(np.float32)
        cur_kd = (rise_kd + blend * (policy_kd - rise_kd)).astype(np.float32)
        state = backend.cycle(motor_command(target, cur_kp, cur_kd, time.monotonic()))
        check_health(state, cfg)
        io_step += 1
        now = time.monotonic()
        if ros is not None and now - stand_began >= STAND_HOLD_BEFORE_AUTO_S:
            if not ros_active:
                ros.activate()
                ros_active = True
                out('Primuus 已站稳，开始接收 /cmd_vel。')
            ros.report_ready(True)
        if now - walk_began - last_log >= 1.0:
            last_log = now - walk_began
            max_temp = float(np.max(state.temperature))
            tracking = np.rad2deg(np.abs(np.asarray(target, dtype=np.float64)
                                         - np.asarray(state.position, dtype=np.float64)))
            torque_abs = np.abs(np.asarray(state.torque, dtype=np.float64))
            leg_torques = [round(float(torque_abs[index * 3:(index + 1) * 3].max()), 1)
                           for index in range(len(LEGS))]
            leg_errors = [round(float(tracking[index * 3:(index + 1) * 3].max()), 1)
                          for index in range(len(LEGS))]
            if hasattr(backend, 'base_summary'):
                base = backend.base_summary()
                angles = np.round(np.rad2deg(state.position), 1).tolist()
                out(f'  [行走 {now - walk_began:4.1f}s] {_describe_command(command_state)} | '
                    f'机身高度 {base["height"]:.3f} m x={base["x"]:+.3f} m '
                    f'横滚/俯仰 {base["roll"]:+.1f}/{base["pitch"]:+.1f}° | '
                    f'最大跟踪误差 {tracking.max():.1f}° (各腿 {leg_errors}) | '
                    f'实测力矩 max {torque_abs.max():.1f} Nm (各腿 {leg_torques}) | 实测角 {angles}°')
            else:
                angles = np.round(np.rad2deg(state.position), 1).tolist()
                imu_text = (f'IMU 横滚/俯仰/偏航 {imu_roll:+.1f}/{imu_pitch:+.1f}/{imu_yaw:+.1f}° | '
                            if imu is not None else '')
                out(f'  [行走 {now - walk_began:4.1f}s] {_describe_command(command_state)} | '
                    f'{imu_text}最高温 {max_temp:.0f}°C | 最大跟踪误差 {tracking.max():.1f}° '
                    f'(各腿 {leg_errors}) | 实测力矩 max {torque_abs.max():.1f} Nm '
                    f'(各腿 {leg_torques}) | 实测角 {angles}°')
        next_tick = _tick(next_tick)

    if ros is not None:
        ros.report_ready(False)
    state = land_phase(backend, actor, args.robot_cfg, cfg, args, keys, command_state,
                       history, last_action, state, out, imu)
    out('阶段 3/3：已趴回地面。')
    return 'landed'


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='四足 12 电机：外八趴地取零 → 1.0 s 收拢 + 2.0 s 蹬地起立 → '
                    '假水平 IMU 慢走 → 两段式软着陆趴回')
    parser.add_argument('--start-pose', choices=tuple(START_POSES), default='prone',
                        help='prone=躯干落地四腿自然外八（默认 [-0.45,-1.15,-2.68]）；'
                             'stool_*=凳上四腿竖直垂下')
    parser.add_argument('--prone-hip-rad', type=float, default=PRONE_HIP_RAD,
                        help=f'prone 起始与着陆的髋外八角 [rad]，默认 {PRONE_HIP_RAD:g}(-26°)')
    parser.add_argument('--policy-mode', choices=tuple(PROFILES), default='270',
                        help='270=policy_fl_270.pt（3 维命令）；276=policy_1.pt/.onnx（4 维命令）')
    parser.add_argument('--policy-path', type=Path, help='覆盖默认策略文件（.pt 或 .onnx）')
    parser.add_argument('--policy-backend', choices=('auto', 'torchscript', 'onnx'), default='auto')
    parser.add_argument('--kp', type=float, default=60.0, help='行走关节端比例增益（默认 60.0，训练值）')
    parser.add_argument('--kd', type=float, default=1.5, help='行走关节端阻尼增益（默认 1.5）')
    parser.add_argument('--auto-walk', type=float, default=None,
                        help='自动前进速度 [m/s]（如 0.55）；省略则纯键盘控制')
    parser.add_argument('--auto-land-after', type=float, default=None,
                        help='自动行走开始 N 秒后自动软着陆（无人值守/模拟预演用）')
    parser.add_argument('--imu-device', default=None,
                        help='真 IMU 串口（Yesense YIS30/YIS130），不传则用假水平兼容模式')
    parser.add_argument('--imu-baud', type=int, default=None,
                        help='IMU 波特率；默认自动探测 460800/921600/115200')
    parser.add_argument('--imu-mode', choices=('full', 'quat', 'rate'), default='full',
                        help='IMU 通道调试：full=姿态+角速度；quat=只用姿态；rate=只用角速度')
    parser.add_argument('--imu-angvel-sign', type=float, choices=(1.0, -1.0), default=1.0,
                        help='角速度符号（-1 用于验证 IMU 角速度反号问题）')
    parser.add_argument('--imu-mount-quat', type=float, nargs=4,
                        default=list(IMU_IDENTITY_MOUNT), metavar=('W', 'X', 'Y', 'Z'),
                        help='IMU sensor→body 安装四元数 wxyz，默认 identity')
    parser.add_argument('--sim', action='store_true',
                        help='用 MuJoCo 预演同一套流程（不驱动真机，只支持 prone 起始）')
    parser.add_argument('--sim-viewer', action='store_true',
                        help='MuJoCo 预演时打开可视化窗口（需 DISPLAY，配合 --sim）')
    parser.add_argument('--check-mapping', action='store_true',
                        help='只用 BRAKE 查询四路电机并打印本次 12 轴映射，然后退出')
    parser.add_argument('--allow-real-hardware', action='store_true', help='确认驱动真实电机')
    parser.add_argument('--ros', action='store_true', help='由 /cmd_vel 控制速度')
    parser.add_argument('--params-file', type=Path, help='叠加 ROS 模式的机器人参数')
    parser.add_argument('--check-only', action='store_true', help='验证配置和策略推理，不访问设备')
    return parser


def validate_args(parser: argparse.ArgumentParser, args) -> None:
    if not (5.0 <= args.kp <= 100.0 and 0.2 <= args.kd <= 4.0):
        parser.error('--kp 须在 [5, 100]，--kd 须在 [0.2, 4.0]')
    if args.auto_walk is not None and not (0.0 < args.auto_walk <= MAX_FORWARD_SPEED):
        parser.error(f'--auto-walk 须在 (0, {MAX_FORWARD_SPEED:g}] m/s')
    if args.auto_land_after is not None and args.auto_land_after <= 0:
        parser.error('--auto-land-after 须为正数')
    if args.auto_land_after is not None and args.auto_walk is None:
        parser.error('--auto-land-after 需要同时给 --auto-walk')
    if not (-0.8378 <= args.prone_hip_rad <= 0.8378):
        parser.error('--prone-hip-rad 须在髋关节机械限位 [-0.8378, 0.8378] 内')
    if args.imu_device and args.sim:
        parser.error('--imu-device 只能用于真机模式（--sim 用仿真 IMU）')
    if args.imu_baud is not None and args.imu_baud <= 0:
        parser.error('--imu-baud 须为正数')
    if args.sim and args.start_pose != 'prone':
        parser.error('--sim 预演只支持 prone 起始姿态（MuJoCo 场地没有凳子）')
    if args.check_mapping and (args.sim or args.auto_walk is not None):
        parser.error('--check-mapping 是独立的真机自检模式')
    if args.sim_viewer and not args.sim:
        parser.error('--sim-viewer 需要同时加 --sim')
    if args.ros and (args.auto_walk is not None or args.check_mapping):
        parser.error('--ros 与 --auto-walk、--check-mapping 互斥')
    if args.ros and not (args.sim or args.check_only or args.imu_device):
        parser.error('ROS 真机模式需要 --imu-device')
    if not (args.sim or args.check_only or args.allow_real_hardware):
        parser.error('真机运行须显式传入 --allow-real-hardware（或加 --sim 做离线预演）')


def _main_impl(argv: list[str] | None = None) -> int:
    global _VIEWER_USED
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    _VIEWER_USED = bool(args.sim and args.sim_viewer)
    install_stop_handlers()

    try:
        constants = yaml.safe_load(CONSTANTS_PATH.read_text(encoding='utf-8'))
        ros_config = _ros_config(args) if args.ros else None
        if args.check_only:
            robot_cfg, actor = load_actor(args)
            load_motor_config(constants, args.kp, args.kd)
            print(f'检查通过：{actor.backend_name}，{robot_cfg.num_obs} 维观测，'
                  f'{robot_cfg.num_actions} 维动作。', flush=True)
            return 0
        ros_context = closing(ros_config()) if ros_config is not None else nullcontext()
        with ros_context as ros:
            if ros is not None:
                ros.report_ready(False)
            if args.sim:
                return _run_controller(args, constants, ros)
            with mapper.motor_session():
                constants = mapper.scan_calibrated_mapping(constants)
                if args.check_mapping or _STOP_FLAG:
                    return 0
                return _run_controller(args, constants, ros)
    except (ImportError, OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f'Primuus 启动失败：{exc}', file=sys.stderr, flush=True)
        return 1


def _ros_config(args):
    from robot_params import ROBOT_PARAMS, script_params
    from rl_controller.input.ros_command import RosVelocityInput

    params_file = args.params_file or ROBOT_PARAMS
    params = script_params('primuus_ros', params_file)
    gate = script_params('nav_cmd_gate', params_file)
    args.ros_speed_limits = tuple(float(gate[name]) for name in (
        'max_forward_speed', 'max_reverse_speed', 'max_lateral_speed', 'max_angular_speed',
    ))
    if not all(math.isfinite(v) and v >= 0 for v in args.ros_speed_limits):
        raise ValueError('nav_cmd_gate 的速度上限须为非负有限值')
    command_timeout, ready_hz = float(params['command_timeout']), float(params['ready_hz'])
    if not all(math.isfinite(v) and v > 0 for v in (command_timeout, ready_hz)):
        raise ValueError('primuus_ros 的 command_timeout、ready_hz 须为正有限值')
    return partial(RosVelocityInput, '/cmd_vel', '/rl/ready', command_timeout, ready_hz)


def _brake_and_close(backend) -> None:
    errors = []
    try:
        backend.safe_stop()
    except Exception as exc:
        errors.append(f'BRAKE: {exc}')
    try:
        backend.close()
    except Exception as exc:
        errors.append(f'关串口: {exc}')
    if errors:
        raise RuntimeError('BRAKE/关串口未确认（' + '；'.join(errors) +
                           '）。请现场立即切断电机电源，检查供电与总线后再继续！')


def _run_controller(args, constants, ros=None) -> int:
    print('正在加载策略与启动配置...', flush=True)
    robot_cfg, actor = load_actor(args)
    args.robot_cfg = robot_cfg
    raw_cfg = load_motor_config(constants, args.kp, args.kd)
    imu = None
    start_pose = start_pose_vector(args.start_pose, args.prone_hip_rad)
    print(f'模式：{args.policy_mode} 维策略（obs={robot_cfg.num_obs}，'
          f'命令={"vx/vy/yaw/height" if robot_cfg.height_command is not None else "vx/vy/yaw"}），'
          f'4 路总线 / 12 轴，200 Hz I/O，50 Hz 策略，kp={args.kp:g} kd={args.kd:g}', flush=True)
    print(f'启动姿态：{args.start_pose} = {np.round(np.rad2deg(start_pose[:3]), 1).tolist()}° ×4，'
          f'零力矩就地取零；保护：merror / 温度≥{MAX_TEMPERATURE_C:g}°C / NaN / '
          f'|角速度|>{MAX_JOINT_VELOCITY_RAD_S:g} rad/s / 连续丢包>{MAX_CONSECUTIVE_FRAME_ERRORS}', flush=True)

    sim_backend = None
    backend = None
    status = 0
    motor_ready = False
    outcome = None
    try:
        if args.imu_device and not args.sim:
            imu = ImuReader(args.imu_device, args.imu_baud, args.imu_mount_quat)
            imu.open()
            print(f'真 IMU：{args.imu_device} 波特率 {imu.baud} '
                  f'mount={np.round(imu.mount_quat, 4).tolist()}，倾覆保护 ±{IMU_TILT_LIMIT_DEG:g}° / '
                  f'超时 {IMU_MAX_AGE_S * 1000:.0f} ms', flush=True)
        if args.sim:
            sim_backend = MujocoMotorBackend(
                raw_cfg, robot_cfg.xml_path, start_pose,
                simulation_dt=robot_cfg.simulation_dt,
                torque_speed=robot_cfg.motor_torque_speed,
                viewer=args.sim_viewer)
            backend = sim_backend
            print(f'MuJoCo 预演：{robot_cfg.xml_path}', flush=True)
            backend.open()
            motor_ready = True
            state = backend.cycle(motor_command(start_pose, 0.0, 0.0, time.monotonic()))
            check_health(state, raw_cfg)
            offsets = compute_zero_offsets(start_pose, state.position)
            motor_cfg = apply_zero_offsets(raw_cfg, offsets)
            backend.configure(motor_cfg)
        else:
            probe = UnitreeM8010Backend(raw_cfg)
            try:
                probe.open()
                state = probe.cycle(motor_command(start_pose, 0.0, 0.0, time.monotonic()))
                check_health(state, raw_cfg)
                if np.any(np.abs(state.velocity) > 0.5):
                    raise RuntimeError('零力矩取零时仍有明显运动，请把机身放稳后再启动')
                offsets = compute_zero_offsets(start_pose, state.position)
            finally:
                _brake_and_close(probe)
            motor_cfg = apply_zero_offsets(raw_cfg, offsets)
            backend = UnitreeM8010Backend(motor_cfg)
            backend.open()
            motor_ready = True
            state = backend.cycle(motor_command(start_pose, 0.0, 0.0, time.monotonic()))
            check_health(state, motor_cfg)
        print('本次上电零偏（度，12 轴）：' + str(np.round(np.rad2deg(offsets), 2).tolist()), flush=True)
        print('当前实测角（度，12 轴）：' + str(np.round(np.rad2deg(state.position), 2).tolist()), flush=True)

        with TerminalKeys() as keys:
            result = run_sequence(backend, actor, motor_cfg, args, keys, imu=imu, ros=ros)
        outcome = f'流程结束（{result}）。'
    except (StopRequested, KeyboardInterrupt):
        outcome = '收到急停指令。'
    except Exception as exc:
        outcome = f'异常保护停机：{exc}'
        status = 1
    finally:
        brake_error = None
        if backend is not None:
            try:
                _brake_and_close(backend)
            except RuntimeError as exc:
                brake_error = exc
                status = 1
        if outcome:
            print(outcome, file=sys.stderr if status else sys.stdout, flush=True)
        if brake_error is not None:
            print(f'警告：{brake_error}', file=sys.stderr, flush=True)
        elif motor_ready:
            print('MuJoCo 仿真已停止。' if args.sim else '电机已安全 BRAKE 泄力，串口已关闭。', flush=True)
        if imu is not None:
            try:
                imu.close()
            except Exception as exc:
                print(f'关闭 IMU 失败：{exc}', file=sys.stderr, flush=True)
                status = 1
    return status


def main(argv: list[str] | None = None) -> int:
    code = _main_impl(argv)
    if _VIEWER_USED:
        # 本机 MuJoCo/GLFW 在解释器收尾时会段错误；窗口与串口已关闭，直接退出。
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
