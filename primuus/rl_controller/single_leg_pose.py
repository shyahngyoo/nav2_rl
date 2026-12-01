"""Bounded three-motor pose check for one supported, calibrated Primuus leg."""

import argparse
import os
import select
import termios
from contextlib import contextmanager
from pathlib import Path
import signal
import sys
import time

import numpy as np

from . import calibrate_primuus
from .real.config import MotorBusConfig, MotorJointConfig, RealMotorConfig
from .real.hardware.motor_session import motor_session
from .real.hardware.unitree_m8010 import UnitreeM8010Backend
from .real.types import JointCommand

HOME = np.array([0., -.75, -1.5])
KP, KD = 45., 1.5
PERIOD, TIMEOUT = .01, .05
MAX_STEP, MAX_RATE = .08, 12.0  # joint rad per update and rad/s
MAX_LAG, FINAL_TOLERANCE = .20, .10
HOLD_SECONDS = .6
# 实测反馈距机械限位的弹性余量：贴限位静止时不应因几度超差直接抛错。
FEEDBACK_MARGIN = .15
ZERO = np.zeros(3)


def motor_config(record, leg, device):
    if record['leg'] != leg or record['bus']['device'] != str(device):
        raise ValueError('所选腿或串口路径与实测标定不符')
    names = [f'{leg}_{part}_joint' for part in ('hip', 'thigh', 'calf')]
    if [j['joint_name'] for j in record['joints']] != names:
        raise ValueError('需要所选腿按髋、大腿、小腿排列的三个已标定电机')
    joints = []
    for index, data in enumerate(record['joints']):
        if not np.isclose(data['default_angle_rad'], HOME[index], atol=1e-7, rtol=0):
            raise ValueError('标定文件的参考站姿与目标站姿不一致')
        joints.append(MotorJointConfig(
            joint_name=data['joint_name'], bus=leg, motor_id=data['motor_id'],
            direction=data['direction'], gear_ratio=data['gear_ratio'],
            external_gear_ratio=data['external_gear_ratio'], zero_offset_rad=data['zero_offset_rad'],
            position_limits_rad=np.asarray(data['position_limits_rad']),
            max_target_step_rad=MAX_STEP, kp=KP, kd=KD,
        ))
    # 允许偶发单帧串口毛刺：连续 5 次坏帧才判失联；串口超时仍是 TIMEOUT。
    return RealMotorConfig('unitree_m8010', (MotorBusConfig(leg, str(device), record['bus']['baud_rate']),),
                           tuple(joints), 1 / PERIOD, TIMEOUT, max_frame_retries=1, max_consecutive_errors=5)


def command(position, gain_fraction, now, *, kp=KP, kd=KD):
    return JointCommand(position, ZERO, np.full(3, kp * gain_fraction),
                        np.full(3, kd * gain_fraction), ZERO, now)


def check_feedback(state, config, max_temperature, now):
    if not 0 <= now - state.timestamp <= config.state_timeout_s:
        raise ValueError('电机反馈已超时')
    for i, joint in enumerate(config.joints):
        if state.error[i] or state.temperature[i] >= max_temperature:
            raise ValueError(f'{joint.joint_name} merror={state.error[i]}，温度 {state.temperature[i]:.1f} °C')
        # 只在实测反馈上放宽：下发目标角仍由调用方按 position ± .03 硬裁剪。
        if not (joint.position_min_rad - FEEDBACK_MARGIN
                <= state.position[i] <= joint.position_max_rad + FEEDBACK_MARGIN):
            raise ValueError(f'{joint.joint_name} 实测 {state.position[i]:.4f} rad 超出标定限位'
                             f'（含 {FEEDBACK_MARGIN:g} rad 弹性余量）')


@contextmanager
def opened(backend):
    try:
        backend.open()
        yield
    finally:
        try:
            backend.safe_stop()
        finally:
            backend.close()


def zero_read(backend, config, max_temperature):
    state = backend.cycle(command(ZERO, 0., time.monotonic()))
    check_feedback(state, config, max_temperature, time.monotonic())
    return state


def prompt_leg_reference(config):
    print('本次上电后，请把本腿摆到三个可独立确认的关节角，用夹具、机械基准或量角器确定 URDF 角。'
          '逐项输入实际角度（rad），保持姿态并撤手，确保运动范围内无夹具阻挡。'
          '若更换了电机、传动或 ID 对应关系，请先重新标定。')
    angles = []
    for joint in config.joints:
        value = input(f'{joint.joint_name} 的独立物理参考角（rad）：').strip()
        if not value:
            raise ValueError('缺少现场物理参考角')
        angle = float(value)
        if not np.isfinite(angle) or not joint.position_min_rad <= angle <= joint.position_max_rad:
            raise ValueError(f'{joint.joint_name} 的物理参考角须在标定限位内')
        angles.append(angle)
    return np.array(angles)


def check_leg_reference(config, state, reference):
    for index, joint in enumerate(config.joints):
        # Absolute joint coordinates: wrapping the error here could hide a turn
        # lost on power-up. Keep tolerance below half a rotor turn at any ratio.
        tolerance = min(.05, .25 * (2 * np.pi) / joint.total_gear_ratio)
        actual = state.position[index]
        error = float(actual) - reference[index]
        if not np.isfinite(error) or abs(error) > tolerance:
            raise ValueError(f'{joint.joint_name} 物理参考 {reference[index]:.4f} rad，'
                             f'编码器换算 {actual:.4f} rad，误差 {error:+.4f} rad，'
                             f'超出容差 {tolerance:.4f} rad。请核对参考角、接线和本次上电零位。')
        if not np.isfinite(state.velocity[index]) or abs(state.velocity[index]) > .20:
            raise ValueError(f'{joint.joint_name} 核验时仍在运动，请停稳后重试')


class OperatorStop(Exception):
    pass


@contextmanager
def operator_stop_keys(stream):
    """Check I/i between I/O cycles, while preserving the terminal's SIGINT handling."""
    fd = stream.fileno()
    saved = termios.tcgetattr(fd)
    settings = termios.tcgetattr(fd)
    settings[3] &= ~(termios.ICANON | termios.ECHO)
    settings[6][termios.VMIN] = 1
    settings[6][termios.VTIME] = 0

    def wait(timeout):
        if select.select([fd], [], [], timeout)[0]:
            keys = os.read(fd, 256)
            if not keys:
                raise EOFError('现场终端已断开')
            lowered = keys.lower()
            if b'i' in lowered or b' ' in keys:
                raise OperatorStop('收到 I 键或空格停机请求')
            return keys
        return b''

    try:
        termios.tcsetattr(fd, termios.TCSANOW, settings)
        yield wait
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def move_to_pose(backend, config, max_temperature, initial, wait):
    start_pose = initial.position
    target = start_pose.copy()
    # Peak speed of smoothstep is 1.5 times its mean.
    ramp = max(2., 1.5 * float(np.max(np.abs(HOME - start_pose))) / MAX_RATE)
    start_time = time.monotonic()
    state = initial
    while True:
        wait(0.)
        now = time.monotonic()
        check_feedback(state, config, max_temperature, now)
        elapsed = now - start_time
        if elapsed > ramp + HOLD_SECONDS + TIMEOUT:
            raise ValueError('超过姿态试验时限')
        phase = min(1., elapsed / ramp)
        smooth = phase ** 2 * (3 - 2 * phase)
        desired = start_pose + smooth * (HOME - start_pose)
        target = target + np.clip(desired - target, -MAX_STEP, MAX_STEP)
        gain_fraction = min(1., elapsed / .75)
        state = backend.cycle(command(target, gain_fraction, now))
        check_feedback(state, config, max_temperature, time.monotonic())
        if np.any(np.abs(target - state.position) > MAX_LAG):
            raise ValueError('实际角与目标角偏差超过 0.20 rad')
        if elapsed >= ramp + HOLD_SECONDS:
            if np.any(np.abs(HOME - state.position) > FINAL_TOLERANCE) or np.any(np.abs(state.velocity) > .20):
                raise ValueError('结束时未达到站姿角度或关节仍在运动')
            return state
        wait(max(0., PERIOD - (time.monotonic() - now)))


@motor_session()
def run(record, leg, device, move):
    config = motor_config(record, leg, device)
    max_temp = record['max_motor_temperature_c']
    backend = UnitreeM8010Backend(config)
    print(f'单腿 {leg}，端口 {device}，温度上限 {max_temp:g} °C', flush=True)
    # Obtain physical references before disclosing the encoder-derived positions.
    # This confirmation is scoped to this invocation and never persisted.
    reference = prompt_leg_reference(config) if move else None
    with opened(backend):
        preflight = zero_read(backend, config, max_temp)
        if move:
            check_leg_reference(config, preflight, reference)
        for i, joint in enumerate(config.joints):
            print(f'{joint.joint_name} ID {joint.motor_id}  角度 {preflight.position[i]:.4f} rad  '
                  f'速度 {preflight.velocity[i]:.3f} rad/s  温度 {preflight.temperature[i]:.1f} °C  '
                  f'merror {preflight.error[i]}', flush=True)
    print('零增益读回完成，三轴反馈均报告 BRAKE，串口已关闭。请现场核对机械状态。', flush=True)
    if not move:
        return
    phrase = f'确认 {leg} 软站姿'
    print(f'目标角 {HOME.tolist()} rad。请核对所示三轴实物、读数、固定支架、急停和运动空间。')
    if input(f'准备发力后输入「{phrase}」（Ctrl+C 中止）：').strip() != phrase:
        raise ValueError('未确认发力')
    print('发力期间按 I 或 Ctrl+C 停机。', flush=True)
    with operator_stop_keys(sys.stdin) as wait, opened(backend):
        wait(0.)
        current = zero_read(backend, config, max_temp)
        if np.any(np.abs(current.position - preflight.position) > .05) or np.any(np.abs(current.velocity) > .20):
            raise ValueError('确认后检测到关节运动或姿态变化，请重新预检')
        # Repeat after reopening. The same backend session supplies the first
        # active command, with no saved permission or intervening user prompt.
        check_leg_reference(config, current, reference)
        final = move_to_pose(backend, config, max_temp, current, wait)
    print(f'姿态试验结束。末帧角度 {final.position.round(4)} rad，三轴反馈均报告 BRAKE，串口已关闭。请现场核对机械状态。')


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--leg', choices=calibrate_primuus.LEGS, required=True)
    parser.add_argument('--device', type=Path, required=True)
    parser.add_argument('--allow-real-hardware', action='store_true')
    parser.add_argument('--move-to-pose', action='store_true',
                        help='After zero-gain preflight, ask for local confirmation before a bounded pose check.')
    args = parser.parse_args(argv)
    if not args.allow_real_hardware:
        parser.error('串口操作须明确传入 --allow-real-hardware')
    if args.move_to_pose and not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error('发力确认需要本机交互终端')
    old_handler = signal.signal(signal.SIGTERM, _interrupt)
    try:
        record = calibrate_primuus.load_leg_calibration(args.calibration, args.leg)
        if not (args.device.resolve().is_relative_to('/dev') and args.device.is_char_device()):
            raise ValueError('指定串口当前不是可用的字符设备')
        run(record, args.leg, args.device, args.move_to_pose)
    except OperatorStop as exc:
        print(str(exc), file=sys.stderr)
        return 130
    except KeyboardInterrupt:
        print('已中断单腿试验。', file=sys.stderr)
        return 130
    except (OSError, EOFError, KeyError, ValueError, RuntimeError) as exc:
        print(f'单腿试验停止：{exc}', file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
