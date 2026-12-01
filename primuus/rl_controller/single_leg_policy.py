"""Run the supplied Primuus walking actor on one suspended FL leg."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

from . import single_leg_pose as leg
from .calibrate_primuus import readings_lock
from .core.primuus_leg_policy import PrimuusLegPolicy
from .primuus_quick_zero import CONSTANTS
from .real.primuus_leg_evidence import load_fl_bench_record


ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / 'config/primuus_fl_policy_270.yaml'
TRACE = ROOT / 'models/primuus/fl_walk_270.npz'
TRACE_SHA = 'b9e933c7e07144c3b79c5ba74c9587f22b405a5178796b5f2cd4dc26097e0310'
# 100 Hz 下每周期允许的目标角增量，即正常摆腿速度 8 rad/s。
TARGET_STEP = .08
# 下发目标角距机械限位的硬裁剪余量。
TARGET_MARGIN = .03
# 站姿过渡时长：位置走 smoothstep，增益线性从 0 升到关节端值。
RAMP_SECONDS = 1.0
# 关节速度保护上限；正常 RL 步态远低于此值。
SPEED_LIMIT = 12.0
# 本次上电允许把实测姿势对齐到确认姿势的最大偏差。
ALIGN_LIMIT = .15
# 一次回车或 F 即启动连续踏步；空格、I、Ctrl+C 立即 BRAKE。
START_KEYS = (b'\r', b'\n', b'f')


def parse_reference(value):
    fields = value.strip().lower().split()
    if fields == ['z']:
        return np.array([0., 0., -.8378])
    unit = fields.pop(0) if fields and fields[0] in ('deg', 'rad') else 'rad'
    angles = np.array([float(x) for x in fields])
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError('需要当前已知的三个 URDF 角，按髋、大腿、膝排列')
    return np.deg2rad(angles) if unit == 'deg' else angles


def physical_reference():
    print('腿架空、供电连续。在行程内任选能辨认角度的姿势，膝可以弯着。\n'
          '输入 deg 后跟实物已知的髋、大腿、膝三个 URDF 角（度，空格分隔）；'
          '直接输入三个数仍按 rad 解释。参考核对后，三轴都可以换到其他启动姿势。', flush=True)
    return parse_reference(input('当前已知参考角 > '))


def free_port(config):
    device = config.buses[0].device
    if not Path(device).is_char_device():
        raise OSError(f'左前腿串口不可用 {device}')
    if subprocess.run(['fuser', device], capture_output=True).returncode != 1:
        raise OSError(f'左前腿串口被占用或占用状态不明 {device}')


def read_continuous(backend, config, temperature, previous):
    state = leg.zero_read(backend, config, temperature)
    elapsed = state.timestamp - previous.timestamp
    if not 0 < elapsed <= config.state_timeout_s:
        raise ValueError('零增益反馈中断，本次参考失效')
    for i, joint in enumerate(config.joints):
        # A power-up rotor turn must never count as passive repositioning.
        max_change = min(.25 * (2 * np.pi) / joint.total_gear_ratio, .02 + SPEED_LIMIT * elapsed)
        if abs(state.position[i] - previous.position[i]) > max_change:
            raise ValueError(f'{joint.joint_name} 反馈跳变，本次参考失效')
    return state


def check_motion(state, config, temperature, now):
    leg.check_feedback(state, config, temperature, now)
    if not np.isfinite(state.position).all() or not np.isfinite(state.velocity).all():
        raise ValueError('关节反馈出现非有限值')
    i = int(np.argmax(np.abs(state.velocity)))
    if abs(state.velocity[i]) > SPEED_LIMIT:
        raise ValueError(f'{config.joints[i].joint_name} 速度 {state.velocity[i]:+.3f} rad/s 超限')


def target_bounds(config):
    lower = np.array([j.position_min_rad for j in config.joints]) + TARGET_MARGIN
    upper = np.array([j.position_max_rad for j in config.joints]) - TARGET_MARGIN
    return lower, upper


def clamp_target(target, lower, upper):
    return np.clip(np.asarray(target, dtype=float), lower, upper)


def wait_for_start(wait, backend, config, temperature, state):
    """Keep zero gains until Enter or F is pressed once in this terminal."""
    while True:
        typed = wait(leg.PERIOD)
        state = read_continuous(backend, config, temperature, state)
        if any(key in typed.lower() for key in START_KEYS):
            return state


def ramp_to_home(backend, config, temperature, initial, wait):
    """Blend from the live pose to the default stance with soft, rising gains."""
    lower, upper = target_bounds(config)
    start = clamp_target(initial.position, lower, upper)
    target = start.copy()
    state = initial
    begin = deadline = time.monotonic()
    while True:
        wait(0.)
        now = time.monotonic()
        check_motion(state, config, temperature, now)
        phase = min(1., (now - begin) / RAMP_SECONDS)
        smooth = phase * phase * (3. - 2. * phase)
        desired = start + smooth * (leg.HOME - start)
        target = clamp_target(target + np.clip(desired - target, -TARGET_STEP, TARGET_STEP),
                              lower, upper)
        state = backend.cycle(leg.command(target, phase, now))
        check_motion(state, config, temperature, time.monotonic())
        if phase >= 1. and np.allclose(target, leg.HOME, atol=1e-6):
            return state, target
        deadline += leg.PERIOD
        if deadline < now:
            # Re-anchor after a late cycle instead of treating jitter as a fault.
            deadline = now + .8 * leg.PERIOD
        wait(max(0., deadline - time.monotonic()))


def walk(actor, backend, config, temperature, initial, wait, result):
    lower, upper = target_bounds(config)
    target = clamp_target(initial.position, lower, upper)
    desired = target.copy()
    state = initial
    actor.reset()
    measured_min, measured_max = state.position.copy(), state.position.copy()
    cycles = 0
    deadline = time.monotonic()
    try:
        while True:
            wait(0.)
            now = time.monotonic()
            check_motion(state, config, temperature, now)
            if cycles % 2 == 0:
                previous = ((target - actor.cfg.default_angles[:3]) / actor.cfg.action_scale
                            if cycles else np.zeros(3))
                out = actor.step(state.position, state.velocity, previous_action=previous)
                if not np.isfinite(out.target_rad).all():
                    raise ValueError('策略输出非有限目标角')
                desired = out.target_rad
            # action_scale=0.25 的策略靠位置误差出力矩：只限速，不再限制跟踪误差。
            target = clamp_target(target + np.clip(desired - target, -TARGET_STEP, TARGET_STEP),
                                  lower, upper)
            send_at = time.monotonic()
            state = backend.cycle(leg.command(target, 1., send_at))
            check_motion(state, config, temperature, time.monotonic())
            measured_min = np.minimum(measured_min, state.position)
            measured_max = np.maximum(measured_max, state.position)
            cycles += 1
            deadline += leg.PERIOD
            if deadline < send_at:
                # Never send an immediate catch-up burst after an overrun.
                deadline = send_at + .8 * leg.PERIOD
            wait(max(0., deadline - time.monotonic()))
    finally:
        # Output may block. Let the enclosing context brake and close first.
        result.update(cycles=cycles, span=np.rad2deg(measured_max - measured_min))


def read_start_pose(backend, config, temperature, reference):
    state = backend.cycle(leg.command(leg.ZERO, 0., time.monotonic()))
    angles = ', '.join(f'{x:+.2f}' for x in np.rad2deg(state.position))
    speeds = ', '.join(f'{x:+.1f}' for x in np.rad2deg(state.velocity))
    snapshot = f'髋、大腿、膝角度 [{angles}]°，角速度 [{speeds}]°/s'
    try:
        leg.check_feedback(state, config, temperature, time.monotonic())
        leg.check_leg_reference(config, state, reference)
    except ValueError as exc:
        raise ValueError(f'零增益反馈：{snapshot}。{exc}') from exc
    return state, snapshot


def read_unbounded_start_pose(backend, config, temperature):
    """Read the confirmed pose before applying this run's endpoint alignment.

    Fault, timeout, temperature, motion and NaN checks stay active; the joint
    envelope is rechecked with the ±0.15 rad mechanical elasticity margin.
    """
    state = backend.cycle(leg.command(leg.ZERO, 0., time.monotonic()))
    check_motion(state, config, temperature, time.monotonic())
    if np.any(np.abs(state.velocity) > .20):
        raise ValueError(f'关节仍在运动，速度 {np.rad2deg(state.velocity).round(1).tolist()}°/s')
    return state


def align_confirmed_pose(config, state, reference):
    """Treat the operator-confirmed live pose as hip neutral / thigh vertical / knee extended.

    The shift is per power cycle only: the calibration file is never rewritten,
    and the mechanical target envelope plus all hardware protections stay active.
    """
    delta = np.asarray(reference, dtype=float) - state.position
    if not np.isfinite(delta).all() or np.any(np.abs(delta) > ALIGN_LIMIT):
        raise ValueError(f'实测姿势与确认姿势相差 {np.rad2deg(delta).round(2).tolist()}°，'
                         f'超过本次允许的 {np.rad2deg(ALIGN_LIMIT):.1f}° 校准修正')
    joints = [replace(joint, zero_offset_rad=float(joint.zero_offset_rad + shift))
              for joint, shift in zip(config.joints, delta)]
    return replace(config, joints=tuple(joints)), delta


def deploy(actor, confirmed_pose=None):
    record = load_fl_bench_record(CONSTANTS.parent)
    config = leg.motor_config(record, 'FL', Path(record['bus']['device']))
    temperature = record['max_motor_temperature_c']
    reference = (parse_reference('Z') if confirmed_pose == 'neutral-vertical-extended'
                 else physical_reference())
    for angle, joint in zip(reference, config.joints):
        if not joint.position_min_rad <= angle <= joint.position_max_rad:
            raise ValueError(f'{joint.joint_name} 的参考角不在机械范围内')
    with readings_lock(CONSTANTS), ExitStack() as stack:
        free_port(config)
        backend = leg.UnitreeM8010Backend(config)
        wait = stack.enter_context(leg.operator_stop_keys(sys.stdin))
        result = {}
        connected = False
        try:
            with leg.opened(backend):
                connected = True
                raw = read_unbounded_start_pose(backend, config, temperature)
                if confirmed_pose == 'neutral-vertical-extended':
                    config, delta = align_confirmed_pose(config, raw, reference)
                    shifts = ', '.join(f'{x:+.2f}' for x in np.rad2deg(delta))
                    print(f'已把当前实测姿势作为本次零偏对齐到 [0.00, 0.00, -0.8378]，'
                          f'髋、大腿、膝修正 [{shifts}]°。标定文件不变，硬限位和故障保护保留。',
                          flush=True)
                backend.safe_stop()
            # The feedback conversion uses the updated endpoint offset, so a
            # new backend session is required before any active command.
            backend = leg.UnitreeM8010Backend(config)
            with leg.opened(backend):
                state, snapshot = read_start_pose(backend, config, temperature, reference)
                print(f'参考已确认。{snapshot}。当前为零增益。\n'
                      '腿架空、手和工具移开后，按一次回车或 F 从当前姿势用 1.0 s 软增益'
                      '过渡到站姿并进入连续踏步。\n'
                      '踏步期间 Space / I / Ctrl+C 任意一个都会立即触发 BRAKE 停机。', flush=True)
                state = wait_for_start(wait, backend, config, temperature, state)
                print('已收到启动命令，开始 1.0 s 软增益过渡。', flush=True)
                state, _ = ramp_to_home(backend, config, temperature, state, wait)
                print(f'已进入默认站姿，开始策略连续步态：KP={leg.KP:g} KD={leg.KD:g}，'
                      f'每周期目标步长上限 {TARGET_STEP:g} rad，速度保护 {SPEED_LIMIT:g} rad/s。',
                      flush=True)
                walk(actor, backend, config, temperature, state, wait, result)
        finally:
            if backend.is_open or not backend.safe_stopped:
                print('驱动 BRAKE 状态未确认，请现场切断电机电源。', flush=True)
            elif connected:
                print('驱动已报告 BRAKE，串口已关闭。', flush=True)
            if result:
                print(f"共 {result['cycles']} 个电机周期，髋、大腿、膝实测峰峰值（度）"
                      f"{result['span'].round(2).tolist()}。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-real-hardware', action='store_true')
    parser.add_argument('--allow-benchtop-no-imu', action='store_true')
    parser.add_argument('--confirmed-pose', choices=['neutral-vertical-extended'],
                        help='Use the operator-confirmed hip neutral, thigh vertical and knee extension for this run.')
    args = parser.parse_args()
    profile = yaml.safe_load(PROFILE.read_text(encoding='utf-8'))
    if not (args.allow_real_hardware and args.allow_benchtop_no_imu
            and profile.get('imu', {}).get('backend') == 'benchtop_fixed'):
        parser.error('需要架空模式配置及两个实机许可参数')
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error('需要本机交互终端')
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, leg._interrupt)
    try:
        actor = PrimuusLegPolicy.from_files(ROOT / profile['policy_path'], PROFILE, TRACE,
                                            trajectory_sha256=TRACE_SHA)
        # Warm the TorchScript executor before any serial session / deadline.
        for _ in range(8):
            actor.step(leg.HOME, leg.ZERO)
        actor.reset()
        print('已加载微信 policy.pt，左前腿三轴闭环，另外九轴采用仿真观测。', flush=True)
        deploy(actor, args.confirmed_pose)
    except (leg.OperatorStop, KeyboardInterrupt):
        print('已停止。', flush=True)
        return 130
    except (OSError, EOFError, RuntimeError, ValueError) as exc:
        print(f'已退出。{exc}', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
