"""按物理标定的 ID 组合发现四腿，或在零力矩下提示手拨指定轴。

已有完整标定时默认用 BRAKE 单播核对映射。显式重标使用零增益 FOC，
按物理正方向手拨后，用转子位移符号记录方向。
"""
from __future__ import annotations

import argparse
from collections import deque
import statistics
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_controller.real.hardware.motor_session import acquire_motor_ports, motor_session, release_motor_ports
from rl_controller.real.hardware.unitree_m8010 import _load_unitree_sdk


ROOT = Path(__file__).resolve().parents[1]
CONSTANTS_PATH = ROOT / 'config/real/primuus_hardware_constants.yaml'
DEVICE_PATTERN = '/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTC2XCKY-{channel}-port0'
CHANNELS = ('if00', 'if01', 'if02', 'if03')
LEGS = ('FL', 'FR', 'RL', 'RR')
UNBOUND_LEGS = ('FR', 'RL', 'RR')
AXES = ('hip', 'thigh', 'calf')
BAUD = 4_000_000
POLL_TIMEOUT_US = 20_000
DEFAULT_MOTION_THRESHOLD_RAD = 0.35
MAX_TEMPERATURE_C = 55.0
MONITOR_HZ = 20.0
BEEP_PATH = Path('/tmp/primuus_map_ready.wav')
AXIS_PROMPTS = {
    'hip': '整条腿向机身内侧中线（肚子方向）收',
    'thigh': '膝盖向马头正前方（+X）摆',
    'calf': '小腿伸直张开（远离大腿）',
}


def check_port_available(path: Path) -> None:
    if not path.is_char_device():
        raise OSError(f'串口不可用：{path}')
    busy = subprocess.run(['fuser', str(path)], capture_output=True)
    if busy.returncode != 1:
        raise OSError(f'串口被占用或占用状态不明：{path}')


class ZeroTorqueBus:
    """打开多路 UART，只交换 kp=kd=tau=0 的单播查询帧。"""

    def __init__(self, devices: dict[str, str], baud: int = BAUD, timeout_us: int = POLL_TIMEOUT_US,
                 *, brake_scan: bool = False):
        self.brake_scan = brake_scan
        self.devices = dict(devices)
        self.baud = int(baud)
        self.timeout_us = int(timeout_us)
        self._sdk = None
        self._lease = None
        self._ports: dict[str, object] = {}

    def __enter__(self) -> 'ZeroTorqueBus':
        self.open()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def open(self) -> None:
        if self._lease is not None:
            if self._sdk is None:
                raise RuntimeError('上次关闭串口失败，请先重试关口')
            return
        self._lease = acquire_motor_ports()
        try:
            sdk = _load_unitree_sdk()
            for device in self.devices.values():
                check_port_available(Path(device))
            self._sdk = sdk
            for channel, device in self.devices.items():
                self._ports[channel] = sdk.SerialPort(device, self.baud, self.timeout_us)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._sdk = None
        release_motor_ports(self._ports, self._lease)
        self._lease = None

    def _empty_frame(self):
        sdk = self._sdk
        command, data = sdk.MotorCmd(), sdk.MotorData()
        command.motorType = data.motorType = sdk.MotorType.GO_M8010_6
        mode = sdk.MotorMode.BRAKE if self.brake_scan else sdk.MotorMode.FOC
        command.mode = sdk.queryMotorMode(command.motorType, mode)
        if self.brake_scan:
            data.mode = 0xff  # 排除未写入的零值被当作 BRAKE 回执
        command.q = command.dq = command.kp = command.kd = command.tau = 0.0
        return command, data

    def poll(self, channel: str, motor_id: int) -> dict | None:
        """一次零力矩单播查询；无应答或坏帧返回 None。"""
        command, data = self._empty_frame()
        command.id = int(motor_id)
        result = self._ports[channel].sendRecv(command, data)
        if result is not None and not bool(result):
            return None
        if not bool(data.correct) or int(data.motor_id) != int(motor_id):
            return None
        if self.brake_scan and data.mode != command.mode:
            raise RuntimeError(f'{channel} ID {motor_id} 未确认 BRAKE，回报模式 {data.mode}')
        values = (float(data.q), float(data.dq), float(data.tau), float(data.temp))
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f'{channel} ID {motor_id} 回报非有限值')
        return dict(rotor_rad=values[0], temperature_c=values[3], merror=int(data.merror))

    def scan(self, channels, ids) -> dict[str, dict[int, dict]]:
        found: dict[str, dict[int, dict]] = {}
        for channel in channels:
            rows = {}
            for motor_id in ids:
                reading = self.poll(channel, motor_id)
                if reading is not None:
                    rows[int(motor_id)] = reading
            found[channel] = rows
        return found


def channel_of(device: str) -> str:
    match = re.search(r'(if\d\d)', Path(str(device)).name)
    if match is None:
        raise ValueError(f'无法从串口路径解析通道号：{device}')
    return match.group(1)


def match_calibrated_legs(constants, found, devices, *, recalibrate_leg=None):
    """按每腿三个 ID 匹配总线。关节身份、方向来自物理标定。"""
    legs = constants['legs']
    validate_legs(legs)
    if set(found) != set(devices) or len(found) != len(LEGS):
        raise ValueError('需要四条独立总线的扫描结果')
    available = {}
    for channel, rows in found.items():
        ids = frozenset(rows)
        if len(ids) != len(AXES):
            raise ValueError(f'{channel} 应答 ID {sorted(ids)}，需要恰好三个电机')
        for motor_id, reading in rows.items():
            if reading['merror']:
                raise ValueError(f"{channel} ID {motor_id} merror={reading['merror']}")
            if reading['temperature_c'] >= MAX_TEMPERATURE_C:
                raise ValueError(f"{channel} ID {motor_id} 温度 {reading['temperature_c']} °C")
        if ids in available:
            raise ValueError(f'{channel} 和 {available[ids]} 的 ID 组合重复，无法区分腿')
        available[ids] = channel

    matched = {}
    for leg in LEGS:
        if leg == recalibrate_leg:
            continue
        ids = frozenset(int(legs[leg]['joints'][axis]['motor_id']) for axis in AXES)
        channel = available.pop(ids, None)
        if channel is None:
            raise ValueError(f'{leg} 标定的 ID {sorted(ids)} 没有唯一匹配，请检查接线和电机 ID')
        matched[leg] = dict(legs[leg], device=devices[channel])
    return matched


def scan_calibrated_mapping(constants, out=print):
    devices = {channel_of(entry['device']): entry['device'] for entry in constants['legs'].values()}
    with ZeroTorqueBus(devices, brake_scan=True) as bus:
        found = bus.scan(devices, range(15))
    print_discovery(found, devices, out)
    legs = match_calibrated_legs(constants, found, devices)
    out(format_table(legs))
    return dict(constants, legs=legs)


def bound_motors(constants: dict, channels) -> set[tuple[str, int]]:
    bound: set[tuple[str, int]] = set()
    for leg, entry in (constants.get('legs') or {}).items():
        channel = channel_of(entry['device'])
        if channel not in channels:
            continue
        for axis in AXES:
            item = (entry.get('joints') or {}).get(axis)
            if item is not None:
                bound.add((channel, int(item['motor_id'])))
    return bound


def restore_brake(bus, motors):
    bus.brake_scan = True
    errors = []
    for ch, mid in motors:
        try:
            reading = bus.poll(ch, mid)
            if reading is None or reading['merror']:
                errors.append(f'{ch}:{mid} {reading}')
        except Exception as exc:
            errors.append(f'{ch}:{mid} {exc}')
    if errors:
        raise RuntimeError('BRAKE 未完全确认，请现场断电核对：' + ' / '.join(errors))


def print_discovery(found: dict[str, dict[int, dict]], devices: dict[str, str], out=print) -> None:
    out('\n================ 四路 UART 零力矩扫描（kp=kd=tau=0） ================')
    out(f"{'通道':<8}{'应答 ID':<20}{'实际串口'}")
    for channel, rows in found.items():
        ids = '、'.join(str(motor_id) for motor_id in rows) or '（无应答）'
        out(f'{channel:<8}{ids:<20}{devices.get(channel, "")}')
    out(f"{'通道':<8}{'ID':<6}{'转子[rad]':>14}{'温度[°C]':>11}{'merror':>9}")
    for channel, rows in found.items():
        for motor_id, reading in rows.items():
            out(f"{channel:<8}{motor_id:<6}{reading['rotor_rad']:>14.4f}"
                f"{reading['temperature_c']:>11.1f}{reading['merror']:>9}")
    total = sum(len(rows) for rows in found.values())
    out(f'共发现 {total} 颗在线电机。\n')


def _sample(bus, motors) -> dict[tuple[str, int], float]:
    values = {}
    for channel, motor_id in motors:
        reading = bus.poll(channel, motor_id)
        if reading is not None:
            if reading['merror'] or reading['temperature_c'] >= MAX_TEMPERATURE_C:
                raise RuntimeError(f"{channel} ID {motor_id} 手拨反馈异常："
                                   f"merror={reading['merror']}，温度 {reading['temperature_c']} °C")
            values[(channel, int(motor_id))] = float(reading['rotor_rad'])
    return values


STABLE_FRAMES = 5
STABLE_SPREAD_RAD = 0.06
OTHER_AXIS_TOLERANCE_RAD = 0.12


def complete_sample(bus, motors):
    row = _sample(bus, motors)
    if row.keys() != set(motors) or not all(math.isfinite(v) for v in row.values()):
        raise ValueError('采样缺轴或含非有限值，本轮方向测量无效')
    return row


def stable_pose(window):
    if len(window) < STABLE_FRAMES:
        return None
    pose = {}
    for motor in window[0]:
        readings = [row[motor] for row in window]
        if max(readings) - min(readings) > STABLE_SPREAD_RAD:
            return None
        pose[motor] = statistics.median(readings)
    return pose


def check_other_axes(start, row, target):
    if any(abs(row[k] - start[k]) > OTHER_AXIS_TOLERANCE_RAD for k in start if k != target):
        raise ValueError('其他关节也发生位移，请固定其余关节后重新测量')


def return_tolerance(outward):
    return min(OTHER_AXIS_TOLERANCE_RAD, abs(outward) * .25)


def direction_delta(samples, target, threshold=DEFAULT_MOTION_THRESHOLD_RAD):
    start, positive, end = samples
    if start.keys() != positive.keys() or start.keys() != end.keys() or target not in start:
        raise ValueError('三次采样的轴集合不一致')
    if not all(math.isfinite(v) for row in samples for v in row.values()):
        raise ValueError('采样存在非有限值')
    for row in (positive, end):
        check_other_axes(start, row, target)
    outward = positive[target] - start[target]
    residual = end[target] - start[target]
    if abs(outward) < threshold:
        raise ValueError('选中轴的正向位移太小，无法确定方向')
    if abs(residual) > return_tolerance(outward):
        raise ValueError('回位偏差过大，请重新记录起点并复测')
    return outward, residual


def _await_motion(bus, candidates, baseline, threshold, rate_hz, timeout_s, out):
    """自动找出移动轴，待正向持稳及回位持稳后才给出方向。"""
    deadline = time.monotonic() + timeout_s
    window = deque(maxlen=STABLE_FRAMES)
    target = None
    positive = None
    while time.monotonic() < deadline:
        time.sleep(1.0 / rate_hz)
        row = complete_sample(bus, baseline)
        if target is None:
            moved = [k for k in baseline if abs(row[k] - baseline[k]) > min(OTHER_AXIS_TOLERANCE_RAD, threshold / 2)]
            if not moved:
                continue
            if len(moved) != 1 or moved[0] not in candidates:
                raise ValueError('多轴或已绑定电机移动，请重新测量')
            target = moved[0]
        check_other_axes(baseline, row, target)
        delta = row[target] - baseline[target]
        if positive is None:
            in_position = abs(delta) >= threshold
        else:
            in_position = abs(delta) <= return_tolerance(positive[target] - baseline[target])
        if not in_position:
            window.clear()
            continue
        window.append(row)
        pose = stable_pose(window)
        if pose is None:
            continue
        if positive is None:
            positive = pose
            window.clear()
            out('    正向位置已记录，请回到刚才的起点并保持。')
        else:
            outward, _ = direction_delta((baseline, positive, pose), target, threshold)
            return target, outward
    raise TimeoutError('等待稳定的正向位置或回位超时，本次识别未保存')


def load_known(path: Path) -> dict[tuple[str, str], dict]:
    import json as _json
    data = _json.loads(Path(path).read_text(encoding='utf-8'))
    known: dict[tuple[str, str], dict] = {}
    for leg, axes in data.items():
        for axis, item in axes.items():
            if leg.upper() not in LEGS or axis not in AXES:
                raise ValueError(f'--known 中有无效轴：{leg}:{axis}')
            known[(leg.upper(), axis)] = dict(channel=str(item['channel']),
                                              motor_id=int(item['motor_id']),
                                              direction=int(item['direction']))
    return known


def parse_redo(items) -> set[tuple[str, str]]:
    pairs = set()
    for item in items:
        parts = item.replace(':', ' ').replace(',', ' ').split()
        if len(parts) != 2:
            raise ValueError(f'--redo 项格式应为 "RL:thigh"：{item}')
        leg, axis = parts[0].upper(), parts[1].lower()
        pairs.add((leg, axis))
    return pairs


def _ensure_beep() -> None:
    # 生成一声短提示音；现场每提示一个关节就响一次。
    if BEEP_PATH.is_file():
        return
    import array
    import wave
    rate, duration = 44100, 0.16
    samples = array.array('h')
    for index in range(int(rate * duration)):
        moment = index / rate
        envelope = min(1.0, moment / 0.01, (duration - moment) / 0.04)
        samples.append(int(11000 * envelope * math.sin(2 * math.pi * 880 * moment)))
    with wave.open(str(BEEP_PATH), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


def _beep() -> None:
    try:
        _ensure_beep()
    except OSError:
        return
    for player in ('paplay', 'aplay'):
        try:
            subprocess.Popen([player, str(BEEP_PATH)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except FileNotFoundError:
            continue


def _wait_stillness(bus, motors, rate_hz, limit_s=8.0):
    window = deque(maxlen=STABLE_FRAMES)
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        window.append(complete_sample(bus, motors))
        pose = stable_pose(window)
        if pose is not None:
            return pose
        time.sleep(1.0 / rate_hz)
    raise TimeoutError('未取得稳定起点，请放稳后重新测量；本次识别未保存')


def identify_axes(bus, found, bound, *, threshold, rate_hz, timeout_s, out=print,
                  prompt=print, legs_to_identify=UNBOUND_LEGS,
                  known=None, redo=()) -> dict[tuple[str, str], dict]:
    """逐轴提示手拨，返回 {(leg, axis): {channel, motor_id, direction}}。"""
    known = dict(known or {})
    redo = {(str(leg), str(axis)) for leg, axis in redo}
    known_motors = {(str(item['channel']), int(item['motor_id']))
                    for key, item in known.items() if key not in redo}
    redo_motors = {(str(item['channel']), int(item['motor_id']))
                   for key, item in known.items() if key in redo}
    candidates = [
        (channel, motor_id)
        for channel, rows in found.items()
        for motor_id in rows
        if (channel, motor_id) not in bound
        and ((channel, motor_id) not in known_motors or (channel, motor_id) in redo_motors)
    ]
    watched = sorted(bound | known_motors | redo_motors)
    pending = [(leg, axis) for leg in legs_to_identify for axis in AXES
               if (leg, axis) in redo or (leg, axis) not in known]
    expected = len(pending)
    if len(candidates) != expected:
        raise ValueError(f'预计需要 {expected} 颗待识别电机，当前发现 {len(candidates)} 颗。')
    assigned: dict[tuple[str, str], dict] = {}
    for index, (leg, axis) in enumerate(pending, start=1):
        baseline = _wait_stillness(bus, set(candidates + watched), rate_hz)
        _beep()
        prompt(f'\n[{index}/{expected}] 请拨动 {leg} 腿 {axis} 关节，朝 + 方向：{AXIS_PROMPTS[axis]}')
        prompt(f'       幅度超过 {threshold:.2f} rad（约 {math.degrees(threshold):.0f}°）后保持不动，等回位提示。')
        (channel, motor_id), delta = _await_motion(
            bus, candidates, baseline, threshold, rate_hz, timeout_s, out)
        candidates.remove((channel, motor_id))
        watched.append((channel, motor_id))
        direction = 1 if delta > 0 else -1
        assigned[(leg, axis)] = dict(channel=channel, motor_id=motor_id, direction=direction)
        out(f'    ✓ {leg}_{axis}_joint -> {channel} / motor_id={motor_id} / '
            f'direction={direction:+d}（Δ转子 {delta:+.3f} rad）')
    return assigned


def build_legs(constants: dict, assigned, devices: dict[str, str],
               legs_to_identify=UNBOUND_LEGS) -> dict:
    existing = constants.get('legs') or {}
    legs: dict[str, dict] = {}
    for leg in LEGS:
        entry = existing.get(leg)
        if leg not in legs_to_identify and entry is not None and all(
                (entry.get('joints') or {}).get(axis) for axis in AXES):
            legs[leg] = dict(
                device=entry['device'],
                joints={axis: dict(motor_id=int(entry['joints'][axis]['motor_id']),
                                   direction=int(entry['joints'][axis]['direction']))
                        for axis in AXES},
            )
            continue
        channels = {assigned[(leg, axis)]['channel'] for axis in AXES}
        if len(channels) != 1:
            raise ValueError(f'{leg} 三轴识别到了不同串口：{sorted(channels)}，请检查接线后重试')
        channel = channels.pop()
        legs[leg] = dict(
            device=devices[channel],
            joints={axis: dict(motor_id=int(assigned[(leg, axis)]['motor_id']),
                               direction=int(assigned[(leg, axis)]['direction']))
                    for axis in AXES},
        )
    validate_legs(legs)
    return legs


def validate_legs(legs: dict) -> None:
    used_channels = set()
    for leg in LEGS:
        entry = legs.get(leg)
        if entry is None:
            raise ValueError(f'缺少 {leg} 腿的映射')
        channel = channel_of(entry['device'])
        if channel in used_channels:
            raise ValueError(f'串口 {channel} 被多条腿占用')
        used_channels.add(channel)
        items = [entry['joints'][axis] for axis in AXES]
        if any(not re.fullmatch(r'[0-9]+', str(item['motor_id'])) for item in items):
            raise ValueError(f'{leg} 电机 ID 须为整数')
        ids = [int(item['motor_id']) for item in items]
        if any(mid > 14 for mid in ids):
            raise ValueError(f'{leg} 电机 ID 超出单播范围 0–14')
        if len(set(ids)) != len(AXES):
            raise ValueError(f'{leg} 腿的三个 motor_id 有重复：{ids}')
        for axis in AXES:
            if str(entry['joints'][axis]['direction']) not in ('1', '+1', '-1'):
                raise ValueError(f'{leg}_{axis} 的 direction 必须是 +1 或 -1')


def format_table(legs: dict) -> str:
    lines = ['', '================ 四腿 12 轴核对表 ================',
             f"{'腿':<5}{'关节':<8}{'通道':<8}{'motor_id':>10}{'direction':>12}   +方向"]
    for leg in LEGS:
        entry = legs[leg]
        channel = channel_of(entry['device'])
        for axis in AXES:
            item = entry['joints'][axis]
            lines.append(f"{leg:<5}{axis:<8}{channel:<8}{int(item['motor_id']):>10}"
                         f"{int(item['direction']):>12}   {AXIS_PROMPTS[axis]}")
    lines.append(f"{'设备':<9}" + '  '.join(f'{leg}={channel_of(legs[leg]["device"])}' for leg in LEGS))
    return '\n'.join(lines)


def save_constants(path: Path, constants: dict, legs: dict, out=print) -> None:
    document = dict(constants)
    document['legs'] = legs
    ordered: dict = {}
    for key in ('format', 'knee_external_gear_ratio', 'legs', 'knee_measurement'):
        if key in document:
            ordered[key] = document[key]
    for key, value in document.items():
        ordered.setdefault(key, value)
    backup = path.with_name(path.name + '.bak')
    content = (
        '# 四腿 12 轴物理标定；运行时按每腿的三个 ID 匹配当前串口。\n'
        + yaml.safe_dump(ordered, allow_unicode=True, sort_keys=False)
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            shutil.copymode(path, temporary)
            shutil.copy2(path, backup)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    out(f'已写入 {path}（原文件备份为 {backup.name}）')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='零力矩识别四条腿的串口/ID/方向并写回硬件常量表')
    parser.add_argument('--constants', type=Path, default=CONSTANTS_PATH)
    parser.add_argument('--channels', nargs='+', default=list(CHANNELS), choices=list(CHANNELS))
    parser.add_argument('--device-pattern', default=DEVICE_PATTERN,
                        help='串口 by-id 路径模板，须含 {channel}')
    parser.add_argument('--ids', nargs='+', type=int, default=list(range(15)),
                        help='每路单播扫描的 ID 候选，默认 0–14')
    parser.add_argument('--motion-threshold', type=float, default=DEFAULT_MOTION_THRESHOLD_RAD,
                        help='识别所需的最小 |Δrotor_rad|，默认 0.35')
    parser.add_argument('--rate-hz', type=float, default=MONITOR_HZ)
    parser.add_argument('--timeout-s', type=float, default=300.0, help='每个轴等待手拨的超时')
    parser.add_argument('--all-legs', action='store_true',
                        help='重识别全部 12 轴；已有完整配置时默认仅核对映射')
    parser.add_argument('--recalibrate-leg', choices=LEGS,
                        help='仅手拨重标指定腿的三个轴，其他腿按已校准 ID 组合自动恢复')
    parser.add_argument('--known', type=Path,
                        help='续做用的 JSON：{leg: {axis: {channel, motor_id, direction}}}，只重拨缺失/redo 的轴')
    parser.add_argument('--redo', nargs='*', default=[],
                        help='强制重识别，格式 "RL:thigh" 或 "RL thigh"')
    parser.add_argument('--dry-run', action='store_true', help='识别完只打印，不写文件')
    parser.add_argument('--allow-real-hardware', action='store_true')
    args = parser.parse_args(argv)

    if not args.allow_real_hardware:
        parser.error('串口操作须显式传入 --allow-real-hardware')
    if not (0.05 <= args.motion_threshold <= 3.0) or not all(
            math.isfinite(x) and x > 0 for x in (args.rate_hz, args.timeout_s)):
        parser.error('--motion-threshold 须在 [0.05, 3.0]，--rate-hz / --timeout-s 须为正数')
    if args.recalibrate_leg and (args.all_legs or args.known or args.redo):
        parser.error('--recalibrate-leg 应单独使用')
    if args.recalibrate_leg and (set(args.channels) != set(CHANNELS) or set(args.ids) != set(range(15))):
        parser.error('单腿重标需要扫描四路总线以及全部单播 ID 0–14')
    constants_path = args.constants
    devices = {channel: args.device_pattern.format(channel=channel) for channel in args.channels}
    print('四路串口：')
    for channel, device in devices.items():
        print(f'  {channel}: {device}')
    print('启动前确认：电机 24V 已上电、腿架空、串口仅由本程序占用、'
          '电机绿灯慢闪（Motor Mode）。全程零增益零力矩，只读反馈。', flush=True)
    try:
        with motor_session():
            return _map_session(args, devices, constants_path)
    except (KeyboardInterrupt, EOFError):
        print('\n已中止，未写入任何文件。', file=sys.stderr)
        return 130
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f'识别未完成：{exc}', file=sys.stderr)
        return 1


def _map_session(args, devices, constants_path):
    constants = yaml.safe_load(constants_path.read_text(encoding='utf-8'))
    saved_legs = constants.get('legs') or {}
    configured = all(set(AXES).issubset(saved_legs.get(leg, {}).get('joints', {})) for leg in LEGS)
    reuse = configured and not (args.recalibrate_leg or args.all_legs or args.known or args.redo)
    with ZeroTorqueBus(devices, brake_scan=True) as bus:
        if reuse and (set(args.ids) != set(range(15)) or set(args.channels) != set(CHANNELS)):
            raise ValueError('复用完整标定时需要扫描四路总线及全部单播 ID 0–14')
        found = bus.scan(args.channels, args.ids)
        print_discovery(found, devices)
        if not any(found.values()):
            print('四路串口均无电机应答：请确认 24V 供电、接线，以及电机处于 Motor Mode。',
                  file=sys.stderr)
            return 1
        if reuse:
            print(format_table(match_calibrated_legs(constants, found, devices)))
            print('已复用现有物理标定，本次只核对映射。')
            return 0
        targets = LEGS if args.all_legs else UNBOUND_LEGS
        bound = set() if (args.all_legs or args.known) else bound_motors(constants, set(args.channels))
        known = load_known(args.known) if args.known else {}
        redo = parse_redo(args.redo)
        for leg, axis in redo:
            if leg not in LEGS or axis not in AXES:
                raise ValueError(f'--redo 项无效：{leg}:{axis}')
        if args.recalibrate_leg:
            preserved = match_calibrated_legs(constants, found, devices, recalibrate_leg=args.recalibrate_leg)
            constants = dict(constants, legs=preserved)
            targets = (args.recalibrate_leg,)
            bound = bound_motors(constants, set(devices))
            print(f'仅手拨重标 {args.recalibrate_leg} 三轴，已匹配其余三条腿。')
        elif args.all_legs:
            print('\n--all-legs：将重新识别全部 4 条腿 12 轴（包括 FL）。')
        elif known:
            print(f'\n续做模式：已确认 {len(known)} 轴，重拨 {len(redo)} 轴 + 缺失轴。')
        else:
            print(f'\n沿用已配置的腿，只识别 {list(UNBOUND_LEGS)} 的 '
                  f'{len(UNBOUND_LEGS) * len(AXES)} 轴。')
        motors = [(ch, mid) for ch, rows in found.items() for mid in rows]
        try:
            bus.brake_scan = False
            assigned = identify_axes(
                bus, found, bound,
                threshold=args.motion_threshold, rate_hz=args.rate_hz,
                timeout_s=args.timeout_s, out=print, prompt=print,
                legs_to_identify=targets, known=known, redo=redo,
            )
        finally:
            restore_brake(bus, motors)
    merged = dict(known)
    merged.update(assigned)
    rebuild = LEGS if known or redo else targets
    missing = [(leg, axis) for leg in rebuild for axis in AXES if (leg, axis) not in merged]
    if missing:
        raise ValueError(f'以下轴还没有识别结果，未写入文件：{missing}')
    legs = build_legs(constants, merged, devices,
                      legs_to_identify=rebuild)
    print(format_table(legs))
    if args.dry_run:
        print('dry-run：未写入文件。')
        return 0
    save_constants(constants_path, constants, legs)
    print('完成：四腿 12 轴映射已写入配置。下一步请用 calibrate_primuus 核对零偏。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
