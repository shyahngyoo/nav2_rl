"""One-time motor mapping and per-power-cycle fixed-pose zeroing for Primuus."""
from concurrent.futures import ThreadPoolExecutor
import curses
from datetime import datetime
import math
import sys
from pathlib import Path
import time

import yaml

from .real.hardware.motor_session import motor_session
from . import calibrate_primuus as cal

CONSTANTS = cal.CONFIG / 'primuus_hardware_constants.yaml'
FORMAT = 'primuus_pose_zero_v1'
STOPS = (-2.7227, -0.8378)
POSE_DESCRIPTIONS = {
    'stand': '标称站姿 [0, -0.75, -1.5] rad',
    'folded': '髋零位、大腿竖直向下、膝轻贴全折限位',
    'extended': '髋零位、大腿竖直向下、膝轻贴全伸限位',
}


def register(subs):
    live = subs.add_parser('live-read', help='10 Hz 原地显示，登记方向并测一次四膝共用齿比')
    live.add_argument('--leg', required=True, choices=cal.LEGS)
    live.add_argument('--device', type=Path, help='新总线必须提供；已登记腿默认用常量表中的端口')
    zero = subs.add_parser('zero-from-pose', help='固定姿态回车，1 秒内采样在线腿，生成当前上电的 YAML')
    zero.add_argument('--leg', nargs='+', choices=cal.LEGS, help='限定必须在线的腿；默认发现表中在线腿')
    zero.add_argument('--pose', choices=tuple(POSE_DESCRIPTIONS), default='stand',
                      help='参考姿态可选标称站姿、膝全折或膝全伸。两个端点姿态都要求机身水平、髋零位、大腿竖直向下。')
    zero.add_argument('--output', type=Path, help='默认使用按腿及时间命名的新 YAML')
    zero.add_argument('--settings', type=Path, help='四腿部署的运行参数模板；默认生成零增益悬空台架配置')
    for parser, action in ((live, live_read), (zero, zero_from_pose)):
        parser.add_argument('--constants', type=Path, default=CONSTANTS)
        parser.add_argument('--temp-limit-c', type=float, default=50.)
        parser.add_argument('--allow-real-hardware', required=True, action='store_true')
        parser.set_defaults(quick_action=action)


def validate_table(table):
    if table['format'] != 'primuus_hardware_constants_v1':
        raise ValueError('常量表格式错误')
    ratio = table['knee_external_gear_ratio']
    if ratio is not None and (not cal.finite_number(ratio) or ratio <= 0):
        raise ValueError('小腿外置减速比须为有限正数')
    devices = set()
    for leg, bus in table['legs'].items():
        device = Path(bus['device'])
        if leg not in cal.LEGS or not device.is_absolute() or not device.resolve().is_relative_to('/dev'):
            raise ValueError(f'无效总线 {leg} {device}')
        if device.resolve() in devices:
            raise ValueError(f'两条腿映射到同一串口 {device}')
        devices.add(device.resolve())
        ids = set()
        for part, joint in bus['joints'].items():
            mid, sign = joint['motor_id'], joint['direction']
            if part not in cal.PARTS or not cal.is_go_m8010_unicast_id(mid) or mid in ids:
                raise ValueError(f'{leg} 关节或 ID 重复/无效')
            if sign is not None and (type(sign) is not int or sign not in (-1, 1)):
                raise ValueError(f'{leg} {part} 方向必须是 +1 或 -1')
            ids.add(mid)


def read_table(path):
    table = yaml.safe_load(path.read_text()) if path.exists() else {
        'format': 'primuus_hardware_constants_v1', 'legs': {}, 'knee_external_gear_ratio': None}
    validate_table(table)
    return table


def discover(sdk, port, limit):
    return [mid for mid in range(15) if cal.zero_poll(sdk, port, mid, limit, discovery=True) is not None]


def read_angles(sdk, port, ids, limit):
    return {mid: cal.zero_poll(sdk, port, mid, limit)['rotor_rad'] for mid in ids}


def calculate_ratio(folded, extended):
    delta = extended - folded
    if not math.isfinite(delta) or abs(delta) < 0.2:
        raise ValueError('两个限位读数没有可分辨的行程，请重新测量')
    return abs(delta) / (cal.INTERNAL * (STOPS[1] - STOPS[0]))


def live_session(screen, sdk, port, ids, limit, table, args):
    # Curses keeps typed input visible while replacing the live rows in place.
    screen.keypad(True)
    prompt = '输入 hip/thigh/calf ID +/- 登记方向，knee 测齿比，q 退出。'
    message, line, stage, folded = '', '', '', None
    knee_id = None
    next_tick = 0.
    joints = table['legs'][args.leg]['joints']

    def save():
        validate_table(table)
        cal.write_atomic(args.constants, cal.dump_yaml(table), replace=True)

    while True:
        if time.monotonic() >= next_tick:
            tick = time.monotonic()
            angles = read_angles(sdk, port, ids, limit)
            next_tick = tick + .1
        screen.erase()
        height, width = screen.getmaxyx()
        rows = [f"{args.leg}  {table['legs'][args.leg]['device']}   10 Hz", 'motor_id     rotor_rad    joint  direction']
        by_id = {j['motor_id']: (part, j['direction']) for part, j in joints.items()}
        for mid, raw in angles.items():
            part, sign = by_id.get(mid, ('', None))
            rows.append(f"{mid:7d}  {raw:12.6f}    {part}  {sign if sign is not None else ''}")
        rows += [prompt, message, '> ' + line]
        for y, row in enumerate(rows[:height]):
            try:
                screen.addnstr(y, 0, row, max(0, width-1))
            except curses.error:
                pass  # Terminal resized or a wide character at the right edge.
        screen.refresh()
        screen.timeout(max(1, math.ceil((next_tick - time.monotonic()) * 1000)))
        key = screen.getch()
        if key in (-1, curses.KEY_RESIZE):
            continue
        if key in (8, 127, curses.KEY_BACKSPACE):
            line = line[:-1]
            continue
        if key not in (10, 13, curses.KEY_ENTER):
            if 32 <= key < 127:
                line += chr(key)
            continue
        cmd, line = line.strip().split(), ''
        if cmd == ['q']:
            return
        if cmd == ['cancel']:
            stage, folded, message = '', None, prompt
        elif not stage and cmd[:1] == ['knee'] and len(cmd) <= 2:
            knee_id = joints.get('calf', {}).get('motor_id')
            if len(cmd) == 2:
                knee_id = int(cmd[1]) if cmd[1].isdecimal() else None
            if knee_id not in ids or any(j['motor_id'] == knee_id for p, j in joints.items() if p != 'calf'):
                message = '请输入 knee 加小腿的在线 ID。'
                continue
            stage, message = 'fold', '小腿轻贴全折硬限位，停稳按回车。'
        elif stage and not cmd:
            raw = cal.zero_poll(sdk, port, knee_id, limit)['rotor_rad']
            if stage == 'fold':
                folded, stage, message = raw, 'extend', '小腿轻贴全伸硬限位，停稳按回车。'
                continue
            calf = joints.get('calf', {})
            sign = calf.get('direction') if calf.get('motor_id') == knee_id else None
            if sign is not None and (raw - folded) * sign <= 0:
                stage, message = '', '端点变化与登记的小腿方向不符；核对后输入 knee 重测。'
                continue
            try:
                ratio = calculate_ratio(folded, raw)
            except ValueError as exc:
                stage, message = '', str(exc)
                continue
            joints['calf'] = dict(motor_id=knee_id, direction=1 if raw > folded else -1)
            table['knee_external_gear_ratio'] = ratio
            table['knee_measurement'] = dict(leg=args.leg, motor_id=knee_id, folded_rotor_rad=folded,
                                              extended_rotor_rad=raw, stops_rad=list(STOPS))
            save()
            stage, message = '', f'四膝共用外置比 {ratio:.6f}，已保存。'
        elif not stage and len(cmd) == 3 and cmd[0] in cal.PARTS and cmd[2] in ('+', '-', '+1', '-1'):
            part, token, sign = cmd
            if not token.isdecimal() or int(token) not in ids:
                message = '请输入本屏在线的 motor_id。'
                continue
            mid = int(token)
            if any(other != part and j['motor_id'] == mid for other, j in joints.items()):
                message = '这个 ID 已登记给同腿另一轴，请核对常量表。'
                continue
            joints[part] = dict(motor_id=mid, direction=1 if sign.startswith('+') else -1)
            save()
            message = f'{part} ID {mid} 方向 {sign} 已保存。'
        else:
            message = '限位测量中：回车采样、cancel 取消。' if stage else prompt


@motor_session()
def live_read(args):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError('live-read 需要交互终端')
    limit = cal.checked_temperature(args.temp_limit_c)
    with cal.readings_lock(args.constants):
        table = read_table(args.constants)
        bus = table['legs'].get(args.leg, {})
        device = args.device or (Path(bus['device']) if bus else None)
        if device is None or not device.resolve().is_relative_to('/dev') or not device.is_char_device():
            raise ValueError('请用 --device 指定当前腿的实际串口')
        table['legs'][args.leg] = dict(device=str(device.absolute()), joints=bus.get('joints', {}))
        validate_table(table)
        sdk, _ = cal.motor_sdk()
        port = sdk.SerialPort(str(device), cal.BAUD, 20000)
        try:
            ids = discover(sdk, port, limit)
            if not ids:
                raise ValueError('该总线无在线 ID')
            if bus.get('device') != str(device.absolute()):
                cal.write_atomic(args.constants, cal.dump_yaml(table), replace=True)
            curses.wrapper(live_session, sdk, port, ids, limit, table, args)
        finally:
            del port


def joint_rows(leg, constants, ratio, samples, pose):
    sim, joints = cal.contract()
    defaults = dict(zip(sim['joint_names'], sim['default_angles'], strict=True))
    if pose not in POSE_DESCRIPTIONS:
        raise ValueError('未知参考姿态')
    result = []
    for part in cal.PARTS:
        name = f'{leg}_{part}_joint'
        limits = cal.bounds(joints[name])
        motor = constants['joints'][part]
        mid, sign = motor['motor_id'], motor['direction']
        external = ratio if part == 'calf' else 1.
        if sign not in (-1, 1) or external is None or external <= 0:
            raise ValueError(f'{name} 缺少方向或传动比')
        ref = defaults[name]
        if pose != 'stand':
            knee_stop = limits[0] if pose == 'folded' else limits[1]
            ref = knee_stop if part == 'calf' else 0.
        raw = samples[mid]
        if not cal.finite_number(raw) or not limits[0] <= ref <= limits[1]:
            raise ValueError(f'{name} 参考角或转子读数无效')
        result.append(dict(joint_name=name, motor_id=mid, direction=sign, gear_ratio=cal.INTERNAL,
                           external_gear_ratio=external, zero_offset_rad=ref-sign*raw/(cal.INTERNAL*external),
                           position_limits_rad=limits, default_angle_rad=defaults[name]))
    return result


def verify_pose_leg(bundle, leg=None):
    legs = bundle['legs']
    if leg is None and len(legs) == 1:
        leg = next(iter(legs))
    if leg not in legs:
        raise ValueError('取零记录中没有所选腿')
    constants = bundle['constants']
    validate_table(constants)
    bus = constants['legs'][leg]
    item = legs[leg]
    if set(item['rotor_rad']) != {j['motor_id'] for j in bus['joints'].values()}:
        raise ValueError('转子快照与关节 ID 不符')
    rows = joint_rows(leg, bus, constants['knee_external_gear_ratio'], item['rotor_rad'], bundle['pose'])
    if rows != item['joints']:
        raise ValueError('关节配置与固定姿态及转子快照不一致')
    return dict(leg=leg, bus=dict(device=bus['device'], baud_rate=cal.BAUD), joints=rows,
                max_motor_temperature_c=cal.checked_temperature(bundle['max_motor_temperature_c']))


def runtime_config(bundle, settings):
    if settings:
        raw = yaml.safe_load(settings.read_text())
        model = Path(raw['policy']['model_path'])
        if not model.is_absolute():
            from .real.config import _config_package_root
            raw['policy']['model_path'] = str((_config_package_root(settings.resolve()) / model).resolve())
    else:
        # Software defaults for the zero-gain suspended bench profile.
        raw = cal.make_template()
        raw['policy']['model_path'] = str((cal.ROOT / raw['policy']['model_path']).resolve())
        raw['motors'].update(io_frequency_hz=100., state_timeout_s=.03)
        raw['imu']['state_timeout_s'] = .03
        raw['safety'].update(max_state_age_s=.05, max_abs_roll_pitch_rad=.35,
                             max_policy_inference_time_s=.015, max_motor_temperature_c=bundle['max_motor_temperature_c'])
        raw['runtime']['move_to_default_duration_s'] = 3.
        for row in raw['motors']['joints']:
            row.update(kp=0., kd=0., max_target_step_rad=.005)
    rows = {row['joint_name']: row for row in raw['motors']['joints']}
    expected, _ = cal.contract()
    if raw['robot']['joint_names'] != expected['joint_names'] or set(rows) != set(expected['joint_names']):
        raise ValueError('运行模板必须使用 Primuus 12 轴映射')
    raw['motors']['buses'] = []
    for leg in cal.LEGS:
        record = verify_pose_leg(bundle, leg)
        raw['motors']['buses'].append(dict(name=leg, **record['bus']))
        for joint in record['joints']:
            row = rows[joint['joint_name']]
            row.update(bus=leg, **{k: joint[k] for k in ('motor_id','direction','gear_ratio','external_gear_ratio','zero_offset_rad')})
    return raw


@motor_session()
def zero_from_pose(args):
    limit = cal.checked_temperature(args.temp_limit_c)
    if args.output and (args.output.suffix.lower() not in ('.yaml', '.yml') or
                        args.output.resolve() in (args.constants.resolve(), (args.settings or args.constants).resolve())):
        raise ValueError('请选择独立的 YAML 输出路径')
    with cal.readings_lock(args.constants):
        table = read_table(args.constants)
        ratio = table['knee_external_gear_ratio']
        if ratio is None:
            raise ValueError('请先用 live-read 测一次共享小腿外置减速比')
        sdk, _ = cal.motor_sdk()
        ports, addresses = {}, {}
        try:
            for leg in args.leg or table['legs']:
                if leg in ports:
                    raise ValueError(f'{leg} 重复')
                bus = table['legs'].get(leg)
                if bus is None:
                    raise ValueError(f'{leg} 尚未登记')
                dev = Path(bus['device'])
                if not dev.is_char_device():
                    if args.leg:
                        raise ValueError(f'{leg} 串口离线')
                    continue
                ports[leg] = sdk.SerialPort(str(dev), cal.BAUD, 20000)
                online = discover(sdk, ports[leg], limit)
                if not online and not args.leg:
                    del ports[leg]
                    continue
                mapping = bus['joints']
                if set(mapping) != set(cal.PARTS) or any(j['direction'] is None for j in mapping.values()):
                    raise ValueError(f'{leg} 须先在 live-read 登记三个方向和 ID')
                if set(online) != {j['motor_id'] for j in mapping.values()}:
                    raise ValueError(f'{leg} 当前在线 {online}，与登记 ID 不符')
                addresses[leg] = online
            if not ports:
                raise ValueError('登记的总线上没有在线电机')
            full = set(ports) == set(cal.LEGS)
            if args.settings and not full:
                raise ValueError('--settings 用于四腿整机输出；当前仅部分腿在线')
            desc = POSE_DESCRIPTIONS[args.pose]
            with ThreadPoolExecutor(max_workers=len(ports)) as pool:
                input(f"{', '.join(ports)}：机身按模型摆正，将在线腿保持在{desc}，停稳按回车取零：")
                start = time.monotonic()
                jobs = {leg: pool.submit(read_angles, sdk, port, addresses[leg], limit) for leg, port in ports.items()}
                angles = {leg: job.result() for leg, job in jobs.items()}
                elapsed = time.monotonic() - start
            if elapsed > 1.:
                raise ValueError(f'采样耗时 {elapsed:.3f}s 超过 1s，本次读数废弃')
        finally:
            ports.clear()
        bundle = dict(format=FORMAT, pose=args.pose, max_motor_temperature_c=limit, sample_seconds=elapsed,
                      constants=table, legs={})
        for leg, samples in angles.items():
            bundle['legs'][leg] = dict(rotor_rad=samples, joints=joint_rows(leg, table['legs'][leg], ratio, samples, args.pose))
        out = args.output or cal.CONFIG / f"primuus_{'_'.join(angles)}_zero_{datetime.now():%Y%m%d_%H%M%S_%f}.yaml"
        if full:
            raw = runtime_config(bundle, args.settings)
            validate = cal.load_real_config
        else:
            raw = bundle
            def validate(path):
                disk = yaml.safe_load(path.read_text())
                for name in angles:
                    verify_pose_leg(disk, name)
        header = f'# 本次上电固定姿态取零。姿态 {args.pose}，采样耗时 {elapsed:.4f} s。\n'
        if full:
            for leg, readings in angles.items():
                header += f'# {leg} 转子 rad（ID: 读数） {readings}\n'
        cal.write_atomic(out, header + cal.dump_yaml(raw), replace=bool(args.output), validate=validate)
        print(f'已采 {3*len(angles)} 轴，耗时 {elapsed:.3f}s。配置：{out}')
