"""Reconstruct the historical FL bench calibration from the 2026-11-28 capture set.

The operator confirmed placement of all three axes. The historical notes contain
no independent measurement of hip or thigh angle. Their assumed neutral angle
(0 rad) therefore yields candidate offsets. The knee's extended stop was
independently confirmed twice. Applying gains requires a fresh physical
reference check on the live robot for every axis.
"""
import json
import math
from pathlib import Path
from statistics import median

import yaml

from ..calibrate_primuus import BAUD, INTERNAL, bounds, contract, finite_number, verify_leg_scan


CONSTANTS = 'primuus_hardware_constants.yaml'
SCAN = 'primuus_FL_assembled_if03_20261128_213126_461116.json'
FOLD = 'primuus_FL_knee_folded_20261128_222832_214305.json'
EXTEND = 'primuus_FL_knee_extended_20261128_222912_709540.json'
REFOLD = 'primuus_FL_knee_refolded_20261128_222953_539663.json'
EARLY = 'primuus_FL_folded_reference_check_20261128_223127_512128.json'
NEUTRAL = 'primuus_FL_folded_reference_check_20261128_223257_761462.json'
LATER = 'primuus_FL_horizontal_observation_20261128_223422_465351.json'
CONFIRMATION = 'primuus_FL_horizontal_observation_20261128_223422_465351_confirmation.json'
AXIS_OBSERVATION = 'primuus_FL_output_axis_observation_20261128.json'
IDS = {'hip': 2, 'thigh': 0, 'calf': 1}
# Joint-side tolerances. The existing live reference gate also caps error at .05 rad.
REPEAT_LIMIT_RAD = .05
STATIONARY_SPAN_RAD = .01


def require(condition, detail):
    if not condition:
        raise ValueError(f'FL bench evidence: {detail}')


def matches(recorded, recomputed, field):
    require(finite_number(recorded) and math.isclose(recorded, recomputed, rel_tol=1e-7, abs_tol=1e-7), field)


def read_inputs(root):
    files = {}
    for name in (CONSTANTS, SCAN, FOLD, EXTEND, REFOLD, EARLY, NEUTRAL, LATER, CONFIRMATION, AXIS_OBSERVATION):
        path = root / name
        require(path.is_file() and path.resolve().parent == root, f'missing or non-local file {name}')
        content = path.read_text(encoding='utf-8')
        files[name] = yaml.safe_load(content) if name == CONSTANTS else json.loads(content)
    return files


def sample_median(samples, reported, count, total, limit, *, raw=False):
    require(isinstance(samples, list) and len(samples) == count, 'missing repeated encoder samples')
    values = samples if raw else [s['rotor_rad'] for s in samples]
    require(all(finite_number(v) for v in values), 'invalid raw rotor angle')
    if not raw:
        for frame in samples:
            require(frame['error'] == 0 and finite_number(frame['temperature_c']) and frame['temperature_c'] < limit,
                    'fault or overtemperature in raw capture')
            require(all(finite_number(frame[key]) for key in ('rotor_rad_s', 'rotor_torque_nm')),
                    'invalid velocity or torque in raw capture')
    span = max(values) - min(values)
    require(span / total <= STATIONARY_SPAN_RAD, 'reference moved during capture')
    angle = median(values)
    matches(reported, angle, 'reported rotor median disagrees with samples')
    return angle, span


def _load_fl(root):
    logs = read_inputs(root)
    table, scan = logs[CONSTANTS], logs[SCAN]
    bus = verify_leg_scan(scan)
    temp_limit = scan['max_motor_temperature_c']
    fl = table['legs']['FL']
    device = fl['device']
    motors = fl['joints']
    require(table['format'] == 'primuus_hardware_constants_v1' and bus['leg'] == 'FL' and bus['device'] == device,
            'scan and hardware table disagree on FL bus')
    require(set(motors) == set(IDS) and set(bus['ids']) == set(IDS.values()), 'wrong address set')
    for part, mid in IDS.items():
        require(type(motors[part]['motor_id']) is int and motors[part]['motor_id'] == mid, f'{part} mapping')
        require(type(motors[part]['direction']) is int and motors[part]['direction'] in (-1, 1), f'{part} direction')
    observation = logs[AXIS_OBSERVATION]
    require(observation['leg'] == 'FL', 'output-axis observation leg')
    for part in ('hip', 'thigh'):
        item = observation['joints'][part]
        require(item['id'] == IDS[part] and item['output_axis'] in ('同向', '反向')
                and motors[part]['direction'] == (1 if item['output_axis'] == '同向' else -1),
                f'{part} output-axis confirmation disagrees with direct-drive mapping')

    motion = table['knee_measurement']
    sim, urdf = contract()
    stops = bounds(urdf['FL_calf_joint'])
    require(motion['sources'] == [FOLD, EXTEND, REFOLD] and motion['leg'] == 'FL'
            and motion['motor_id'] == IDS['calf'] and motion['stops_rad'] == stops, 'knee ratio provenance')
    ratio = table['knee_external_gear_ratio']
    require(finite_number(ratio) and ratio > 0, 'missing measured knee ratio')
    total = INTERNAL * ratio
    zero_cmd = dict(kp=0., kd=0., tau=0.)
    rotors = []
    for name, endpoint, ref, phrase in zip((FOLD, EXTEND, REFOLD), ('folded', 'extended', 'refolded'),
                                           (stops[0], stops[1], stops[0]), ('全折已稳', '全伸已稳', '回折已稳')):
        src = logs[name]
        require(src['leg'] == 'FL' and src['device'] == device and src['joint'] == 'calf' and src['motor_id'] == 1
                and src['endpoint'] == endpoint and src['confirmed_pose'] == phrase and src['command'] == zero_cmd,
                f'{name} endpoint, address or operator confirmation')
        matches(src['internal_gear_ratio'], INTERNAL, 'SDK internal ratio')
        matches(src['joint_rad'], ref, 'knee physical stop')
        q, span = sample_median(src['samples'], src['rotor_rad'], 5, total, temp_limit)
        matches(src['rotor_span_rad'], span, 'knee raw sample span')
        rotors.append(q)
    fold, extend, refold = rotors
    require(logs[EXTEND]['fold_source'] == FOLD and logs[REFOLD]['fold_source'] == FOLD
            and logs[REFOLD]['extended_source'] == EXTEND, 'knee trip source links')
    require(motion['folded_samples_rotor_rad'] == [fold, refold], 'knee folded endpoints')
    matches(motion['folded_rotor_rad'], (fold + refold) / 2, 'knee folded average')
    matches(motion['extended_rotor_rad'], extend, 'knee extended endpoint')
    divisor = INTERNAL * (stops[1] - stops[0])
    outbound, inbound = abs(extend - fold) / divisor, abs(extend - refold) / divisor
    matches(motion['outbound_external_ratio'], outbound, 'outbound ratio')
    matches(motion['return_external_ratio'], inbound, 'return ratio')
    matches(ratio, (outbound + inbound) / 2, 'combined ratio')
    direction = motors['calf']['direction']
    require((extend - fold) * direction > 0 and (extend - refold) * direction > 0
            and motion['direction_from_motion'] == direction, 'signed knee travel')
    require(abs(fold - refold) / total <= REPEAT_LIMIT_RAD, 'folded stop did not repeat')

    early, neutral = logs[EARLY], logs[NEUTRAL]
    require(early['leg'] == neutral['leg'] == 'FL' and early['expected_pose'] == neutral['pose'] == 'folded'
            and early['operator_confirmation'] == '三轴就位' and neutral['operator_confirmation'] == '三轴就位，膝已贴'
            and early['previous_fold_sources'] == [FOLD, EXTEND, REFOLD] and early['merror'] == 0
            and early['command'] == zero_cmd, 'neutral reference identity or operator confirmation')
    matches(early['previous_folded_rotor_rad'], motion['folded_rotor_rad'], 'earlier neutral source link')
    matches(neutral['previous_folded_rotor_rad'], motion['folded_rotor_rad'], 'later neutral source link')
    repeat_rotor, primary_rotor = {}, {}
    for part in ('hip', 'thigh'):
        key = str(IDS[part])
        require(finite_number(early['temperature_c'][key]) and early['temperature_c'][key] < temp_limit,
                'neutral capture temperature')
        repeat_rotor[part], _ = sample_median(early['rotor_samples_rad'][key], early['median_rotor_rad'][key],
                                               3, INTERNAL, temp_limit, raw=True)
        primary_rotor[part], span = sample_median(neutral['samples'][key], neutral['rotor_rad'][key],
                                                  3, INTERNAL, temp_limit)
        matches(neutral['rotor_span_rad'][key], span, 'neutral raw sample span')

    later, ack = logs[LATER], logs[CONFIRMATION]
    require(later['leg'] == 'FL' and later['device'] == device and later['previous_reference'] == NEUTRAL
            and later['command'] == zero_cmd and ack['observation'] == LATER and ack['compare'] == EXTEND
            and ack['confirmed_endpoint'] == 'knee_extended' and ack['operator_confirmation'] == '膝已贴'
            and ack['hip_neutral_confirmed'] is False, 'second extension confirmation or provenance')
    repeated, _ = sample_median(later['samples']['1'], later['rotor_rad']['1'], 3, total, temp_limit)
    matches(ack['rotor_rad'], repeated, 'confirmed second knee reading')
    matches(ack['previous_rotor_rad'], extend, 'first knee reading')
    matches(ack['repeat_difference_rotor_rad'], abs(repeated - extend), 'extension repeat in rotor radians')
    matches(ack['repeat_difference_joint_deg'], math.degrees(abs(repeated - extend) / total),
            'extension repeat in joint degrees')
    primary_rotor['calf'], repeat_rotor['calf'] = extend, repeated

    home = dict(zip(sim['joint_names'], sim['default_angles'], strict=True))
    joints, provenance = [], {}
    for part, mid in IDS.items():
        name = f'FL_{part}_joint'
        ext = ratio if part == 'calf' else 1.
        reference = stops[1] if part == 'calf' else 0.
        joint_ratio = INTERNAL * ext
        delta = abs(primary_rotor[part] - repeat_rotor[part]) / joint_ratio
        require(delta <= REPEAT_LIMIT_RAD, f'{part} repeated reference differs by {delta:.5f} joint rad')
        sign = motors[part]['direction']
        joints.append(dict(joint_name=name, motor_id=mid, direction=sign, gear_ratio=INTERNAL,
                           external_gear_ratio=ext, zero_offset_rad=reference - sign * primary_rotor[part] / joint_ratio,
                           zero_offset_status='confirmed_endpoint' if part == 'calf' else 'candidate',
                           position_limits_rad=bounds(urdf[name]), default_angle_rad=home[name]))
        provenance[part] = dict(primary=EXTEND if part == 'calf' else NEUTRAL, repeat=LATER if part == 'calf' else EARLY,
                                confirmation=CONFIRMATION if part == 'calf' else None, direction_source=CONSTANTS,
                                reference_basis=('confirmed_extended_stop' if part == 'calf'
                                                 else 'assumed_neutral_without_independent_angle_measurement'),
                                primary_rotor_rad=primary_rotor[part], repeat_rotor_rad=repeat_rotor[part],
                                reference_joint_rad=reference, repeat_error_joint_rad=delta)
    return dict(leg='FL', bus=dict(device=device, baud_rate=BAUD), joints=joints, max_motor_temperature_c=temp_limit,
                provenance=dict(mapping=CONSTANTS, bus_and_temperature=SCAN, knee_ratio_sources=motion['sources'],
                                axes=provenance, repeat_tolerance_joint_rad=REPEAT_LIMIT_RAD,
                                simultaneous_three_axis_reference=False, requires_live_physical_reference=True))


def load_fl_bench_record(evidence_root: Path) -> dict:
    """Read historical per-axis FL offsets, including candidate hip/thigh values. For live use, verify on the bench."""
    try:
        return _load_fl(Path(evidence_root).resolve())
    except (KeyError, TypeError, IndexError, AttributeError, OSError, yaml.YAMLError) as exc:
        raise ValueError(f'Incomplete FL bench evidence: {exc}') from exc
