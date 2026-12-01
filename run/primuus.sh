#!/usr/bin/env bash
set -eo pipefail

usage() {
    cat <<'HELP'
用法：
  bash run/primuus.sh --check-only [--params-file 路径]
  bash run/primuus.sh --build-sdk
  bash run/primuus.sh --sim [--sim-viewer] [--params-file 路径]
  bash run/primuus.sh --allow-real-hardware [--imu-device 路径] [--params-file 路径]

--check-only 在本机校验 ROS 配置、关节配置和策略推理，不打开串口。
--build-sdk 用当前部署的 Python 构建和检查 Unitree SDK，不打开串口。
--allow-real-hardware 会连接电机和机身 IMU，并执行真机起立流程。
真机启动前将机身按原部署要求摆成趴地姿态，确认周围留有活动空间。
可以用 PRIMUUS_PYTHON 指定 ROS Humble 兼容的 Python 3.10 部署环境。
HELP
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$script_dir/.." && pwd)"
params_file="$project_root/lidar_ws/src/nav2_rl_bringup/config/robot.yaml"
mode="${1:-}"
case "$mode" in
    -h|--help) usage; exit 0 ;;
    --check-only|--build-sdk|--sim|--allow-real-hardware) shift ;;
    *) usage >&2; exit 2 ;;
esac

imu_device=
sim_viewer=()
while (( $# > 0 )); do
    case "$1" in
        --params-file)
            if [[ "$mode" == --build-sdk || -z "${2:-}" || "$2" == --* ]]; then
                usage >&2
                exit 2
            fi
            params_file="$(realpath -e -- "$2")"
            shift 2
            ;;
        --imu-device)
            if [[ "$mode" != --allow-real-hardware || -z "${2:-}" || "$2" == --* ]]; then
                usage >&2
                exit 2
            fi
            imu_device="$2"
            shift 2
            ;;
        --sim-viewer)
            if [[ "$mode" != --sim ]]; then
                usage >&2
                exit 2
            fi
            sim_viewer=(--sim-viewer)
            shift
            ;;
        *) printf '未知参数：%s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

python_bin="${PRIMUUS_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    python_bin=/usr/bin/python3
    for candidate in "$HOME/.venvs/primuus-rl310/bin/python" "$HOME/.venvs/rl310/bin/python" \
        "$project_root/.local/primuus-venv/bin/python"; do
        if [[ -x "$candidate" ]]; then
            python_bin="$candidate"
            break
        fi
    done
fi
python_bin="$(command -v "$python_bin")" || {
    echo '找不到部署 Python，请检查 PRIMUUS_PYTHON。' >&2
    exit 1
}
if [[ "$python_bin" == */* && "$python_bin" != /* ]]; then
    python_bin="$PWD/$python_bin"
fi
"$python_bin" -c 'import sys; sys.exit("Primuus 与 ROS Humble 需要 Python 3.10") if sys.version_info[:2] != (3, 10) else None'

if [[ "$mode" == --build-sdk ]]; then
    PYTHON_BIN="$python_bin" exec bash "$project_root/primuus/third_party/build_unitree_actuator_sdk.sh"
fi

source "$script_dir/environment.sh"
export PYTHONPATH="$project_root/primuus:$script_dir${PYTHONPATH:+:$PYTHONPATH}"
args=(--ros --params-file "$params_file")
if [[ "$mode" == --allow-real-hardware ]]; then
    if [[ -z "$imu_device" ]]; then
        imu_device="$("$python_bin" - "$params_file" <<'PY'
from pathlib import Path
import sys

from robot_params import script_params

device = script_params('primuus_ros', Path(sys.argv[1]))['imu_device']
if not isinstance(device, str) or not device.startswith('/dev/'):
    sys.exit('robot.yaml 的 primuus_ros.imu_device 须指向 /dev/ 下的机身 IMU。')
print(device)
PY
)"
    fi
    args+=(--allow-real-hardware --imu-device "$imu_device")
else
    args+=("$mode" "${sim_viewer[@]}")
fi

exec "$python_bin" -u -m rl_controller.run_quad_walk "${args[@]}"
