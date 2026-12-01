# nav2_rl

串马的 ROS 2 Humble 导航上位机。FAST-LIO 负责采集点云和里程计，small_gicp 用固定 PCD 重定位，Nav2 按采点生成的目标运行。门控后的速度发到 `/cmd_vel`，由 Primuus 策略主控接收并转换为 12 个关节目标。

## 构建

在 Ubuntu 22.04（可用 WSL）安装 ROS 2 Humble、colcon、rosdep、CMake 和 C/C++ 编译器。在本项目目录执行：

```bash
cd /home/zxy/nav2_rl
source /opt/ros/humble/setup.bash
rosdep install --from-paths lidar_ws/src --ignore-src --rosdistro humble --skip-keys small_gicp -r -y
sudo apt install python3-pil
bash run/build_ros2.sh --gicp
```

第一次构建会编译项目内的 Livox-SDK2，并下载固定版本的 small_gicp。内存紧张时用 `BUILD_JOBS=1 bash run/build_ros2.sh --gicp`。换电脑或目录后重新构建；运行脚本从当前项目加载 ROS 工作区。

## 开始使用

```bash
bash run/map_task_editor.sh competition
read -rp 'IMU 初始 Z（米）: ' imu_z
bash run/auto_nav.sh competition --imu-z "$imu_z" --check-only
bash run/auto_nav.sh competition --imu-z "$imu_z" --preview
```

保存启动区和普通导航任务后，`--check-only` 校验固定点云、二维地图、启动位姿与目标。`--preview` 启动定位和 RViz，由 Nav2 计算路线，输出可在 RViz 核对。完整的采图、GIMP 修图、采点和实车流程见 [地图与导航工作流](maps/README.md)。

预览通过后，按下面的实车顺序启动 Primuus 主控和自动导航。

## Primuus 强化学习部署

沿用附件 Primuus 的起立、IMU 和四路 Unitree GO-M8010-6 电机控制。默认策略为本地的 `policies/policy.pt`，与附件的 `policy_fl_270.pt` 一致。部署到小电脑时需单独复制该模型文件。Nav2 速度通过 ROS 发到策略主控，关节观测和动作转换沿用原模型配置。

### 部署与离线检查

ROS 2 Humble 需要 Python 3.10。复用 Primuus 原部署的 `~/.venvs/primuus-rl310`，或设置 `PRIMUUS_PYTHON` 指向已经装好 Torch、NumPy、PyYAML 和 pyserial 的 Python 3.10。MuJoCo 仿真另需 `mujoco`。换到 Jetson 后，用其本机解释器生成 ARM64 Python 绑定。

```bash
bash run/primuus.sh --build-sdk
bash run/primuus.sh --check-only
```

`--check-only` 检查集中参数、12 轴电机配置和 TorchScript 推理。两条命令均不会打开串口。下面的命令在独立 ROS 域内离线运行原模型及起立流程。

```bash
ROS_DOMAIN_ID=229 ROS_LOCALHOST_ONLY=1 bash run/primuus.sh --sim
```

在有图形环境时可加 `--sim-viewer`。同一仿真域内，`ros2 topic echo /rl/ready` 可观察是否已完成起立并进入策略闭环。

### 实车顺序

1. 用 `ls -l /dev/serial/by-id/` 核对 Primuus 的 IMU 和四路电机总线。机身 IMU 路径位于 [robot.yaml](lidar_ws/src/nav2_rl_bringup/config/robot.yaml) 的 `primuus_ros.imu_device`，四路电机映射保存在 [primuus_hardware_constants.yaml](primuus/config/real/primuus_hardware_constants.yaml)。确认实车总线与四腿的对应关系后，按原流程在已标注的启动区趴地摆正。
2. 在终端一启动策略主控。该命令会驱动真机执行起立。

   ```bash
   bash run/primuus.sh --allow-real-hardware
   ```

3. 等站稳后，在使用相同 `ROS_DOMAIN_ID` 的终端二启动导航。这里输入**站稳后 Livox 内部 IMU 在固定 PCD 中的 Z**，机身姿态策略使用的是独立的 YIS130。

   ```bash
   read -rp 'Livox IMU 初始 Z（米）: ' imu_z
   bash run/auto_nav.sh competition --imu-z "$imu_z"
   ```

`auto_nav.sh` 等待策略就绪，依次执行保存的普通导航目标。任务结束后策略进入零速站姿。策略终端按 `z` 软着陆，空格、`i`、`q` 或 `Ctrl+C` 急停。只查看 RViz 与路线时，使用 `auto_nav.sh --preview`。

| 话题 | 用法 |
|---|---|
| `/cmd_vel`，`geometry_msgs/msg/Twist` | `linear.x` 前后、`linear.y` 横移，单位 m/s。`angular.z` 转向，单位 rad/s。正值分别表示前进、左移、左转。 |
| `/rl/ready`，`std_msgs/msg/Bool` | 起立后待策略零速运行一段时间，电机和 IMU 状态正常才发送 `True`。软着陆或退出时撤销就绪。 |

速度输入超过 `0.25 s` 未更新时，Primuus 将目标速度设为零，沿用策略主控的速度斜率收步站定。前向上限采用原部署的 `0.55 m/s` 起步值，已同步到 Nav2 DWB 和速度门控。转向、横移及后退的控制范围可在 `robot.yaml` 查阅。DWB 会根据障碍、转弯和目标距离选择实际速度。

## 目录

- `lidar_ws/src/nav2_rl_bringup/` 提供传感器、定位适配、Nav2 和速度门控。运行参数集中在其 [robot.yaml](lidar_ws/src/nav2_rl_bringup/config/robot.yaml)，MID-360 网络单独在 [mid360_real.json](lidar_ws/src/nav2_rl_bringup/config/mid360_real.json)。
- `lidar_ws/src/nav2_rl_interfaces/` 提供 GICP 定位结果接口。`go2_real_localization` 与 `letsgo_path_planner` 提供重定位和全局路径规划。
- `primuus/` 保存 Primuus 主控、机身模型、实车配置和 Unitree SDK。
- `maps/competition/` 是本地地图与任务数据。随小电脑单独部署，提交代码时保留为本地文件。
