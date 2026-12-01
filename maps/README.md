# 建图、采点与导航

命令在 `/home/zxy/nav2_rl` 执行。首次部署先按 [主项目说明](../README.md) 构建。用 `trial` 代表新地图名，各步骤使用同一名称。已有比赛地图时可以直接从采点开始。

## 1. 采集并保存点云

终端一启动建图。让雷达在开阔平地静止初始化，再扫完整场地。

```bash
bash run/mapping.sh trial
```

保持建图运行，终端二保存。看到保存成功后关闭终端一。

```bash
bash run/save_map.sh trial
```

点云保存为 `maps/trial/cloud.pcd`。需要重新采集时使用新地图名。

## 2. 生成二维地图

```bash
bash run/map_to_2d.sh trial --auto-ground
```

生成 `map.pgm`、`map.yaml`、`projection.json`。按串马验证后的能力选单级高度 `--max-step`（米）和坡度 `--max-slope`（度）。需要先看自动估算结果时配合 `--estimate-only`。有散点可使用 `--radius-outlier 0.10`，额外依赖 `python3-scipy`。裁剪范围可通过 `--bounds XMIN YMIN XMAX YMAX` 指定，场地坐标沿用原点云。

### GIMP 修图和导入

保持地图尺寸和像素位置，用铅笔修改。近白 `FEFEFE` 为可通行，黑 `000000` 为障碍，灰 `CDCDCD` 为未知。另存 `map_edited.pgm`，选择原始二进制 PGM。以下是 WSL 中 Windows 桌面上的示例路径：

```bash
/usr/bin/python3 run/import_map_image.py trial /mnt/c/Users/22512/Desktop/map_edited.pgm
```

更新地图后，重新打开编辑器，复核位置并保存与新地图匹配的工程。

## 3. 采点并保存任务

```bash
bash run/map_task_editor.sh trial
```

已有比赛地图可使用 `bash run/map_task_editor.sh competition`。在浏览器标记启动区的位置和朝向，再设置各段入口与出口并排序。按串马实际步态占地检查净空。点击「保存任务工程」，保存 `competition_tasks.json`。全部是普通导航且点位通过静态检查时，同时生成 `nav2_goals.json`。工程当前不可导出时，服务模式会清理旧目标。详细操作见 [任务编辑器](../tools/map_task_editor/README.md)。

## 4. 校验、预览和实车运行

把串马放在标好的启动区，朝向与采点一致。在 `lidar_ws/src/nav2_rl_bringup/config/robot.yaml` 中核对实测的 `nav_adapter.livox_to_base_xyz` 和 `livox_to_base_yaw`。迁移保留了原工程的安装参数起点，需要按串马重新校准。先检查比赛地图+任务的绑定和位姿初猜：

```bash
read -rp 'IMU 初始 Z（米）: ' imu_z
bash run/auto_nav.sh competition --imu-z "$imu_z" --check-only
bash run/auto_nav.sh competition --imu-z "$imu_z" --preview
```

在 RViz 核对固定 PCD、实时配准点云、串马位姿和 `Route Preview`。`--preview` 只计算路径。退出预览后，按 [Primuus 真机启动流程](../README.md#实车顺序) 在另一终端执行 `bash run/primuus.sh --allow-real-hardware`。等待串马起立站稳，再用站稳后 Livox IMU 的 Z 初始化导航：

```bash
bash run/auto_nav.sh competition --imu-z "$imu_z"
```

如需单独检查重定位和 Nav2，使用 `bash run/navigation_gicp.sh competition --imu-z "$imu_z"`。需要时在已加载本项目环境的另一终端用 `ros2 topic echo /gicp/status` 或 `ros2 topic echo /cmd_vel` 查看状态和速度。

`--imu-z` 是启动时雷达 IMU 在固定 PCD 坐标系中的高度。水平启动台上可用「台面在 PCD 中的 Z + IMU 相对台面的垂直高度」。沿用同一份 PCD 且站姿相同时，12 厘米台面的种子相对平地提高 `0.12 m`。

`maps/competition/` 已有独立的点云、地图、任务工程和目标文件副本。换电脑时成套同步；代码仓库保留本说明，场地地图和目标保留在部署端。
