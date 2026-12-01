"""Run saved two-point navigation with real Nav2/GICP and a simulated base.

Run after sourcing run/environment.sh, in an isolated ROS domain (>= 190)
with ROS_LOCALHOST_ONLY=1. This test does not start the real sensor drivers.
Use --not-ready to exercise a backend that has not enabled motion.
Use --ready-drop to lose the readiness heartbeat during the first goal.
Use --preview to exercise the same route with planning only.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Bool, Header
from tf2_ros import TransformBroadcaster


ROOT = Path(__file__).resolve().parents[1]


def write_fixture(directory, points, targets):
    size = 160
    grid = np.full((size, size), 254, dtype=np.uint8)
    grid[:2, :] = grid[-2:, :] = grid[:, :2] = grid[:, -2:] = 0
    pgm = b'P5\n160 160\n255\n' + grid.tobytes()
    map_yaml = (b'image: map.pgm\nresolution: 0.05\norigin: [-4.0, -4.0, 0.0]\n'
                b'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    count = len(points)
    pcd = (f'VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
           f'WIDTH {count}\nHEIGHT 1\nPOINTS {count}\nDATA binary\n').encode()
    pcd += points.astype('<f4').tobytes()
    (directory / 'map.pgm').write_bytes(pgm)
    (directory / 'map.yaml').write_bytes(map_yaml)
    (directory / 'cloud.pcd').write_bytes(pcd)
    (directory / 'projection.json').write_text(json.dumps({
        'source': 'cloud.pcd',
        'source_sha256': hashlib.sha256(pcd).hexdigest(),
        'image_sha256': hashlib.sha256(pgm).hexdigest(),
        'yaml_sha256': hashlib.sha256(map_yaml).hexdigest(),
    }))
    binding = {'frame_id': 'map', 'map_fingerprint': hashlib.sha256(map_yaml + pgm).hexdigest()}
    goals = [{'x': x, 'y': y, 'yaw': yaw} for x, y, yaw in targets]
    project = json.dumps({
        **binding, 'version': 1, 'start_area': {'pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0}},
        'tasks': [{
            'id': 'test-segment', 'name': 'test-segment', 'type': 'nav',
            'entry': goals[0], 'exit': goals[1],
        }],
    }).encode()
    (directory / 'competition_tasks.json').write_bytes(project)
    (directory / 'nav2_goals.json').write_text(json.dumps({
        **binding, 'project_sha256': hashlib.sha256(project).hexdigest(), 'goals': goals,
    }))


class SimulatedBase(Node):
    def __init__(self, points, backend_ready):
        super().__init__('auto_navigation_test_base')
        self.points = points
        self.backend_ready = backend_ready
        self.ready = self.create_publisher(Bool, '/rl/ready', 1)
        self.odom = self.create_publisher(Odometry, '/Odometry', 10)
        self.cloud = self.create_publisher(PointCloud2, '/cloud_registered_body', 10)
        self.tf = TransformBroadcaster(self)
        self.velocity = Twist()
        self.velocity_time = time.monotonic()
        self.last_tick = self.velocity_time
        self.x = self.y = self.yaw = 0.0
        self.commands = 0
        self.lateral_commands = 0
        self.arrivals = {}
        self.goal_statuses = {}
        self.preview = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Twist, '/cmd_vel', self.receive_command, 10)
        self.create_subscription(
            GoalStatusArray, '/navigate_to_pose/_action/status', self.record_goal_status, latched,
        )
        self.create_subscription(NavPath, '/auto_nav/preview_path', self.record_preview, latched)
        self.create_timer(0.08, self.tick)

    def receive_command(self, msg):
        self.velocity = msg
        self.velocity_time = time.monotonic()
        if abs(msg.linear.x) + abs(msg.linear.y) + abs(msg.angular.z) > 0.01:
            self.commands += 1
        if abs(msg.linear.y) > 0.01:
            self.lateral_commands += 1

    def record_goal_status(self, msg):
        for goal in msg.status_list:
            goal_id = bytes(goal.goal_info.goal_id.uuid)
            self.goal_statuses[goal_id] = goal.status
            if goal.status == GoalStatus.STATUS_SUCCEEDED:
                self.arrivals.setdefault(goal_id, (self.x, self.y, self.yaw))

    def record_preview(self, msg):
        self.preview = msg

    def tick(self):
        now = time.monotonic()
        elapsed = now - self.last_tick
        self.last_tick = now
        if self.backend_ready is not None:
            self.ready.publish(Bool(data=self.backend_ready))
        if now - self.velocity_time <= 0.5:
            vx, vy, wz = self.velocity.linear.x, self.velocity.linear.y, self.velocity.angular.z
        else:
            vx = vy = wz = 0.0
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += elapsed * (c * vx - s * vy)
        self.y += elapsed * (s * vx + c * vy)
        self.yaw += elapsed * wz

        stamp = self.get_clock().now().to_msg()
        odom = Odometry(header=Header(stamp=stamp, frame_id='odom'), child_frame_id='livox_frame')
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = math.sin(self.yaw / 2)
        odom.pose.pose.orientation.w = math.cos(self.yaw / 2)
        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = wz
        self.odom.publish(odom)

        tf = TransformStamped(header=odom.header, child_frame_id=odom.child_frame_id)
        tf.transform.translation.x, tf.transform.translation.y = self.x, self.y
        tf.transform.rotation = odom.pose.pose.orientation
        self.tf.sendTransform(tf)

        # Fixed walls in map coordinates, observed relative to the moving sensor.
        dx, dy = self.points[:, 0] - self.x, self.points[:, 1] - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        body_points = np.column_stack((c * dx + s * dy, -s * dx + c * dy, self.points[:, 2]))
        self.cloud.publish(create_cloud_xyz32(Header(stamp=stamp, frame_id='livox_frame'), body_points))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--not-ready', action='store_true')
    modes.add_argument('--ready-drop', action='store_true')
    modes.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    if (int(os.environ.get('ROS_DOMAIN_ID', '0')) < 190
            or os.environ.get('ROS_LOCALHOST_ONLY') != '1'):
        raise RuntimeError('Set an isolated test domain and ROS_LOCALHOST_ONLY=1')

    angle = np.arange(720) * 2 * math.pi / 720
    c, s = np.cos(angle), np.sin(angle)
    distance = 3.9 / np.maximum(np.abs(c), np.abs(s))
    heights = (-0.2, 0.0, 0.25, 0.5)
    points = np.column_stack((np.repeat(distance * c, len(heights)),
                              np.repeat(distance * s, len(heights)), np.tile(heights, len(angle))))
    with tempfile.TemporaryDirectory(prefix='test_auto_nav_', dir=ROOT / 'maps') as path, \
            tempfile.TemporaryFile(mode='w+t') as log:
        fixture = Path(path)
        targets = ((0.75, 0.0, 0.0), (0.75, 0.65, 0.0))
        write_fixture(fixture, points, targets)
        profile = fixture / 'test_robot.yaml'
        profile.write_text(
            'auto_nav:\n  ros__parameters:\n'
            '    startup_timeout: 10.0\n'
            '    rl_ready_timeout: 0.5\n'
        )
        command = ['bash', 'run/auto_nav.sh', fixture.name, '--imu-z', '0', '--no-sensors',
                   '--no-rviz', '--params-file', str(profile)]
        if args.preview:
            command.append('--preview')
        run_mission(command, points, targets, log, args)


def spin_until(robot, process, predicate, timeout):
    deadline = time.monotonic() + timeout
    while not predicate() and process.poll() is None and time.monotonic() < deadline:
        rclpy.spin_once(robot, timeout_sec=0.08)
    return predicate()


def captured_log(log):
    return os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0).decode(errors='replace')


def assert_navigation_running(robot, process, log):
    assert process.poll() is None, captured_log(log)
    assert ('bt_navigator', '/') in robot.get_node_names_and_namespaces(), captured_log(log)


def check_preview(robot, process, targets, log):
    def full_preview():
        path = robot.preview
        if path is None or len(path.poses) < 3:
            return False
        final = path.poses[-1].pose.position
        return math.hypot(final.x - targets[-1][0], final.y - targets[-1][1]) <= 0.25

    assert spin_until(robot, process, full_preview, 45.0), captured_log(log)
    preview = robot.preview
    assert preview.header.frame_id == 'map', preview.header
    start = preview.poses[0].pose.position
    assert math.hypot(start.x, start.y) <= 0.25, start
    assert any(
        math.hypot(p.pose.position.x - targets[0][0], p.pose.position.y) <= 0.15
        for p in preview.poses[:-1]
    ), 'Preview misses the first goal'
    spin_until(robot, process, lambda: False, 2.0)
    assert_navigation_running(robot, process, log)
    assert not robot.goal_statuses and robot.commands == 0, captured_log(log)
    print('PASS: planning preview works without an RL readiness heartbeat or motion goal')


def check_not_ready(robot, process, log):
    assert spin_until(robot, process, lambda: process.poll() is not None, 45.0), captured_log(log)
    assert process.returncode == 1, captured_log(log)
    assert '/rl/ready=false' in captured_log(log), captured_log(log)
    assert not robot.goal_statuses and robot.commands == 0, captured_log(log)
    print('PASS: backend not ready; no goal was issued and velocity remained zero')


def check_feedback_loss(robot, process, log):
    assert spin_until(robot, process, lambda: robot.commands > 0, 45.0), captured_log(log)
    robot.backend_ready = None
    assert spin_until(robot, process, lambda: process.poll() is not None, 15.0), captured_log(log)
    assert process.returncode == 1, captured_log(log)
    assert '/rl/ready 就绪心跳超时' in captured_log(log), captured_log(log)
    assert len(robot.goal_statuses) == 1 and not robot.arrivals, robot.goal_statuses
    assert GoalStatus.STATUS_CANCELED in robot.goal_statuses.values(), robot.goal_statuses
    assert robot.velocity.linear.x == robot.velocity.linear.y == robot.velocity.angular.z == 0.0, captured_log(log)
    print('PASS: readiness heartbeat loss cancels the first goal, zeros velocity and stops the route')


def check_arrivals(robot, targets, log):
    assert robot.commands > 0 and robot.lateral_commands > 0, captured_log(log)
    assert len(robot.arrivals) == len(targets), (robot.arrivals, captured_log(log))
    for (target_x, target_y, target_yaw), (x, y, yaw) in zip(targets, robot.arrivals.values()):
        assert math.hypot(x - target_x, y - target_y) <= 0.30 and abs(yaw - target_yaw) <= 0.30, (x, y, yaw)
    print('PASS: saved start -> GICP -> Nav2 -> gated velocity -> ordered two-goal completion',
          list(robot.arrivals.values()))


def stop_test_process(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_mission(command, points, targets, log, args):
    rclpy.init()
    robot = SimulatedBase(points, None if args.preview else not args.not_ready)
    try:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if args.preview:
                check_preview(robot, process, targets, log)
            elif args.not_ready:
                check_not_ready(robot, process, log)
            elif args.ready_drop:
                check_feedback_loss(robot, process, log)
            else:
                spin_until(robot, process, lambda: process.poll() is not None, 60.0)
                assert process.returncode == 0, captured_log(log)
                check_arrivals(robot, targets, log)
        finally:
            stop_test_process(process)
    finally:
        robot.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
