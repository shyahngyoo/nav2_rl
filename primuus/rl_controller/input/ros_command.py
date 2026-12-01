"""ROS velocity input and readiness reporting for the Primuus policy loop."""

from __future__ import annotations

import math
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool

_ZERO_VELOCITY = (0.0, 0.0, 0.0)


class RosVelocityInput:
    """Consume planar velocities and report readiness from the control thread."""

    def __init__(
        self, command_topic: str, ready_topic: str, command_timeout: float, ready_hz: float,
    ) -> None:
        if not all(math.isfinite(value) and value > 0.0 for value in (command_timeout, ready_hz)):
            raise ValueError('ROS command timeout and readiness rate must be finite and positive')

        self._command_timeout = command_timeout
        self._ready_period = 1.0 / ready_hz
        self._last_command = _ZERO_VELOCITY
        self._last_command_at = -math.inf
        self._last_poll_at = -math.inf
        self._last_ready_at = -math.inf
        self._ready = None
        self._subscription = None
        self._closed = False
        self._context = Context()
        self._node = None
        self._executor = None

        try:
            rclpy.init(args=[], context=self._context, signal_handler_options=SignalHandlerOptions.NO)
            self._node = rclpy.create_node('primuus_policy', context=self._context)
            self._command_topic = self._node.resolve_topic_name(command_topic)
            self._publisher = self._node.create_publisher(Bool, ready_topic, 1)
            self._executor = SingleThreadedExecutor(context=self._context)
            self._executor.add_node(self._node)
        except BaseException:
            self._shutdown()
            raise

    def activate(self) -> None:
        """Only retain commands received by the subscription for this activation."""
        self._deactivate()
        self._subscription = self._node.create_subscription(Twist, self._command_topic, self._receive, 1)
        self._last_poll_at = time.monotonic()

    def _deactivate(self) -> None:
        self._last_command = _ZERO_VELOCITY
        self._last_command_at = -math.inf
        if self._subscription is not None:
            self._node.destroy_subscription(self._subscription)
            self._subscription = None

    def _receive(self, message: Twist) -> None:
        velocity = (message.linear.x, message.linear.y, message.angular.z)
        if all(math.isfinite(component) for component in velocity):
            self._last_command = velocity
            self._last_command_at = time.monotonic()
        else:
            self._last_command = _ZERO_VELOCITY
            self._last_command_at = -math.inf

    def poll(self) -> None:
        if self._subscription is None:
            return
        now = time.monotonic()
        if now - self._last_poll_at >= self._command_timeout:
            # Twist has no stamp. Drop the queued sample after a stalled policy
            # loop so it cannot be mistaken for a freshly received command.
            self.activate()
            return
        self._last_poll_at = now
        self._executor.spin_once(timeout_sec=0.0)

    def command(self) -> tuple[float, float, float]:
        if time.monotonic() - self._last_command_at >= self._command_timeout:
            return _ZERO_VELOCITY
        return self._last_command

    def report_ready(self, ready: bool) -> None:
        if not ready:
            self._deactivate()
        ready = bool(ready and self._subscription is not None)
        now = time.monotonic()
        if ready != self._ready or now - self._last_ready_at >= self._ready_period:
            self._publisher.publish(Bool(data=ready))
            self._ready = ready
            self._last_ready_at = now

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._deactivate()
            if self._context.ok():
                self._publisher.publish(Bool(data=False))
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        try:
            if self._executor is not None:
                self._executor.shutdown()
        finally:
            try:
                if self._node is not None:
                    self._node.destroy_node()
            finally:
                self._context.try_shutdown()
