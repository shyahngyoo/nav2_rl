"""Linux 上 Primuus 电机工具共用的跨进程串口所有权。"""
from contextlib import contextmanager
import errno
import os
import socket
import threading

from .base import BackendCommunicationError


_current = threading.local()
_ADDRESS = '\0primuus-FTC2XCKY-motors'


def _claim():
    lock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        lock.bind(_ADDRESS)
    except OSError as exc:
        lock.close()
        if exc.errno == errno.EADDRINUSE:
            raise RuntimeError('电机正在由另一映射或主控会话使用') from exc
        raise
    return lock


@contextmanager
def motor_session():
    """一个完整的硬件操作持锁，覆盖扫描和重新开口之间的间隙。"""
    with _claim() as owner:
        _current.pid = os.getpid()
        _current.owner = owner
        _current.ports = None
        try:
            yield
        finally:
            _current.owner = _current.ports = None


def acquire_motor_ports():
    """由后端持有至实际关口；独立调用后端时也须争用同一把锁。"""
    owner = getattr(_current, 'owner', None)
    if owner is None or _current.pid != os.getpid():
        return _claim()
    if _current.ports is not None and _current.ports.fileno() >= 0:
        raise RuntimeError('当前电机会话中已有打开的串口')
    # 保持同一内核锁，即使外层会话先结束，未关口的后端仍独占。
    _current.ports = owner.dup()
    return _current.ports


def release_motor_ports(ports, lease):
    """关口成功后释放所有权。保留关闭失败的端口以便重试。"""
    errors = []
    for name in list(ports):
        try:
            close = getattr(ports[name], 'close', None)
            if callable(close):
                close()
            del close
            del ports[name]  # Unitree 原生绑定由析构函数关口
        except Exception as exc:
            errors.append(f'{name}: {exc}')
    if errors:
        raise BackendCommunicationError('Motor port close failed: ' + ' | '.join(errors))
    if lease is not None:
        lease.close()
