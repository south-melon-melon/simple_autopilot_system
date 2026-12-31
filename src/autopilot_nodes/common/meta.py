# -*- coding: utf-8 -*-
"""消息元数据公共工具：运行会话 ID、状态字段填充与标准诊断输出。

规则见 docs/模块化ROS2自动驾驶系统重构任务.md：
- session_id 在模块进程每次启动时由时间与随机数生成，重启后必然变化；
- segment_id 来自数据段的连续编号，片段切换或时间倒退时变化；
- 原始观测时间放 header.stamp / input_stamp，结果生成时间放 output_stamp；
- 模块状态统一用 ModuleStatus 与 diagnostic_msgs/DiagnosticArray。
"""
import random
import time

from autopilot_msgs.msg import ModuleStatus

STATUS_INITIALIZING = 'INITIALIZING'
STATUS_WAITING_INPUT = 'WAITING_INPUT'
STATUS_RUNNING = 'RUNNING'
STATUS_DEGRADED = 'DEGRADED'
STATUS_ERROR = 'ERROR'
STATUS_NOT_IMPLEMENTED = 'NOT_IMPLEMENTED'


def new_session_id():
    """进程启动时生成一次；取 48 位时间微秒与随机数，避免同一毫秒内重启碰撞。"""
    t = time.time_ns() // 1000
    return ((t & 0xFFFFFFFFFFFF) << 16) | (random.getrandbits(16) & 0xFFFF)


def stamp_from_ns(msg, t_ns):
    sec = int(t_ns // 1_000_000_000)
    nsec = int(t_ns % 1_000_000_000)
    msg.sec = sec
    msg.nanosec = nsec


def make_stamp(t_ns):
    """构造 builtin_interfaces/Time，供消息体内时间字段使用。"""
    from builtin_interfaces.msg import Time
    t = Time()
    stamp_from_ns(t, int(t_ns))
    return t


def fill_meta(msg, session_id, segment_id, result_valid, status, reason,
              input_ns, output_ns, compute_ms, source_id=None, frame_index=None):
    """给带统一元数据字段的消息填入会话、有效性、状态与时间信息。"""
    if hasattr(msg, 'session_id'):
        msg.session_id = int(session_id) & 0xFFFFFFFFFFFFFFFF
    if hasattr(msg, 'segment_id'):
        msg.segment_id = int(segment_id or 0)
    if hasattr(msg, 'result_valid'):
        msg.result_valid = bool(result_valid)
    if hasattr(msg, 'status') and status is not None:
        msg.status = str(status)
    if hasattr(msg, 'reason') and reason is not None:
        msg.reason = str(reason)
    if hasattr(msg, 'input_stamp'):
        msg.input_stamp = make_stamp(input_ns)
    if hasattr(msg, 'output_stamp'):
        msg.output_stamp = make_stamp(output_ns)
    if hasattr(msg, 'compute_ms'):
        msg.compute_ms = float(compute_ms)
    if source_id is not None and hasattr(msg, 'source_id'):
        msg.source_id = str(source_id)
    if frame_index is not None and hasattr(msg, 'frame_index'):
        msg.frame_index = int(frame_index)
    return msg


def make_module_status(module, source_id, session_id, segment_id, frame_index,
                       result_valid, status, reason, input_ns, output_ns, compute_ms,
                       input_names=None, input_stamps=None, input_ages=None, detail=''):
    """构造 ModuleStatus；header.stamp 为状态生成时刻，input_stamp 为最新输入时间。"""
    from .config import set_stamp
    st = ModuleStatus()
    set_stamp(st, int(output_ns))
    st.header.frame_id = 'world'
    st.module = str(module)
    st.source_id = str(source_id or '')
    st.session_id = int(session_id) & 0xFFFFFFFFFFFFFFFF
    st.segment_id = int(segment_id or 0)
    st.frame_index = int(frame_index or 0)
    st.result_valid = bool(result_valid)
    st.status = str(status)
    st.reason = str(reason or '')
    st.input_stamp = make_stamp(input_ns if input_ns is not None else output_ns)
    st.output_stamp = make_stamp(output_ns)
    st.compute_ms = float(compute_ms)
    st.input_names = [str(n) for n in (input_names or [])]
    st.input_stamps = [make_stamp(s) for s in (input_stamps or [])]
    st.input_ages = [float(a if a is not None else -1.0) for a in (input_ages or [])]
    st.detail = str(detail or '')
    return st


def diagnostic_array(stamp_ns, statuses, source_id=None):
    """把若干模块状态汇总成 diagnostic_msgs/DiagnosticArray。

    statuses: 可迭代的 (module, level, message, kv dict)。
    level: 0 OK, 1 WARN, 2 ERROR, 3 STALE。
    """
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
    from .config import set_stamp
    arr = DiagnosticArray()
    set_stamp(arr, int(stamp_ns))
    arr.header.frame_id = 'world'
    for module, level, message, kv in statuses:
        ds = DiagnosticStatus()
        ds.name = str(module)
        ds.level = bytes([int(level)])[0]
        ds.message = str(message)
        ds.hardware_id = str(source_id or '')
        ds.values = []
        for k, v in sorted((kv or {}).items()):
            item = KeyValue()
            item.key = str(k)
            item.value = str(v)
            ds.values.append(item)
        arr.status.append(ds)
    return arr


def ros_now_ns(node):
    """返回节点时钟当前时间（ROS 时间，ns）。"""
    return int(node.get_clock().now().nanoseconds)
