# -*- coding: utf-8 -*-
"""诊断汇总节点：订阅各模块状态与控制/规划话题，汇总发布 /autopilot/diagnostics。

消息类型 diagnostic_msgs/DiagnosticArray。各模块状态来自 ModuleStatus 话题，
控制/规划/自车状态以消息年龄和有效性映射为 OK/WARN/ERROR/STALE，供 Foxglove 与人工检查。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import time

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from autopilot_msgs.msg import (ModuleStatus, EgoState, PlanState, ControlCommand,
                                WorldObjects)
from sensor_msgs.msg import Image

from ..common import config as ap_config
from ..common.config import stamp_ns, set_stamp
from ..common.meta import new_session_id

TOPIC_DIAGNOSTICS = '/autopilot/diagnostics'
TOPIC_WORLD_STATUS = '/autopilot/world/status'
TOPIC_PREDICTION_STATUS = '/autopilot/prediction/status'
TOPIC_SAFETY_STATUS = '/autopilot/safety/status'
TOPIC_EGO = '/autopilot/ego/state'
TOPIC_PLAN = '/autopilot/plan/state'
TOPIC_CONTROL = '/autopilot/control/command'
TOPIC_VEHICLE_MODULE_STATUS = '/autopilot/vehicle/module_status'


class DiagnosticNode(Node):
    def __init__(self, cfg):
        super().__init__('autopilot_diagnostics')
        self.cfg = cfg
        self.source_id = str(cfg['system'].get('data_source', 'phone'))
        self.session_id = new_session_id()
        self.stale_ns = float(cfg['system'].get('stale_s', 0.5)) * 1e9
        self.last = {}
        self.received = {}
        self.metrics = None
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=20)
        qos_out = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub = self.create_publisher(DiagnosticArray, TOPIC_DIAGNOSTICS, qos_out)
        self.create_subscription(ModuleStatus, TOPIC_WORLD_STATUS,
                                 lambda m: self._on_status('world_model', m), qos)
        self.create_subscription(ModuleStatus, TOPIC_PREDICTION_STATUS,
                                 lambda m: self._on_status('prediction', m), qos)
        self.create_subscription(ModuleStatus, TOPIC_SAFETY_STATUS,
                                 lambda m: self._on_status('safety', m), qos)
        self.create_subscription(EgoState, TOPIC_EGO, lambda m: self._on_raw('localization', m), qos)
        self.create_subscription(WorldObjects, '/autopilot/world/objects',
                                 lambda m: self._on_raw('world_objects', m), qos)
        self.create_subscription(PlanState, TOPIC_PLAN, lambda m: self._on_raw('planning', m), qos)
        self.create_subscription(ControlCommand, TOPIC_CONTROL,
                                 lambda m: self._on_raw('control', m), qos)
        self.create_subscription(ModuleStatus, TOPIC_VEHICLE_MODULE_STATUS,
                                 lambda m: self._on_status(str(m.module) or 'vehicle', m), qos)
        self.create_subscription(Image, ap_config.camera_topic(cfg), lambda m: self._on_raw('camera', m),
                                 ap_config.camera_qos(cfg, depth=qos.depth))
        self.timer = self.create_timer(0.5, self._on_timer)

    def _on_status(self, module, msg):
        self.last[module] = msg
        self.received[module] = time.perf_counter_ns()
        self._check(msg)

    def _on_raw(self, module, msg):
        self.last[module] = msg
        self.received[module] = time.perf_counter_ns()
        self._check(msg)

    def _check(self, msg):
        try:
            if msg.__class__.__name__ == 'ModuleStatus':
                return bool(msg.result_valid)
            if hasattr(msg, 'valid') and msg.__class__.__name__ == 'EgoState':
                return bool(msg.valid)
            if hasattr(msg, 'result_valid'):
                return bool(msg.result_valid)
            if msg.__class__.__name__ == 'PlanState':
                return bool(msg.valid)
            if msg.__class__.__name__ == 'ControlCommand':
                return not bool(msg.vetoed)
            return True
        except Exception:
            return True

    def _on_timer(self):
        now_ns = int(self.get_clock().now().nanoseconds)
        now_mono = time.perf_counter_ns()
        arr = DiagnosticArray()
        set_stamp(arr, now_ns)
        arr.header.frame_id = 'diagnostics'
        arr.header.stamp.sec = int(now_ns // 1_000_000_000)
        arr.header.stamp.nanosec = int(now_ns % 1_000_000_000)
        items = []

        def add(name, level, message, kv):
            ds = DiagnosticStatus()
            ds.name = name
            # octet 字段在 rosidl Python 绑定中是字节（b'\x00'）；bytes([n])[0] 在跨进程传回时
            # 会保持为长度 1 的 bytes 而非 int，先按 int 赋值，再由绑定自行转成内部表示
            ds.level = int(level)
            ds.message = str(message)
            ds.hardware_id = self.source_id
            for k, v in sorted((kv or {}).items()):
                item = KeyValue()
                item.key = str(k)
                item.value = str(v)
                ds.values.append(item)
            items.append(ds)

        for module, label in (('world_model', 'world_model'),
                              ('prediction', 'prediction'),
                              ('safety', 'safety')):
            msg = self.last.get(module)
            if msg is None:
                add(label, 3, 'no status received', {})
                continue
            recv = self.received.get(module)
            age = (now_mono - recv) * 1e-9 if recv is not None else 99.0
            status = str(msg.status)
            level = 0 if status == 'RUNNING' else (1 if status == 'DEGRADED' else
                                                   (3 if status == 'WAITING_INPUT' else 1))
            if age > float(self.cfg['system'].get('stale_s', 0.5)):
                level = max(level, 3)
            kv = {'module': msg.module, 'status': status, 'valid': bool(msg.result_valid),
                  'session_id': int(msg.session_id), 'segment_id': int(msg.segment_id),
                  'frame_index': int(msg.frame_index), 'reason': str(msg.reason),
                  'compute_ms': round(float(msg.compute_ms), 2)}
            if hasattr(msg, 'input_names'):
                for n, a in zip(msg.input_names, msg.input_ages):
                    kv['age_' + str(n)] = round(float(a), 3) if float(a) >= 0 else -1
            if hasattr(msg, 'detail') and msg.detail:
                kv['detail'] = str(msg.detail)
            add(label, level, status, kv)

        for module, label in (('localization', 'localization'), ('world_objects', 'world_objects'),
                              ('planning', 'planning'), ('control', 'control'),
                              ('camera', 'camera')):
            msg = self.last.get(module)
            if msg is None:
                add(label, 3, 'no message received', {})
                continue
            recv = self.received.get(module)
            age = (now_mono - recv) * 1e-9 if recv is not None else 99.0
            msg_ts = None
            try:
                msg_ts = stamp_ns(msg)
            except Exception:
                msg_ts = None
            ok = self._check(msg)
            level = 0 if ok else 1
            if age > float(self.cfg['system'].get('stale_s', 0.5)):
                level = 3
            kv = {'age_s': round(age, 3), 'valid': bool(ok)}
            if msg_ts is not None:
                kv['msg_age_s'] = round(max(0.0, (now_ns - msg_ts) * 1e-9), 3)
            if hasattr(msg, 'session_id'):
                kv['session_id'] = int(msg.session_id)
            if hasattr(msg, 'segment_id'):
                kv['segment_id'] = int(msg.segment_id)
            if hasattr(msg, 'mode'):
                try:
                    kv['mode'] = int(msg.mode)
                except Exception:
                    pass
            if hasattr(msg, 'vetoed'):
                kv['vetoed'] = bool(msg.vetoed)
                kv['veto_reason'] = str(msg.veto_reason)
            add(label, level, 'stale' if level == 3 else ('ok' if level == 0 else 'invalid'), kv)

        for ds in items:
            arr.status.append(ds)
        self.pub.publish(arr)


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(DiagnosticNode, cfg, ros_args)


if __name__ == '__main__':
    main()
