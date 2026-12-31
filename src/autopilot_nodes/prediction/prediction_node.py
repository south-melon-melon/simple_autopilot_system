# -*- coding: utf-8 -*-
"""预测模块占位节点（第一版不实现有效预测）。

输入：
  /autopilot/world/objects  WorldObjects
  /autopilot/ego/state      EgoState
输出：
  /autopilot/prediction/objects  PredictionResult（objects 为空，result_valid=false，
                                  status=NOT_IMPLEMENTED）
  /autopilot/prediction/status   ModuleStatus（status=NOT_IMPLEMENTED）

规则见 docs/模块化ROS2自动驾驶系统重构任务.md 第 10 节：
- 进程可独立启动，没有输入时不崩溃；
- 有输入时也发布空预测集合与 NOT_IMPLEMENTED；
- 明确发布 session_id 与 reason；
- 规划不依赖预测结果，也不得把空预测误当成“所有目标未来轨迹为空”。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import time

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from autopilot_msgs.msg import (EgoState, WorldObjects, PredictionResult, ModuleStatus)

from ..common import config as ap_config
from ..common.config import stamp_ns, set_stamp
from ..common.metrics import JsonlWriter
from ..common.meta import (new_session_id, fill_meta, make_module_status,
                   STATUS_NOT_IMPLEMENTED)

TOPIC_EGO = '/autopilot/ego/state'
TOPIC_WORLD_OBJECTS = '/autopilot/world/objects'
TOPIC_PREDICTION_OBJECTS = '/autopilot/prediction/objects'
TOPIC_PREDICTION_STATUS = '/autopilot/prediction/status'

REASON = 'prediction not implemented in first version'


class PredictionNode(Node):
    def __init__(self, cfg):
        super().__init__('autopilot_prediction')
        self.cfg = cfg
        self.source_id = str(cfg['system'].get('data_source', 'phone'))
        self.session_id = new_session_id()
        self.ego_msg = None
        self.world_msg = None
        self.last_world_session = None
        self.segment_id = 0
        self.frame_index = 0
        self.n_out = 0
        self.metrics = JsonlWriter('prediction')
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=20)
        qos_out = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub_objects = self.create_publisher(PredictionResult, TOPIC_PREDICTION_OBJECTS, qos_out)
        self.pub_status = self.create_publisher(ModuleStatus, TOPIC_PREDICTION_STATUS, qos_out)
        self.create_subscription(WorldObjects, TOPIC_WORLD_OBJECTS, self._on_world, qos)
        self.create_subscription(EgoState, TOPIC_EGO, self._on_ego, qos)
        self.timer = self.create_timer(0.2, self._on_timer)
        self._publish_result(self.get_clock().now().nanoseconds, 'init')

    def _on_ego(self, msg):
        self.ego_msg = msg

    def _on_world(self, msg):
        self.world_msg = msg
        self.segment_id = int(msg.segment_id)
        self.frame_index = int(msg.frame_index)
        self._publish_result(self.get_clock().now().nanoseconds, 'world')

    def _on_timer(self):
        # 无输入时也周期发布明确状态，避免下游只看到“没有预测话题”
        self._publish_result(self.get_clock().now().nanoseconds, 'timer')

    def _publish_result(self, out_ns, trigger):
        t0 = time.perf_counter_ns()
        w = self.world_msg
        msg = PredictionResult()
        stamp_ns_used = int(out_ns)
        world_sid = 0
        world_frame = int(self.frame_index)
        input_ns = int(out_ns)
        in_stamps = []
        in_ages = []
        if w is not None:
            stamp_ns_used = int(w.header.stamp.sec) * 1_000_000_000 + int(w.header.stamp.nanosec)
            input_ns = int(w.input_stamp.sec) * 1_000_000_000 + int(w.input_stamp.nanosec)
            world_sid = int(w.session_id)
            world_frame = int(w.frame_index)
            age = max(0.0, (int(out_ns) - input_ns) * 1e-9)
            in_stamps = [input_ns, int(out_ns)]
            in_ages = [age, -1.0]
            status = STATUS_NOT_IMPLEMENTED
            reason = REASON
        else:
            in_stamps = [int(out_ns), int(out_ns)]
            in_ages = [-1.0, -1.0]
            status = STATUS_NOT_IMPLEMENTED
            reason = REASON + '; waiting for world objects'
        if self.ego_msg is not None:
            in_stamps[1] = stamp_ns(self.ego_msg)
            in_ages[1] = max(0.0, (int(out_ns) - in_stamps[1]) * 1e-9)
        set_stamp(msg, stamp_ns_used)
        msg.header.frame_id = 'world'
        fill_meta(msg, self.session_id, self.segment_id, False, status, reason,
                  input_ns, out_ns, (time.perf_counter_ns() - t0) / 1e6,
                  source_id=self.source_id, frame_index=world_frame)
        msg.world_session_id = world_sid
        msg.objects = []
        self.pub_objects.publish(msg)

        st = make_module_status(
            'prediction', self.source_id, self.session_id, self.segment_id, world_frame,
            False, status, reason, input_ns if w is not None else out_ns, out_ns,
            (time.perf_counter_ns() - t0) / 1e6,
            input_names=['world_objects', 'ego'],
            input_stamps=in_stamps,
            input_ages=in_ages,
            detail='trigger=%s objects=0 not_implemented=1' % str(trigger))
        self.pub_status.publish(st)
        self.n_out += 1
        self.metrics.write(dict(event='prediction', seq=self.n_out, stamp_ns=int(out_ns),
                                trigger=str(trigger), valid=False, status=status,
                                n_objects=0, world_session=world_sid))


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(PredictionNode, cfg, ros_args)


if __name__ == '__main__':
    main()
