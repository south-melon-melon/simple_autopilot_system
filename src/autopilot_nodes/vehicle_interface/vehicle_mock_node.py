# -*- coding: utf-8 -*-
"""mock 车辆节点：运动学自行车模型，按控制指令更新自车状态。

订阅 /autopilot/control/command，发布 /autopilot/ego/vehicle（EgoState，source=1）。
加速度由踏板模型反解：a = gain(v) * (throttle - th0(v)) - brake * brake_gain，
与 controller.py 的踏板反解互逆，再经一阶滞后。控制指令超过 system.stale_s 未更新时按驻车制动处理。
第一期不接实车接口；实车接入后由车辆接口节点替换本节点，话题与消息不变。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import math

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from autopilot_msgs.msg import ControlCommand, EgoState

from ..common import config as ap_config
from ..common.geometry import wrap_angle
from ..common.meta import new_session_id

TOPIC_CONTROL = '/autopilot/control/command'
TOPIC_EGO_VEHICLE = '/autopilot/ego/vehicle'
TOPIC_VEHICLE_STATUS = '/autopilot/vehicle/status'


class VehicleMockNode(Node):
    def __init__(self, cfg):
        super().__init__('autopilot_vehicle_mock')
        vc = cfg['vehicle']
        self.lg = cfg['control']['long']
        self.L = float(cfg['control']['wheelbase'])
        self.hz = float(cfg['system']['vehicle_hz'])
        self.stale_ns = float(cfg['system']['stale_s']) * 1e9
        self.a_tau = float(vc['a_lag_tau'])
        self.s_tau = float(vc['steer_lag_tau'])
        self.x = float(vc['x0'])
        self.y = float(vc['y0'])
        self.heading = math.radians(float(vc['heading0_deg']))
        self.v = float(vc['v0'])
        self.a = 0.0
        self.delta = 0.0
        self.cmd = None
        self.cmd_t = 0
        self.session_id = new_session_id()
        self.frame_index = 0
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=20)
        self.pub = self.create_publisher(EgoState, TOPIC_EGO_VEHICLE, qos)
        self.pub_status = self.create_publisher(EgoState, TOPIC_VEHICLE_STATUS, qos)
        self.create_subscription(ControlCommand, TOPIC_CONTROL, self._on_cmd, qos)
        self.timer = self.create_timer(1.0 / self.hz, self._on_timer)

    def _on_cmd(self, msg):
        self.cmd = msg
        self.cmd_t = self.get_clock().now().nanoseconds

    def _on_timer(self):
        dt = 1.0 / self.hz
        now = self.get_clock().now().nanoseconds
        cmd = self.cmd
        if cmd is None or now - self.cmd_t > self.stale_ns:
            throttle, brake, delta_cmd = 0.0, float(self.lg['hold_brake']), 0.0
        else:
            throttle, brake, delta_cmd = float(cmd.throttle), float(cmd.brake), float(cmd.delta_deg)
        lg = self.lg
        pm = lg.get('pedal_model') or lg
        v = self.v
        gain = max(float(pm['throttle_gain_v']) * v + float(pm['throttle_gain_0']), 1.0)
        th0 = float(pm['th_hold_slope']) * v + float(pm['th_hold_0'])
        a_target = gain * (throttle - th0) - brake * float(pm['brake_gain'])
        self.a += (a_target - self.a) * min(1.0, dt / (self.a_tau + dt))
        self.v = max(0.0, v + self.a * dt)
        self.delta += (delta_cmd - self.delta) * min(1.0, dt / (self.s_tau + dt))
        yaw_rate = self.v * math.tan(math.radians(self.delta)) / self.L
        self.heading = wrap_angle(self.heading + yaw_rate * dt)
        self.x += self.v * math.cos(self.heading) * dt
        self.y += self.v * math.sin(self.heading) * dt

        out = EgoState()
        out.header.stamp.sec = int(now // 1_000_000_000)
        out.header.stamp.nanosec = int(now % 1_000_000_000)
        out.header.frame_id = 'ego'
        out.v_long = float(self.v)
        out.v_lat = 0.0
        out.yaw_rate = float(yaw_rate)
        out.heading = float(self.heading)
        out.x = float(self.x)
        out.y = float(self.y)
        out.steer_deg = float(self.delta)
        out.source = 1
        out.valid = True
        self.frame_index += 1
        out.session_id = int(self.session_id & 0xFFFFFFFFFFFFFFFF)
        out.source_id = 'mock'
        out.frame_index = int(self.frame_index)
        out.segment_id = 0
        self.pub.publish(out)
        # vehicle_interface 执行端状态反馈话题（第一版与 EgoState 同字段，表示执行端实际状态）
        self.pub_status.publish(out)


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(VehicleMockNode, cfg, ros_args)


if __name__ == '__main__':
    main()
