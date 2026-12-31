# -*- coding: utf-8 -*-
"""自车状态节点：把手机 IMU/INS 或车辆接口的状态统一发布为 /autopilot/ego/state。

system.ego_source = phone：
  订阅 /phone/imu/data（100 Hz）与 /phone/localization/ins（50 Hz）。INS 给出 GCJ-02 经纬度、
  北向与东向速度、北偏东顺时针航向；角速度取手机陀螺，按 mount_R 转到 ego FLU（x 前、y 左、z 上）；位置为以第一条
  INS 定位为原点的本地东-北坐标。INS 状态为 3（无定位递推）时 valid 置假。
system.ego_source = vehicle：
  转发 /autopilot/ego/vehicle。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import math

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Imu
from phone_msgs.msg import InsState
from autopilot_msgs.msg import EgoState

from ..common import config as ap_config
from ..common.config import stamp_ns, set_stamp
from ..common.meta import new_session_id

EARTH_R = 6378137.0
D2R = math.pi / 180.0

TOPIC_IMU = '/phone/imu/data'
TOPIC_INS = '/phone/localization/ins'
TOPIC_EGO = '/autopilot/ego/state'
TOPIC_EGO_VEHICLE = '/autopilot/ego/vehicle'


class EgoNode(Node):
    def __init__(self, cfg):
        super().__init__('autopilot_ego')
        self.source = str(cfg['system'].get('ego_source', 'vehicle'))
        self.source_id = str(cfg['system'].get('data_source', 'phone'))
        self.session_id = new_session_id()
        self.frame_index = 0
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=20)
        self.pub = self.create_publisher(EgoState, TOPIC_EGO, qos)
        if self.source == 'vehicle':
            self.create_subscription(EgoState, TOPIC_EGO_VEHICLE, self._on_vehicle, qos)
            return
        pc = cfg['ego']['phone']
        self.R = np.asarray(pc['mount_R'], float)
        self.status_ok = set(int(s) for s in pc['ins_status_ok'])
        self.imu_timeout_ns = float(pc['imu_timeout_s']) * 1e9
        self.gyro = None
        self.gyro_t = None
        self.lat0 = None
        self.lon0 = None
        self.n_warn = 0
        self.create_subscription(Imu, TOPIC_IMU, self._on_imu, qos)
        self.create_subscription(InsState, TOPIC_INS, self._on_ins, qos)

    def _on_vehicle(self, msg):
        msg.header.frame_id = 'ego'
        # 车辆接口/样例节点的会话号由上游消息保留；仅缺失时补数据源标识
        if not getattr(msg, 'source_id', ''):
            msg.source_id = self.source_id
        self.pub.publish(msg)

    def _on_imu(self, msg):
        g = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], float)
        self.gyro = self.R @ g
        self.gyro_t = stamp_ns(msg)

    def _on_ins(self, msg):
        t_ns = stamp_ns(msg)
        th = float(msg.heading_deg) * D2R
        ve, vn = float(msg.v_east_mps), float(msg.v_north_mps)
        imu_ok = self.gyro_t is not None and abs(t_ns - self.gyro_t) <= self.imu_timeout_ns
        if self.lat0 is None:
            self.lat0, self.lon0 = float(msg.latitude), float(msg.longitude)
        out = EgoState()
        set_stamp(out, t_ns)
        out.header.frame_id = 'ego'
        # EgoState FLU：v_long 沿车头（前为正），v_lat 向左为正；heading 为从 +X 逆时针
        out.v_long = float(ve * math.sin(th) + vn * math.cos(th))
        out.v_lat = float(-ve * math.cos(th) + vn * math.sin(th))
        out.yaw_rate = float(self.gyro[2]) if imu_ok else 0.0
        out.heading = float((90.0 - float(msg.heading_deg)) * D2R)
        out.x = float((float(msg.longitude) - self.lon0) * D2R * EARTH_R * math.cos(self.lat0 * D2R))
        out.y = float((float(msg.latitude) - self.lat0) * D2R * EARTH_R)
        out.steer_deg = 0.0
        out.source = 0
        out.valid = bool(imu_ok and int(msg.status) in self.status_ok)
        self.frame_index += 1
        out.session_id = int(self.session_id & 0xFFFFFFFFFFFFFFFF)
        out.source_id = self.source_id
        out.frame_index = int(self.frame_index)
        out.segment_id = int(getattr(msg, 'segment_id', 0) or 0)
        self.pub.publish(out)
        if not out.valid and self.n_warn % 100 == 0:
            self.get_logger().warning('自车状态无效：imu_ok=%s status=%d' % (imu_ok, int(msg.status)))
        self.n_warn += 1


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(EgoNode, cfg, ros_args)


if __name__ == '__main__':
    main()
