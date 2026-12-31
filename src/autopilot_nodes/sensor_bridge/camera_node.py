# -*- coding: utf-8 -*-
"""把手机桥的曝光时间图像接入旧版主栈话题，并发布对应内参。"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo

from ..common import config as ap_config
from .camera_input import image_error, validate_calibration

TOPIC_SRC_IMAGE = '/phone/camera/front/image_capture'
TOPIC_IMAGE = '/autopilot/camera/image'
TOPIC_INFO = '/autopilot/camera/camera_info'


class CameraNode(Node):
    def __init__(self, cfg):
        super().__init__('autopilot_camera')
        cal = ap_config.load_calib(cfg)
        validate_calibration(cal)
        self.cal = cal
        self.input_frame_id = cal.get('frame_id', 'phone_camera')
        self.frame_id = str(cfg['camera'].get('frame_id', 'camera_front'))
        self.max_age_ns = int(float(cfg['system']['stale_s']) * 1e9)
        self.K = np.asarray(cal['K'], float)
        self.D = np.asarray(cal['D'], float).reshape(-1)
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=10)
        self.pub_image = self.create_publisher(Image, TOPIC_IMAGE, qos)
        self.pub_info = self.create_publisher(CameraInfo, TOPIC_INFO, qos)
        self.create_subscription(Image, TOPIC_SRC_IMAGE, self._on_image, qos)

    def _on_image(self, msg):
        error = image_error(msg, self.cal, self.input_frame_id,
                            self.get_clock().now().nanoseconds, self.max_age_ns)
        if error:
            self.get_logger().warning(error, throttle_duration_sec=2.0)
            return
        msg.header.frame_id = self.frame_id
        info = CameraInfo()
        info.header = msg.header
        info.height = msg.height
        info.width = msg.width
        info.distortion_model = 'plumb_bob' if len(self.D) <= 5 else 'rational_polynomial'
        info.d = [float(x) for x in self.D]
        info.k = [float(x) for x in self.K.reshape(-1)]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [float(self.K[0, 0]), 0.0, float(self.K[0, 2]), 0.0,
                  0.0, float(self.K[1, 1]), float(self.K[1, 2]), 0.0,
                  0.0, 0.0, 1.0, 0.0]

        self.pub_info.publish(info)
        self.pub_image.publish(msg)


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    if ap_config.camera_source(cfg) != 'legacy':
        return
    ap_config.spin(CameraNode, cfg, ros_args)


if __name__ == '__main__':
    main()
