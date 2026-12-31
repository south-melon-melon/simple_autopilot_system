# -*- coding: utf-8 -*-
"""可视化网关节点 autopilot_viz：统一端口上的上位机（HMI）与 Foxglove WebSocket 推流。

一个端口（config/system.yaml 的 viz.port，默认 8766）同时提供：

    http://<host>:<port>/         上位机页面（节点监控、启停、模式与意图控制、图像、曲线、原始话题）
    http://<host>:<port>/api/*    上位机接口
    ws://<host>:<port>/           Foxglove WebSocket protocol v1（子协议 foxglove.websocket.v1）

本机 foxglove-sdk 不可用，Foxglove 服务端由 visualization/web_gateway.py 按协议自实现，
消息以 CDR + ros2msg schema 发布，通道表见 visualization/msg_codec.py。

Foxglove 通道（23 个）：
  /autopilot/viz/annotated      前视图像叠加 3D 框与车道线
  /autopilot/viz/bev            BEV 栅格图（可行驶为绿、障碍为红、无效为灰），叠加车道线与目标框
  /autopilot/viz/plan_path      规划轨迹的 nav_msgs/Path（供 Foxglove 3D 面板）
  /autopilot/viz/ego_odometry   自车状态的 nav_msgs/Odometry
  /autopilot/perception/objects|lanes|bev|traffic_lights、/autopilot/ego/state、
  /autopilot/ego/vehicle、/autopilot/vehicle/status|telemetry|module_status、
  /autopilot/world/objects|lanes|bev|status、
  /autopilot/prediction/objects|status、/autopilot/plan/state、/autopilot/control/command、
  /autopilot/safety/status、/autopilot/diagnostics、/autopilot/intent/request|support 各正式接口原始消息

正式模块只发布 ROS2 话题，本节点负责订阅、转发与页面展示，不在业务节点内写展示逻辑。
只有存在 Foxglove 订阅者的通道才做 CDR 序列化；上位机需要的少量话题转成字典存入 VizStore。
合成图按消息到达顺序绘制：图像与其后的目标、车道线可能差一帧，仅用于观察。
图像先按标定去畸变再投影，标定为占位值时去畸变不起作用。

上位机在线期间，本节点每 0.15 s 发布一次 UI 心跳（VehicleUiCommand.heartbeat=True），
页面超过 2 s 未访问即判掉线并发送一次 ESTOP、取消未结意图，与 tkinter 控制 UI 的关闭行为一致。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前


import asyncio
import json
import math
import time

import cv2
import numpy as np
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.node import Node
from rclpy.parameter import Parameter, parameter_value_to_python
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped
from diagnostic_msgs.msg import DiagnosticArray
from std_msgs.msg import String
from autopilot_msgs.msg import (EgoState, Object3DArray, LaneArray, BevGrid, PlanState,
                                ControlCommand, TrafficLightArray, WorldObjects, WorldLanes,
                                WorldBevGrid, PredictionResult, ModuleStatus,
                                VehicleUiCommand, DrivingIntent)

from ..common import config as ap_config
from ..common.config import stamp_ns, set_stamp
from ..common.geometry import project_vehicle_to_cam
from .msg_codec import (
    CHANNELS, TOPIC_OBJECTS, TOPIC_LANES, TOPIC_BEV, TOPIC_TL, TOPIC_EGO, TOPIC_EGO_VEHICLE,
    TOPIC_VEHICLE_STATUS, TOPIC_TELEMETRY, TOPIC_MODULE_STATUS, TOPIC_WORLD_OBJECTS,
    TOPIC_WORLD_LANES, TOPIC_WORLD_BEV, TOPIC_WORLD_STATUS, TOPIC_PREDICTION_OBJECTS,
    TOPIC_PREDICTION_STATUS, TOPIC_PLAN, TOPIC_CONTROL, TOPIC_SAFETY_STATUS, TOPIC_DIAGNOSTICS,
    TOPIC_INTENT_REQUEST, TOPIC_INTENT_SUPPORT, TOPIC_ANNOTATED, TOPIC_BEV_IMAGE,
    TOPIC_PLAN_PATH, TOPIC_EGO_ODOM, SERIES, SERIES_TOPICS, flatten_numeric, msg_to_dict)
from .ros_mcap_recorder import RosMcapRecorder
from .web_gateway import FoxgloveHub, VizStore, WebGateway

TOPIC_UI_COMMAND = '/autopilot/vehicle/ui_command'

BEV_SCALE = 4

# 上位机需要驻留为字典的话题（其余话题只走 Foxglove CDR，不转字典）。
HMI_TOPICS = {
    TOPIC_EGO, TOPIC_EGO_VEHICLE, TOPIC_VEHICLE_STATUS, TOPIC_TELEMETRY, TOPIC_MODULE_STATUS,
    TOPIC_PLAN, TOPIC_CONTROL, TOPIC_DIAGNOSTICS, TOPIC_INTENT_REQUEST, TOPIC_INTENT_SUPPORT,
    TOPIC_WORLD_STATUS, TOPIC_PREDICTION_STATUS, TOPIC_SAFETY_STATUS,
}
HMI_MAX_ARRAY = 10

SERIES_MAP = {}
for _sid, _topic, _field, _name, _unit in SERIES:
    SERIES_MAP.setdefault(_topic, []).append((_sid, _field))


def box_corners(o):
    c, s = math.cos(o.yaw), math.sin(o.yaw)
    hl, hw, hh = 0.5 * o.length, 0.5 * o.width, 0.5 * o.height
    pts = []
    for dz in (-hh, hh):
        for sl, sw in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
            pts.append((o.x + sl * c - sw * s, o.y + sl * s + sw * c, o.z + dz))
    return np.array(pts, float)


BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7))


import importlib
from . import node_manager as _nm
_VIZ_BASES = tuple(importlib.import_module(m).VizPrivateMixin
                   for m in _nm.REGISTRY.get("viz_extensions", [])) or (object,)


class VizNode(Node, *_VIZ_BASES):
    def __init__(self, cfg):
        super().__init__('autopilot_viz')
        vz = cfg['viz']
        cal = ap_config.load_calib(cfg)
        self.K = np.asarray(cal['K'], float)
        self.D = np.asarray(cal['D'], float).reshape(-1)
        self.T = np.asarray(cal['T_vehicle_to_camera'], float)
        self.z_ground = float(cal.get('z_ground', 0.0))
        self.jpeg_q = int(vz.get('jpeg_quality', 80))
        self.enabled = bool(vz.get('enabled', True))
        hub_host = str(vz.get('host', '127.0.0.1'))
        hub_port = int(vz.get('port', 8766))
        self.hub = None
        self.gateway = None
        self.store = VizStore()
        rc = cfg.get('ros_record') or {}
        self.mcap_recorder = RosMcapRecorder(
            root=bootstrap.ROOT, channels=CHANNELS,
            out_dir=rc.get('out_dir', 'logs/rosbag'),
            compression=rc.get('compression', 'none'),
            flush_interval=float(rc.get('flush_interval_s', 1.0)),
            max_seconds=float(rc.get('max_seconds', 0) or 0),
            max_mb=float(rc.get('max_mb', 0) or 0))
        self._recording = False
        self.n_fail = 0
        self.last_err = ''
        self.n_hub_msgs = 0
        self._ui_req_mode = ''
        self._ui_tx_enable = False
        self._ui_angle = 0.0
        self._ui_angle_spd = 100.0
        self._ui_torque = 100
        self._intent = None          # 当前活动意图 dict(intent_id, kind, dir, valid_s, t_wall)
        self._intent_id = 0
        if self.enabled:
            fox = bool(vz.get('foxglove', True))
            hmi = bool(vz.get('hmi', True))
            if fox:
                self.hub = FoxgloveHub(name='autopilot_viz')
            actions = dict(ui_command=self._cmd_ui, intent=self._cmd_intent,
                           intent_cancel=self._cmd_intent_cancel,
                           ros_record=self._cmd_ros_record,
                           ros_record_status=self._ros_record_status,
                           control_state=self._control_state,
                           sample_vehicle=lambda: str(cfg.get('sample', {}).get('vehicle', 'M18')))
            if self.ext_actions:
                actions.update(self.ext_actions(actions))
            self.gateway = WebGateway(hub_host, hub_port, self.store, self.hub,
                                      actions=actions, hmi=hmi, foxglove=fox,
                                      config_path=cfg['_config_path'])
            ok = self.gateway.start()
            if ok:
                self.get_logger().info(
                    '上位机 http://%s:%d/   Foxglove ws://%s:%d/  (%s)' % (
                        hub_host, hub_port, hub_host, hub_port,
                        ('hmi+foxglove' if (hmi and fox) else ('hmi' if hmi else 'foxglove'))))
            else:
                self.get_logger().error('Web 网关启动失败 %s:%d：%s' % (
                    hub_host, hub_port, self.gateway.error or 'port in use?'))
        else:
            self.get_logger().warning('viz.enabled 为假，不启动 Web 网关')

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=10)
        qos_out = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=20)
        self.pub_ui = self.create_publisher(VehicleUiCommand, TOPIC_UI_COMMAND, qos_out)
        self.pub_intent = self.create_publisher(DrivingIntent, TOPIC_INTENT_REQUEST, qos_out)
        self.objects = None
        self.lanes = None
        self.bev = None
        self.ext_on_message = None
        self.ext_on_frame = None
        self.ext_transform = None
        self.ext_actions = None
        self._ext_init(cfg, qos, qos_out)
        self.n_warn = 0
        self.create_subscription(Image, ap_config.camera_topic(cfg), self._on_image,
                                 ap_config.camera_qos(cfg, depth=qos.depth))
        if ap_config.camera_source(cfg) == 'legacy':
            self.create_subscription(CameraInfo, '/autopilot/camera/camera_info', self._on_camera_info, qos)
        self.create_subscription(Object3DArray, TOPIC_OBJECTS, self._on_objects, qos)
        self.create_subscription(LaneArray, TOPIC_LANES, self._on_lanes, qos)
        self.create_subscription(BevGrid, TOPIC_BEV, self._on_bev, qos)
        self.create_subscription(TrafficLightArray, TOPIC_TL, self._on_tl, qos)
        self.create_subscription(WorldObjects, TOPIC_WORLD_OBJECTS, self._on_world_objects, qos)
        self.create_subscription(WorldLanes, TOPIC_WORLD_LANES, self._on_world_lanes, qos)
        self.create_subscription(WorldBevGrid, TOPIC_WORLD_BEV, self._on_world_bev, qos)
        self.create_subscription(ModuleStatus, TOPIC_WORLD_STATUS, self._on_world_status, qos)
        self.create_subscription(PredictionResult, TOPIC_PREDICTION_OBJECTS, self._on_pred_objects, qos)
        self.create_subscription(ModuleStatus, TOPIC_PREDICTION_STATUS, self._on_pred_status, qos)
        self.create_subscription(ModuleStatus, TOPIC_SAFETY_STATUS, self._on_safety, qos)
        self.create_subscription(DiagnosticArray, TOPIC_DIAGNOSTICS, self._on_diagnostics, qos)
        self.create_subscription(PlanState, TOPIC_PLAN, self._on_plan, qos)
        self.create_subscription(ControlCommand, TOPIC_CONTROL, self._on_control, qos)
        self.create_subscription(EgoState, TOPIC_EGO, self._on_ego, qos)
        self.create_subscription(EgoState, TOPIC_EGO_VEHICLE, self._on_ego_vehicle, qos)
        self.create_subscription(EgoState, TOPIC_VEHICLE_STATUS, self._on_vehicle_status, qos)
        self.create_subscription(ModuleStatus, TOPIC_MODULE_STATUS, self._on_module_status, qos)
        self.create_subscription(DrivingIntent, TOPIC_INTENT_REQUEST, self._on_intent_req, qos)
        self.create_timer(0.15, self._on_hb_timer)
        self.n_img = 0
        self.n_bev = 0

    # ---------------- 上行：转发到 Foxglove 与上位机存储 ----------------
    def _hmi_live(self):
        return self.gateway is not None and self.gateway.hmi_active()

    def _emit(self, topic, msg, t_ns=None, to_store=True):
        # 快路径：既无页面也无 Foxglove 订阅时立即返回，不取时间戳、不做任何转换。
        # 空闲时 20 个话题 20 Hz 回调的空转开销约占 viz 进程单核 25%，这里先挡掉。
        hub = self.hub
        sub = hub is not None and hub.has_subscribers(topic)
        live = self._hmi_live()
        if not sub and not live and not self._recording:
            return
        now = time.time()
        if t_ns is None:
            t_ns = stamp_ns(msg)
        if to_store and live and topic in HMI_TOPICS:
            try:
                self.store.put_topic(topic, msg_to_dict(msg, max_array=HMI_MAX_ARRAY), now)
            except Exception as exc:  # noqa: BLE001
                self.n_fail += 1
                self.last_err = 'store %s: %r' % (topic, exc)
        if live and topic in SERIES_TOPICS:
            try:
                flat = flatten_numeric(msg)
                vals = {}
                for sid, field in SERIES_MAP.get(topic, ()):
                    if field in flat:
                        vals[sid] = flat[field]
                self.store.sample(vals, now)
            except Exception:
                pass
        if not sub and not self._recording:
            return
        try:
            payload = serialize_message(msg)
        except Exception as exc:  # noqa: BLE001  单条消息失败不影响其余通道
            self.n_fail += 1
            self.last_err = '%s: %r' % (topic, exc)
            self._check_sink()
            return
        if sub:
            hub.publish(topic, payload, t_ns)
            self.n_hub_msgs += 1
        if self._recording:
            self.mcap_recorder.on_message(topic, t_ns, payload)
        self._check_sink()

    def _check_sink(self):
        if self.n_fail == 0:
            return
        if self.n_fail % 60 == 1 and self.n_warn < 5:
            self.n_warn += 1
            self.get_logger().warning('可视化发送失败 %d 条，最近一条：%s' % (self.n_fail, self.last_err))

    # ---------------- 原始消息回调 ----------------
    def _on_objects(self, msg):
        self.objects = msg
        self._emit(TOPIC_OBJECTS, msg, to_store=False)
        if self.ext_on_message: self.ext_on_message('objects', msg)

    def _on_lanes(self, msg):
        self.lanes = msg
        self._emit(TOPIC_LANES, msg, to_store=False)
        if self.ext_on_message: self.ext_on_message('lanes', msg)

    def _on_tl(self, msg):
        self._emit(TOPIC_TL, msg, to_store=False)

    def _on_world_objects(self, msg):
        self._emit(TOPIC_WORLD_OBJECTS, msg, to_store=False)

    def _on_world_lanes(self, msg):
        self._emit(TOPIC_WORLD_LANES, msg, to_store=False)

    def _on_world_bev(self, msg):
        self._emit(TOPIC_WORLD_BEV, msg, to_store=False)

    def _on_world_status(self, msg):
        self._emit(TOPIC_WORLD_STATUS, msg)

    def _on_pred_objects(self, msg):
        self._emit(TOPIC_PREDICTION_OBJECTS, msg, to_store=False)

    def _on_pred_status(self, msg):
        self._emit(TOPIC_PREDICTION_STATUS, msg)

    def _on_safety(self, msg):
        self._emit(TOPIC_SAFETY_STATUS, msg)

    def _on_diagnostics(self, msg):
        self._emit(TOPIC_DIAGNOSTICS, msg)

    def _on_plan(self, msg):
        self._emit(TOPIC_PLAN, msg)
        self._publish_plan_path(msg)
        self._check_sink()

    def _on_control(self, msg):
        self._emit(TOPIC_CONTROL, msg)

    def _on_ego(self, msg):
        self._emit(TOPIC_EGO, msg)
        self._publish_ego_odom(msg)
        self._check_sink()

    def _on_ego_vehicle(self, msg):
        self._emit(TOPIC_EGO_VEHICLE, msg)

    def _on_vehicle_status(self, msg):
        self._emit(TOPIC_VEHICLE_STATUS, msg)

    def _on_module_status(self, msg):
        self._emit(TOPIC_MODULE_STATUS, msg)

    def _on_intent_req(self, msg):
        self._emit(TOPIC_INTENT_REQUEST, msg)

    def _publish_plan_path(self, p):
        """把规划轨迹转为标准 nav_msgs/Path，坐标系为 ego（header.stamp 时刻的规划系）。"""
        if not ((self.hub is not None and self.hub.has_subscribers(TOPIC_PLAN_PATH))
                or self._recording) or len(p.traj_x) < 2:
            return
        path = Path()
        path.header.frame_id = 'ego'
        path.header.stamp = p.header.stamp
        for i in range(len(p.traj_x)):
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = float(p.traj_x[i])
            ps.pose.position.y = float(p.traj_y[i])
            ps.pose.position.z = 0.0
            hd = float(p.traj_heading[i]) if i < len(p.traj_heading) else 0.0
            ps.pose.orientation.z = float(math.sin(0.5 * hd))
            ps.pose.orientation.w = float(math.cos(0.5 * hd))
            path.poses.append(ps)
        t_ns = int(p.header.stamp.sec) * 1_000_000_000 + int(p.header.stamp.nanosec)
        self._emit(TOPIC_PLAN_PATH, path, t_ns, to_store=False)

    def _publish_ego_odom(self, e):
        """把 EgoState 转为标准 nav_msgs/Odometry（世界系位姿；child ego 的速度按 ego FLU：x 前、y 左）。"""
        if not ((self.hub is not None and self.hub.has_subscribers(TOPIC_EGO_ODOM))
                or self._recording):
            return
        od = Odometry()
        od.header.frame_id = 'world'
        od.header.stamp = e.header.stamp
        od.child_frame_id = 'ego'
        od.pose.pose.position.x = float(e.x)
        od.pose.pose.position.y = float(e.y)
        hd = float(e.heading)
        od.pose.pose.orientation.z = float(math.sin(0.5 * hd))
        od.pose.pose.orientation.w = float(math.cos(0.5 * hd))
        od.twist.twist.linear.x = float(e.v_long)
        od.twist.twist.linear.y = float(e.v_lat)
        od.twist.twist.angular.z = float(e.yaw_rate)
        t_ns = int(e.header.stamp.sec) * 1_000_000_000 + int(e.header.stamp.nanosec)
        self._emit(TOPIC_EGO_ODOM, od, t_ns, to_store=False)

    # ---------------- 合成图 ----------------
    def _jpeg(self, img, t_ns):
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q])
        if not ok:
            return None
        out = CompressedImage()
        set_stamp(out, t_ns)
        out.header.frame_id = 'ego'
        out.format = 'jpeg'
        out.data = buf.reshape(-1).tobytes()
        return out

    def _draw_lanes(self, img, K=None, lanes_override=None, transform=None):
        lanes = lanes_override if lanes_override is not None else self.lanes
        if lanes is None:
            return
        transform = transform if transform is not None else self.T
        ground = 0.0 if lanes_override is not None else self.z_ground
        for l in lanes.lanes:
            pts = np.stack([np.asarray(l.x, float), np.asarray(l.y, float),
                            np.full(len(l.x), ground)], axis=1)
            if K is not None:
                uv, _, ok = project_vehicle_to_cam(pts, K, transform)
                for i in range(len(pts) - 1):
                    if ok[i] and ok[i + 1]:
                        cv2.line(img, (int(uv[i, 0]), int(uv[i, 1])),
                                 (int(uv[i + 1, 0]), int(uv[i + 1, 1])), (0, 255, 255), 2)
            else:
                poly = self._bev_pts(pts[:, 0], pts[:, 1])
                cv2.polylines(img, [poly.reshape(-1, 1, 2).astype(np.int32)], False,
                              (0, 255, 255), 1)

    def _draw_objects(self, img, K=None, objects_override=None, transform=None):
        objects = objects_override if objects_override is not None else self.objects
        if objects is None:
            return
        transform = transform if transform is not None else self.T
        for o in objects.objects:
            if K is not None:
                uv, _, ok = project_vehicle_to_cam(box_corners(o), K, transform)
                if not ok.all():
                    continue
                p = uv.astype(np.int32)
                for a, b in BOX_EDGES:
                    cv2.line(img, (p[a, 0], p[a, 1]), (p[b, 0], p[b, 1]), (0, 200, 0), 2)
                cv2.putText(img, '%s %.0fm' % (o.class_name, math.hypot(o.x, o.y)),
                            (p[4, 0], max(12, p[4, 1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 200, 0), 1)
            else:
                c, s = math.cos(o.yaw), math.sin(o.yaw)
                hl, hw = 0.5 * o.length, 0.5 * o.width
                corner = np.array([(o.x + sl * c - sw * s, o.y + sl * s + sw * c)
                                   for sl, sw in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))])
                poly = self._bev_pts(corner[:, 0], corner[:, 1])
                cv2.polylines(img, [poly.reshape(-1, 1, 2).astype(np.int32)], True,
                              (255, 255, 255), 1)

    def _bev_pts(self, x, y):
        """ego FLU 点 (x 前, y 左) -> BEV 合成图像素：屏幕上方为前进方向（x 前），左侧为 y 左正。

        合成图由 BevGrid 数组 arr[nx, ny]（ix 沿 x 前、iy 沿 y 左）经 disp = arr[::-1, ::-1] 得到，
        画布尺寸 (宽=ny*BEV_SCALE, 高=nx*BEV_SCALE)。u（列）：y_hi -> 左边缘；v（行）：x 大 -> 上边缘。
        """
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        y_hi = self.bev['y_min'] + self.bev['ny'] * self.bev['res']
        u = (y_hi - y) / self.bev['res'] * BEV_SCALE
        v = (self.bev['nx'] - (x - self.bev['x_min']) / self.bev['res']) * BEV_SCALE
        return np.stack([u, v], axis=1)

    def _viz_needed(self, topic):
        """有 Foxglove 订阅者或上位机页面在线时才做图像合成，页面未打开不额外占 CPU。"""
        if self.hub is not None and self.hub.has_subscribers(topic):
            return True
        return self._hmi_live() or self._recording

    def _on_camera_info(self, msg):
        if self.ext_on_frame: self.ext_on_frame(msg)

    def _on_image(self, msg):
        if self.ext_on_frame and self.ext_on_frame(msg):
            return
        if not self.enabled or not self._viz_needed(TOPIC_ANNOTATED):
            return
        img = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
        img = cv2.undistort(img, self.K, self.D)
        self._draw_lanes(img, self.K)
        self._draw_objects(img, self.K)
        self._save_annotated(img, stamp_ns(msg))

    def _save_annotated(self, img, t_ns):
        out = self._jpeg(img, t_ns)
        if out is not None:
            data = bytes(out.data)
            self.store.put_image('annotated', data, time.time())
            self._emit(TOPIC_ANNOTATED, out, t_ns, to_store=False)
            self._check_sink()
        self.n_img += 1

    def _on_bev(self, msg):
        if self.ext_on_message: self.ext_on_message('bev', msg)
        if not self.enabled or not self._viz_needed(TOPIC_BEV_IMAGE):
            return
        nx, ny = int(msg.nx), int(msg.ny)
        self.bev = dict(x_min=float(msg.x_min), y_min=float(msg.y_min),
                        res=float(msg.resolution), nx=nx, ny=ny)
        # ego FLU 布局：行 ix 沿 x 前、列 iy 沿 y 左，行优先 i=ix*ny+iy
        drv = np.asarray(msg.drivable, np.int16).reshape(nx, ny)
        obs = np.asarray(msg.obstacle, np.uint8).reshape(nx, ny) > 0
        valid = np.asarray(msg.valid, np.uint8).reshape(nx, ny) > 0
        # 屏幕上方为前进方向、左侧为 y 左正：行（v）自远到近、列（u）自 y_max 左到 y_min 右
        drv_i, obs_i, valid_i = drv[::-1, ::-1], obs[::-1, ::-1], valid[::-1, ::-1]
        img = np.zeros((nx, ny, 3), np.uint8)
        img[~valid_i] = (40, 40, 40)
        free = valid_i & ~obs_i
        img[free, 1] = (60 + 150.0 * np.clip(drv_i[free], 0, 255) / 255.0).astype(np.uint8)
        img[obs_i] = (0, 0, 255)
        img = cv2.resize(img, (ny * BEV_SCALE, nx * BEV_SCALE),
                         interpolation=cv2.INTER_NEAREST)
        self._draw_lanes(img)
        self._draw_objects(img)
        ego = self._bev_pts([0.0], [0.0])[0]
        cv2.circle(img, (int(ego[0]), int(ego[1])), 5, (255, 128, 0), -1)
        t_ns = stamp_ns(msg)
        out = self._jpeg(img, t_ns)
        if out is not None:
            data = bytes(out.data)
            self.store.put_image('bev', data, time.time())
            self._emit(TOPIC_BEV_IMAGE, out, t_ns, to_store=False)
            self._check_sink()
        self.n_bev += 1

    # ---------------- 下位控制（上位机接口调用） ----------------
    def _send_ui(self, mode='', tx_enable=None, angle=None, angle_spd=None, torque=None,
                 heartbeat=False):
        msg = VehicleUiCommand()
        sec, nanosec = self.get_clock().now().seconds_nanoseconds()
        msg.header.stamp.sec = int(sec)
        msg.header.stamp.nanosec = int(nanosec)
        msg.mode = str(mode or '')
        if tx_enable is None:
            msg.tx_enable_valid = False
            msg.tx_enable = False
        else:
            msg.tx_enable_valid = True
            msg.tx_enable = bool(tx_enable)
            self._ui_tx_enable = bool(tx_enable)
        msg.target_angle_deg = float(self._ui_angle if angle is None else angle)
        msg.angle_spd_deg_s = float(self._ui_angle_spd if angle_spd is None else angle_spd)
        msg.torque_pct = int(self._ui_torque if torque is None else torque)
        msg.heartbeat = bool(heartbeat)
        if mode:
            self._ui_req_mode = str(mode).upper()
        self.pub_ui.publish(msg)
        return msg

    def _cmd_ui(self, body):
        body = body or {}
        mode = str(body.get('mode', '') or '').upper()
        if body.get('angle') is not None:
            self._ui_angle = max(-470.0, min(470.0, float(body.get('angle'))))
        if body.get('angle_spd') is not None:
            self._ui_angle_spd = max(1.0, min(780.0, float(body.get('angle_spd'))))
        if body.get('torque') is not None:
            self._ui_torque = max(0, min(100, int(body.get('torque'))))
        need_tx = None
        if body.get('tx_enable') is not None:
            need_tx = bool(body.get('tx_enable'))
        elif mode in ('MANUAL', 'AUTO') and not self._ui_tx_enable:
            # 与 tkinter 控制 UI 一致：进入 MANUAL/AUTO 前自动打开发送总使能
            need_tx = True
        self._send_ui(mode=mode, tx_enable=need_tx, heartbeat=bool(body.get('heartbeat', False)))
        return dict(ok=True, mode=self._ui_req_mode, tx_enable=self._ui_tx_enable,
                    angle=self._ui_angle, angle_spd=self._ui_angle_spd, torque=self._ui_torque)

    def _cmd_intent(self, kind, direction=0, valid_s=0.0):
        kind = str(kind or '').upper()
        if kind not in ('LANE_CHANGE', 'JUNCTION'):
            return dict(ok=False, error='kind must be LANE_CHANGE or JUNCTION')
        if self._intent is not None:
            self._send_intent_cancel(self._intent['intent_id'])
        self._intent_id += 1
        iid = self._intent_id
        msg = DrivingIntent()
        sec, nanosec = self.get_clock().now().seconds_nanoseconds()
        msg.header.stamp.sec = int(sec)
        msg.header.stamp.nanosec = int(nanosec)
        msg.intent_id = int(iid)
        msg.kind = kind
        msg.dir = int(direction)
        msg.cancel = False
        msg.valid_s = float(valid_s)
        msg.source_id = 'hmi'
        self.pub_intent.publish(msg)
        self._intent = dict(intent_id=iid, kind=kind, dir=int(direction),
                            valid_s=float(valid_s), t_wall=time.time())
        return dict(ok=True, intent_id=int(iid), kind=kind, dir=int(direction))

    def _send_intent_cancel(self, intent_id):
        msg = DrivingIntent()
        sec, nanosec = self.get_clock().now().seconds_nanoseconds()
        msg.header.stamp.sec = int(sec)
        msg.header.stamp.nanosec = int(nanosec)
        msg.intent_id = int(intent_id)
        msg.kind = ''
        msg.dir = 0
        msg.cancel = True
        msg.valid_s = 0.0
        msg.source_id = 'hmi'
        self.pub_intent.publish(msg)

    def _cmd_intent_cancel(self):
        # 沿车道行驶（漫游基线）：清除当前显式请求，回到车道保持/跟车/停障
        if self._intent is not None:
            self._send_intent_cancel(self._intent['intent_id'])
            iid = self._intent['intent_id']
            self._intent = None
            return dict(ok=True, cancelled=int(iid))
        return dict(ok=True, cancelled=None)

    def _cmd_ros_record(self, body):
        body = body or {}
        cmd = str(body.get('cmd', '') or '').lower()
        if cmd == 'start':
            res = self.mcap_recorder.start(
                out_dir=body.get('out_dir'),
                max_seconds=body.get('max_seconds'),
                max_mb=body.get('max_mb'))
            self._recording = bool(res.get('ok'))
            self.store.put_ros_record_status(self.mcap_recorder.status())
            return res
        if cmd == 'stop':
            res = self.mcap_recorder.stop()
            self._recording = False
            self.store.put_ros_record_status(self.mcap_recorder.status())
            return res
        if cmd == 'status':
            return self.mcap_recorder.status()
        return dict(ok=False, error='unknown cmd: %s' % cmd)

    def _ros_record_status(self):
        return self.store.ros_record_status_snapshot()

    def destroy_node(self):
        self.mcap_recorder.stop()
        if self.gateway is not None:
            self.gateway.stop()
        super().destroy_node()

    def _control_state(self):
        plan = self.store.latest(TOPIC_PLAN) or {}
        intent = dict(self._intent) if self._intent else None
        # 请求被规划器结束后（COMPLETED/REJECTED）清掉活动记录
        if self._intent is not None and str(plan.get('intent_state', '')) in ('COMPLETED', 'REJECTED') \
                and int(plan.get('intent_id', 0) or 0) == int(self._intent['intent_id']):
            self._intent = None
            intent = None
        return dict(mode_req=self._ui_req_mode, tx_enable=self._ui_tx_enable,
                    angle=self._ui_angle, angle_spd=self._ui_angle_spd, torque=self._ui_torque,
                    intent=intent)

    def _on_hb_timer(self):
        rec_st = self.mcap_recorder.status()
        self._recording = bool(rec_st['active'])
        self.store.put_ros_record_status(rec_st)
        gw = self.gateway
        if gw is None:
            return
        state = gw.hmi_state()
        if state == 'active':
            self._send_ui(heartbeat=True)
        elif state == 'dropped':
            try:
                self._send_ui(mode='ESTOP')
                self._cmd_intent_cancel()
            except Exception:
                pass
            self.get_logger().info('上位机掉线：已发送 ESTOP 并取消意图')
        elif state == 'idle':
            return


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(VizNode, cfg, ros_args)


if __name__ == '__main__':
    main()
