# -*- coding: utf-8 -*-
"""面板节点：把系统输出合成与离线可视化同版式的对比图（前视图像 + BEV 栅格）并写盘。

订阅 /autopilot/camera/image、/autopilot/perception/{objects,bev,lanes,traffic_lights}、
/autopilot/plan/state、/autopilot/control/command、/autopilot/ego/state。
感知的四条消息与图像共用同一 header.stamp，按 stamp 配对；感知节点在车道线之后发布红绿灯，
启用红绿灯分支时等红绿灯到达再合成，超过 0.3 s 未到则不带红绿灯合成：
  左 1280x720：前视图像，叠加 3D 框（橙）、车道线（品红）与红绿灯灯框
  右 240x600：BEV 栅格（ego FLU：上为前进方向、左为 y 左正），绿=可行驶、红=障碍、灰=无效，叠加车道线、目标框与自车位置
每张图左上角写帧序号、目标与车道线数量、红绿灯数量、规划状态、控制指令。
红绿灯灯框按判定着色：前进方向为绿，在车道走廊内为黄，其余为红；白框为灯头。

输出目录由 --out 指定（缺省取 panel.out_dir）；save_every 控制每 n 帧保存一张 JPG。
MP4 由 tools/make_video.py 在停止后用保存的 JPG 合成：进程被强制结束时
VideoWriter 不会写文件尾，节点内直接写 MP4 会留下无法播放的文件。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import argparse
import math
import os
import time

import cv2
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from autopilot_msgs.msg import (EgoState, Object3DArray, LaneArray, BevGrid, PlanState,
                                ControlCommand, TrafficLightArray)

from ..common import config as ap_config
from ..common.config import stamp_ns
from ..common.geometry import project_vehicle_to_cam
from ..perception.traffic_light_algo import COLOR_NAMES

TOPIC_OBJECTS = '/autopilot/perception/objects'
TOPIC_LANES = '/autopilot/perception/lanes'
TOPIC_BEV = '/autopilot/perception/bev'
TOPIC_TRAFFIC_LIGHTS = '/autopilot/perception/traffic_lights'
TOPIC_PLAN = '/autopilot/plan/state'
TOPIC_CONTROL = '/autopilot/control/command'
TOPIC_EGO = '/autopilot/ego/state'

LANE_COLOR = (255, 0, 255)
BOX_COLOR = (0, 140, 255)
LIGHT_FORWARD_COLOR = (0, 255, 0)
LIGHT_CORRIDOR_COLOR = (0, 255, 255)
LIGHT_OTHER_COLOR = (0, 0, 255)
LIGHT_HEAD_COLOR = (255, 255, 255)
BEV_W, BEV_H = 240, 600
PANEL_W = 1280 + 250

BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7))


def put_text(img, text, org, scale=0.55, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def box_corners(o):
    c, s = math.cos(o.yaw), math.sin(o.yaw)
    hl, hw, hh = 0.5 * o.length, 0.5 * o.width, 0.5 * o.height
    pts = []
    for dz in (-hh, hh):
        for sl, sw in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
            pts.append((o.x + sl * c - sw * s, o.y + sl * s + sw * c, o.z + dz))
    return np.array(pts, float)


def draw_objects_image(vis, objects, K, T):
    for o in objects:
        uv, _, ok = project_vehicle_to_cam(box_corners(o), K, T)
        if ok.sum() < 4:
            continue
        for a, b in BOX_EDGES:
            if ok[a] and ok[b]:
                cv2.line(vis, (int(round(uv[a, 0])), int(round(uv[a, 1]))),
                         (int(round(uv[b, 0])), int(round(uv[b, 1]))), BOX_COLOR, 2, cv2.LINE_AA)
        top = uv[4:8][ok[4:8]]
        if len(top):
            u = int(np.clip(top[:, 0].mean(), 0, vis.shape[1] - 1))
            v = int(np.clip(top[:, 1].min() - 6, 14, vis.shape[0] - 1))
            label = '%s %.2f %.0fm' % (o.class_name, o.confidence, math.hypot(o.x, o.y))
            put_text(vis, label, (u, v), 0.45, BOX_COLOR)


def draw_lanes_image(vis, lanes, K, T, z_ground):
    for l in lanes:
        x = np.asarray(l.x, float)
        y = np.asarray(l.y, float)
        if len(x) < 2:
            continue
        pts = np.stack([x, y, np.full(len(x), z_ground)], axis=1)
        uv, _, ok = project_vehicle_to_cam(pts, K, T)
        for i in range(len(x) - 1):
            if ok[i] and ok[i + 1]:
                cv2.line(vis, (int(round(uv[i, 0])), int(round(uv[i, 1]))),
                         (int(round(uv[i + 1, 0])), int(round(uv[i + 1, 1]))),
                         LANE_COLOR, 2, cv2.LINE_AA)


def draw_traffic_lights_image(vis, lights):
    """前视图像上画灯框与灯头。灯框按判定着色，文字标出灯框类别、灯头类型、灯色、判定与纵向距离。

    远处灯框密集，文字按已占位置向上错行，并用细线连回灯框。
    """
    placed = []
    for t in lights:
        x0, y0, x1, y1 = [int(round(v)) for v in t.box]
        col = LIGHT_FORWARD_COLOR if t.forward else (
            LIGHT_CORRIDOR_COLOR if t.in_corridor else LIGHT_OTHER_COLOR)
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
        if t.head_count > 0:
            hx0, hy0, hx1, hy1 = [int(round(v)) for v in t.head_box]
            cv2.rectangle(vis, (hx0, hy0), (hx1, hy1), LIGHT_HEAD_COLOR, 1, cv2.LINE_AA)
        parts = ['%s %.2f' % (t.box_class, t.box_score)]
        if t.head_count > 0:
            parts.append('%s %.2f' % (t.head_type, t.head_score))
        parts.append(COLOR_NAMES.get(int(t.color), 'unknown'))
        parts.append('FWD' if t.forward else ('COR' if t.in_corridor else '-'))
        if t.located:
            parts.append('%.0fm' % t.y)
        label = ' '.join(parts)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        lx = int(np.clip(x0, 0, max(0, vis.shape[1] - tw - 1)))
        ly = max(th + 2, y0 - 6)
        while any(not (lx + tw < a or lx > b or ly < c or ly - th > d) for a, b, c, d in placed):
            ly -= th + 4
            if ly < th + 2:
                ly = max(th + 2, y0 - 6)
                break
        placed.append((lx, lx + tw, ly - th, ly))
        if ly < y0 - 8:
            cv2.line(vis, (x0, y0), (lx + 2, ly + 2), col, 1, cv2.LINE_AA)
        put_text(vis, label, (lx, ly), 0.4, col)


def bev_panel(bev, lane_msg, obj_msg):
    """BEV 面板（ego FLU 栅格）：屏幕上方为前进方向（x 前），屏幕左侧为 y 左正（自车左侧）。

    BevGrid 数组按行优先 i = ix*ny + iy 展开（ix 沿 x 前 0..nx-1，iy 沿 y 左 0..ny-1），
    reshape(nx, ny) 后 arr[::-1, ::-1] 得到 disp[v, u]：v（行）自上而下对应 ix=nx-1..0（远->近），
    u（列）自左而右对应 iy=ny-1..0（y_max 左 -> y_min 右）。
    """
    nx, ny = int(bev.nx), int(bev.ny)
    x_min, y_min, res = float(bev.x_min), float(bev.y_min), float(bev.resolution)
    drv = np.asarray(bev.drivable, np.int16).reshape(nx, ny)
    obs = np.asarray(bev.obstacle, np.uint8).reshape(nx, ny) > 0
    valid = np.asarray(bev.valid, np.uint8).reshape(nx, ny) > 0
    drv_i, obs_i, valid_i = drv[::-1, ::-1], obs[::-1, ::-1], valid[::-1, ::-1]
    pal = np.zeros((nx, ny, 3), np.uint8)
    pal[~valid_i] = (35, 35, 35)
    pal[(drv_i > 127) & valid_i] = (0, 160, 0)
    pal[obs_i] = (0, 0, 220)
    big = cv2.resize(pal, (BEV_W, BEV_H), interpolation=cv2.INTER_NEAREST)
    sx, sy = BEV_W / float(ny), BEV_H / float(nx)
    y_hi = y_min + ny * res

    def to_px(x, y):
        # u（列）：+y 左在屏幕左；v（行）：+x 前在屏幕上方
        return ((y_hi - y) / res * sx, (nx - (x - x_min) / res) * sy)

    if lane_msg is not None:
        for l in lane_msg.lanes:
            x = np.asarray(l.x, float)
            y = np.asarray(l.y, float)
            if len(x) < 2:
                continue
            inb = ((x >= x_min) & (x <= x_min + nx * res) & (y >= y_min) & (y <= y_min + ny * res))
            u, v = to_px(x, y)
            for i in range(len(x) - 1):
                if inb[i] and inb[i + 1]:
                    cv2.line(big, (int(round(u[i])), int(round(v[i]))),
                             (int(round(u[i + 1])), int(round(v[i + 1]))),
                             LANE_COLOR, 1, cv2.LINE_AA)
    if obj_msg is not None:
        for o in obj_msg.objects:
            c, s = math.cos(o.yaw), math.sin(o.yaw)
            hl, hw = 0.5 * o.length, 0.5 * o.width
            pts = []
            for sl, sw in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
                pts.append(to_px(o.x + sl * c - sw * s, o.y + sl * s + sw * c))
            cv2.polylines(big, [np.round(np.array(pts)).astype(np.int32)], True,
                          BOX_COLOR, 1, cv2.LINE_AA)
    eu, ev = to_px(0.0, 0.0)
    cv2.circle(big, (min(BEV_W - 4, max(4, int(round(eu)))), min(BEV_H - 4, max(4, int(round(ev))))), 4,
               (255, 255, 0), -1)
    for xm in (0, 20, 40, 60):
        ix = min(nx - 1, int(round(xm / res)))
        r = int(round((nx - 0.5 - ix) * sy))
        cv2.line(big, (0, r), (8, r), (200, 200, 200), 1)
        put_text(big, '%dm' % xm, (10, min(BEV_H - 4, r + 4)), 0.36, (200, 200, 200))
    put_text(big, 'up=far left=+y', (140, 14), 0.36, (200, 200, 200))
    return big


class PanelNode(Node):
    def __init__(self, cfg, out_dir, label, save_every):
        super().__init__('autopilot_panel')
        cal = ap_config.load_calib(cfg)
        self.K = np.asarray(cal['K'], float)
        self.D = np.asarray(cal['D'], float).reshape(-1)
        self.T = np.asarray(cal['T_vehicle_to_camera'], float)
        self.z_ground = float(cal.get('z_ground', 0.0))
        self.jpeg_q = int(cfg['panel'].get('jpeg_quality', 88))
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.label = label
        self.save_every = max(1, int(save_every))
        self.n_seen = 0
        self.n_saved = 0
        self.t_start = time.time()
        self.images = {}
        self.objects = {}
        self.bevs = {}
        self.traffic = {}
        self.pending = {}
        # 感知节点在车道线之后发布红绿灯消息；启用该分支时等红绿灯到达再合成，超时则不带红绿灯合成
        self.expect_tl = bool((cfg.get('perception', {}).get('traffic_light') or {}).get('enabled', False))
        self.plan = None
        self.control = None
        self.ego = None

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(Image, ap_config.camera_topic(cfg), self._on_image,
                                 ap_config.camera_qos(cfg, depth=qos.depth))
        self.create_subscription(Object3DArray, TOPIC_OBJECTS, self._on_objects, qos)
        self.create_subscription(BevGrid, TOPIC_BEV, self._on_bev, qos)
        self.create_subscription(TrafficLightArray, TOPIC_TRAFFIC_LIGHTS, self._on_traffic_lights, qos)
        self.create_subscription(LaneArray, TOPIC_LANES, self._on_lanes, qos)
        self.create_subscription(PlanState, TOPIC_PLAN, self._on_plan, qos)
        self.create_subscription(ControlCommand, TOPIC_CONTROL, self._on_control, qos)
        self.create_subscription(EgoState, TOPIC_EGO, self._on_ego, qos)
        self.get_logger().info('面板输出目录 %s，每 %d 帧保存一张' % (
            self.out_dir, self.save_every))

    def _on_image(self, msg):
        img = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, 3)
        img = cv2.undistort(img, self.K, self.D)
        st = stamp_ns(msg)
        self.images[st] = (img, st)
        if len(self.images) > 16:
            for k in sorted(self.images)[:-8]:
                self.images.pop(k, None)

    def _on_objects(self, msg):
        self.objects[stamp_ns(msg)] = msg
        if len(self.objects) > 16:
            for k in sorted(self.objects)[:-8]:
                self.objects.pop(k, None)

    def _on_bev(self, msg):
        self.bevs[stamp_ns(msg)] = msg
        if len(self.bevs) > 16:
            for k in sorted(self.bevs)[:-8]:
                self.bevs.pop(k, None)

    def _on_traffic_lights(self, msg):
        st = stamp_ns(msg)
        self.traffic[st] = msg
        if len(self.traffic) > 16:
            for k in sorted(self.traffic)[:-8]:
                self.traffic.pop(k, None)
        if st in self.pending:
            self._compose(st, self.pending.pop(st)[0])

    def _on_plan(self, msg):
        self.plan = msg

    def _on_control(self, msg):
        self.control = msg

    def _on_ego(self, msg):
        if msg.valid:
            self.ego = msg

    def _on_lanes(self, msg):
        st = stamp_ns(msg)
        now = time.time()
        for k in [k for k, v in self.pending.items() if now - v[1] > 0.3]:
            self._compose(k, self.pending.pop(k)[0])
        if self.expect_tl and st not in self.traffic:
            self.pending[st] = (msg, now)
            return
        self._compose(st, msg)

    def _compose(self, st, msg):
        rec = self.images.pop(st, None)
        obj = self.objects.pop(st, None)
        bev = self.bevs.pop(st, None)
        tl = self.traffic.pop(st, None)
        if rec is None or bev is None:
            return
        img, _ = rec
        vis = img.copy()
        if obj is not None:
            draw_objects_image(vis, obj.objects, self.K, self.T)
        draw_lanes_image(vis, msg.lanes, self.K, self.T, self.z_ground)
        if tl is not None:
            draw_traffic_lights_image(vis, tl.lights)
        panel = np.zeros((img.shape[0], PANEL_W, 3), np.uint8)
        panel[:, :img.shape[1]] = vis
        right = bev_panel(bev, msg, obj)
        y0 = max(0, (img.shape[0] - BEV_H) // 2)
        panel[y0:y0 + BEV_H, 1290:1290 + BEV_W] = right

        n_obj = len(obj.objects) if obj is not None else 0
        n_lane = len(msg.lanes)
        n_light = len(tl.lights) if tl is not None else 0
        n_fwd = sum(1 for t in tl.lights if t.forward) if tl is not None else 0
        sec = st // 1_000_000_000
        nsec = st % 1_000_000_000
        lines = ['%s frame=%d stamp=%d.%09d' % (
            self.label, int(msg.frame_index), sec, nsec)]
        plan_txt = 'plan=n/a'
        if self.plan is not None:
            plan_txt = 'plan=%s v_ref=%.1f' % (self.plan.state, self.plan.v_ref)
        v_txt = ''
        if self.ego is not None:
            v_txt = ' v=%.1f' % self.ego.v_long
        lines.append('objects=%d lanes=%d lights=%d(fwd=%d) | %s%s' % (
            n_obj, n_lane, n_light, n_fwd, plan_txt, v_txt))
        legend = 'green=drivable red=obstacle gray=unknown magenta=lane | light: green=forward yellow=corridor red=other white=head'
        if self.control is not None:
            c = self.control
            lines.append('steer=%.2f throttle=%.2f brake=%.2f | %s' % (
                c.steer, c.throttle, c.brake, legend))
        else:
            lines.append(legend)
        for i, text in enumerate(lines):
            put_text(panel, text, (10, 24 + 22 * i), 0.55)

        self.n_seen += 1
        if self.n_seen % self.save_every == 0:
            path = os.path.join(self.out_dir, 'panel_%04d.jpg' % self.n_saved)
            ok, buf = cv2.imencode('.jpg', panel, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_q])
            if ok:
                buf.tofile(path)
                self.n_saved += 1
        if self.n_seen % 20 == 0:
            dt = max(1e-3, time.time() - self.t_start)
            self.get_logger().info('已合成 %d 帧，%.2f Hz，保存 %d 张' % (
                self.n_seen, self.n_seen / dt, self.n_saved))

def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None, help='配置文件路径，缺省为 config/system.yaml')
    ap.add_argument('--out', default=None, help='输出目录，缺省取 panel.out_dir')
    ap.add_argument('--label', default='', help='标题里的数据标签，例如 M18')
    ap.add_argument('--save-every', type=int, default=None, help='每 n 帧保存一张 JPG')
    return ap.parse_known_args(argv)


def main():
    args, ros_args = parse_args()
    cfg = ap_config.load_config(args.config)
    pc = cfg['panel']
    out_dir = args.out or ap_config.resolve_path(cfg, str(pc.get('out_dir', 'output/panels')))
    save_every = args.save_every if args.save_every else int(pc.get('save_every', 1))
    ap_config.spin(lambda c: PanelNode(c, out_dir, args.label, save_every), cfg, ros_args)


if __name__ == '__main__':
    main()
