# -*- coding: utf-8 -*-
"""样例数据节点：把三种车型样例数据接入本工程话题，替代手机桥接与相机节点。

发布：
  /autopilot/camera/image        去畸变并缩放到 eval_width x eval_height 的 bgr8 图像
  /autopilot/camera/camera_info  与发布图像对应的内参（畸变已去除，D 为 0）
  /autopilot/ego/vehicle         EgoState，50 Hz，位姿与速度取自数据集
图像按 sample.fps 抽帧，抽帧间隔取数据集帧率的整数倍，数据时间与墙钟保持 1 倍速。
支持单个片段循环或 --clips 列出的多片段顺序播放，每切换一次片段 segment_id 递增；
--once 在最后一段播完后等待一个周期并退出。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import argparse
import copy
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from autopilot_msgs.msg import EgoState

from ..common import config as ap_config
from . import sample_data
from ..perception.perception_algo import Prep
from ..common.metrics import JsonlWriter

TOPIC_IMAGE = '/autopilot/camera/image'
TOPIC_INFO = '/autopilot/camera/camera_info'
TOPIC_EGO_VEHICLE = '/autopilot/ego/vehicle'
WAIT_SUBSCRIBER_S = 180.0
EGO_HZ = 50.0


def read_raw(fr):
    flag = cv2.IMREAD_REDUCED_COLOR_2 if fr.get('reduced') else cv2.IMREAD_COLOR
    return cv2.imdecode(np.fromfile(str(fr['path']), dtype=np.uint8), flag)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None, help='配置文件路径，缺省为 config/system.yaml')
    ap.add_argument('--vehicle', default=None, help='M18 / logi / s31a，缺省取 sample.vehicle')
    ap.add_argument('--clip', default=None, help='样例片段名，缺省取 sample.clip')
    ap.add_argument('--clips', default=None, help='逗号分隔的多片段顺序列表，覆盖 --clip')
    ap.add_argument('--fps', type=float, default=None, help='图像发布频率上限，缺省取 sample.fps')
    ap.add_argument('--no-loop', action='store_true', help='播完停在最后一帧')
    ap.add_argument('--once', action='store_true', help='播完所有片段后自动退出')
    return ap.parse_known_args(argv)


class SampleNode(Node):
    def __init__(self, cfg):
        super().__init__('autopilot_sample')
        self.cfg = cfg
        self.vehicle = str(cfg['sample'].get('vehicle', 'M18'))
        clips = cfg['sample'].get('clips')
        if clips:
            clip_list = [c.strip() for c in clips if c.strip()]
        else:
            clip_list = ['']
        self.clips = []
        raw0 = None
        for cname in clip_list:
            c = copy.deepcopy(cfg)
            c['sample']['clip'] = cname
            ds = sample_data.load_dataset(c)
            if raw0 is None:
                raw0 = ds['calib_raw']
                self.vehicle = ds['vehicle']
            self.clips.append(dict(clip=ds['clip'], frames=ds['frames'],
                                   track=sample_data.EgoTrack(ds['ego'])))
        raw = raw0
        out_w = int(cfg['perception']['eval_width'])
        out_h = int(cfg['perception']['eval_height'])
        self.out_w, self.out_h = out_w, out_h
        self.prep = Prep(raw['K'], raw['D'], out_w, out_h, raw['src_w'])
        self.K = self.prep.K_eval
        self.frame_id = str(cfg['camera'].get('frame_id', 'camera_front'))
        self.loop = bool(cfg['sample'].get('loop', True))
        self.once = bool(cfg['sample'].get('once', False))
        fps = max(1e-3, float(cfg['sample'].get('fps', 5.0)))
        frames0 = self.clips[0]['frames']
        ts = np.array([f['ts_ns'] for f in frames0], float)
        dt_med = float(np.median(np.diff(ts))) * 1e-9 if len(ts) > 1 else 0.2
        dt_med = dt_med if dt_med > 1e-3 else 0.2
        self.stride = max(1, int(round((1.0 / fps) / dt_med)))
        self.period_ns = int(round(self.stride * dt_med * 1e9))
        self.seg_idx = 0
        self.segment_id = int(cfg['sample'].get('segment_base', 1))
        self.session_id = int(__import__('time').time_ns() // 1000 & 0xFFFFFFFFFFFF) << 16
        self.ego_frame = 0
        self.k = 0
        self.next_due_ns = 0
        self.cur = None            # (数据集时间戳 ns, 墙钟 ns, segment_id)
        self.n_pub = 0
        self.t_start = None
        self.t_wait0 = time.time()
        self.n_wait_log = 0
        self.running = False
        self._done = False
        self.metrics = JsonlWriter('sample')

        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=10)
        self.pub_image = self.create_publisher(Image, TOPIC_IMAGE, qos)
        self.pub_info = self.create_publisher(CameraInfo, TOPIC_INFO, qos)
        self.pub_ego = self.create_publisher(EgoState, TOPIC_EGO_VEHICLE, qos)
        self.info_msg = self._make_info()
        self.timer_wait = self.create_timer(0.5, self._on_wait)
        self.timer_img = None
        self.timer_ego = None
        self.get_logger().info(
            '样例 %s：%d 段（%s），首段 %d 帧，抽帧步长 %d，发布周期 %.3f s，%s' % (
                self.vehicle, len(self.clips), ','.join(c['clip'][-4:] for c in self.clips),
                len(frames0), self.stride, self.period_ns * 1e-9,
                '循环播放' if self.loop else '单次播放'))

    def _make_info(self):
        K = self.K
        info = CameraInfo()
        info.header.frame_id = self.frame_id
        info.height = int(self.out_h)
        info.width = int(self.out_w)
        info.distortion_model = 'plumb_bob'
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.k = [float(x) for x in K.reshape(-1)]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [float(K[0, 0]), 0.0, float(K[0, 2]), 0.0,
                  0.0, float(K[1, 1]), float(K[1, 2]), 0.0,
                  0.0, 0.0, 1.0, 0.0]
        return info

    def _on_wait(self):
        n_sub = self.pub_image.get_subscription_count()
        waited = time.time() - self.t_wait0
        if n_sub == 0 and waited < WAIT_SUBSCRIBER_S:
            self.n_wait_log += 1
            if self.n_wait_log % 10 == 1:
                self.get_logger().info('等待 %s 的订阅者（已等 %.0f s）' % (TOPIC_IMAGE, waited))
            return
        if n_sub == 0:
            self.get_logger().info('等待订阅者超时 %.0f s，开始播放' % waited)
        self.timer_wait.cancel()
        self.running = True
        self.t_start = time.time()
        self.next_due_ns = time.perf_counter_ns()
        half = max(0.005, self.period_ns * 0.5e-9)
        self.timer_img = self.create_timer(half, self._on_image_tick)
        self.timer_ego = self.create_timer(1.0 / EGO_HZ, self._on_ego_tick)
        self.get_logger().info('开始播放 %s %s' % (self.vehicle, self.clips[0]['clip']))

    def _cur_clip(self):
        return self.clips[self.seg_idx]

    def _on_image_tick(self):
        if self._done:
            return
        now_mono = time.perf_counter_ns()
        if now_mono < self.next_due_ns:
            return
        seg = self._cur_clip()
        if self.k >= len(seg['frames']):
            if self.seg_idx + 1 < len(self.clips):
                self.seg_idx += 1
                self.segment_id += 1
                self.k = 0
                seg = self._cur_clip()
                self.get_logger().info('切换片段 %s' % seg['clip'])
            elif self.loop:
                self.seg_idx = 0
                self.segment_id += 1
                self.k = 0
                seg = self._cur_clip()
                self.get_logger().info('循环回到片段 %s' % seg['clip'])
            elif self.once:
                self._done = True
                self.metrics.write(dict(event='done', n_pub=self.n_pub, t_mono_ns=time.perf_counter_ns()))
                self.create_timer(0.3, self._shutdown)
                return
            else:
                return
        fr = seg['frames'][self.k]
        raw = read_raw(fr)
        self.k += self.stride
        if raw is None:
            self.get_logger().info('图像读取失败：%s' % fr['tag'])
            self.next_due_ns = max(self.next_due_ns + self.period_ns, now_mono)
            return
        img = self.prep(raw)
        now_ns = self.get_clock().now().nanoseconds
        msg = Image()
        msg.header.stamp.sec = int(now_ns // 1_000_000_000)
        msg.header.stamp.nanosec = int(now_ns % 1_000_000_000)
        msg.header.frame_id = self.frame_id
        msg.height = int(self.out_h)
        msg.width = int(self.out_w)
        msg.encoding = 'bgr8'
        msg.step = int(self.out_w * 3)
        msg.data = np.ascontiguousarray(img).reshape(-1).tobytes()
        self.pub_image.publish(msg)
        info = self.info_msg
        info.header.stamp.sec = msg.header.stamp.sec
        info.header.stamp.nanosec = msg.header.stamp.nanosec
        self.pub_info.publish(info)
        self.cur = (int(fr['ts_ns']), now_ns, int(self.segment_id))
        if self.n_pub == 0:
            self._on_ego_tick()
        self.next_due_ns = max(self.next_due_ns + self.period_ns, now_mono)
        self.n_pub += 1
        self.metrics.write(dict(event='frame', seq=self.n_pub, segment_id=self.segment_id,
                                clip=self._cur_clip()['clip'], ds_ts_ns=int(fr['ts_ns']),
                                wall_stamp_ns=int(now_ns), pub_mono_ns=time.perf_counter_ns(),
                                due_mono_ns=int(self.next_due_ns - self.period_ns),
                                dropped_prev=int(max(0, (self.next_due_ns - self.period_ns - now_mono) // self.period_ns))))
        if self.n_pub % 20 == 0:
            dt = max(1e-3, time.time() - self.t_start)
            self.get_logger().info('已发布 %d 帧，%.2f Hz，当前 %s' % (
                self.n_pub, self.n_pub / dt, fr['tag']))

    def _shutdown(self):
        try:
            rclpy.shutdown()
        except Exception:
            pass

    def _on_ego_tick(self):
        if self.cur is None:
            return
        self.ego_frame += 1
        now_ns = self.get_clock().now().nanoseconds
        ds_t = self.cur[0] + (now_ns - self.cur[1])
        seg = self._cur_clip()
        st = seg['track'].state_at(ds_t)
        out = EgoState()
        out.header.stamp.sec = int(now_ns // 1_000_000_000)
        out.header.stamp.nanosec = int(now_ns % 1_000_000_000)
        out.header.frame_id = 'ego'
        out.v_long = st['v_long']
        out.v_lat = st['v_lat']
        out.yaw_rate = st['yaw_rate']
        out.heading = st['heading']
        out.x = st['x']
        out.y = st['y']
        out.steer_deg = 0.0
        out.source = 1
        out.valid = True
        out.segment_id = int(self.cur[2])
        out.session_id = int(self.session_id & 0xFFFFFFFFFFFFFFFF)
        out.source_id = 'sample'
        out.frame_index = int(self.ego_frame)
        self.pub_ego.publish(out)


def main():
    args, ros_args = parse_args()
    cfg = ap_config.load_config(args.config)
    if args.vehicle:
        cfg['sample']['vehicle'] = args.vehicle
    if args.clip is not None:
        cfg['sample']['clip'] = args.clip
    if args.clips:
        cfg['sample']['clips'] = [c.strip() for c in args.clips.split(',') if c.strip()]
    if args.fps:
        cfg['sample']['fps'] = float(args.fps)
    if args.no_loop:
        cfg['sample']['loop'] = False
    if args.once:
        cfg['sample']['once'] = True
        cfg['sample']['loop'] = False
    cfg['system']['data_source'] = 'sample'
    ap_config.spin(SampleNode, cfg, ros_args)


if __name__ == '__main__':
    main()
