# -*- coding: utf-8 -*-
"""感知节点：目标检测与 3D 定位、可行驶区域、车道线三条主路加异步红绿灯分支。

- 图像回调只把帧放入有界队列；常驻工作线程取帧处理，队列最多保留一张待处理帧（latest），
  被覆盖帧计入跳帧。主路处理完立即发布，不被慢分支阻塞。
- 红绿灯三模型默认在独立线程按 traffic_light.hz 处理最近帧，使用该帧自身时间戳发布；
  mode=sync 时保持与主路同回调，作为对照基线。
- 首帧风险候选：2D 尚未达到确认条件的新目标若通过几何与置信度门限，以 confirm_state=0
  进入 objects，首个风险帧即可被规划安全监控使用；稳定轨迹确认另行按命中次数完成。
- 自车位姿由 EgoPoseTracker 维护，片段切换、时间回退清空跟踪器与历史。
- 坐标：算法内部几何（locate_box、lane_algo、bev_drivable_from_mask、红绿灯反投影）为相机地面系 cf
  （x 右、y 前，与相机外参同口径）；本节点在出消息处一次换到 ego（FLU：x 前、y 左）：Object3D
  位置/速度/yaw、Lane 折线、BevGrid 栅格都是 ego 系。BevGrid 栅格函数直接按 ego FLU 布局输出。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import array
import collections
import math
import os
import threading
import time

import numpy as np
import torch
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from autopilot_msgs.msg import (EgoState, Object3D, Object3DArray, BevGrid, Lane, LaneArray,
                                TrafficLight, TrafficLightArray)

from ..common import config as ap_config
from ..common.config import stamp_ns, set_stamp
from ..localization.ego_odometry import EgoPoseTracker
from ..sensor_bridge.camera_input import image_error, validate_calibration
from ..common.geometry import (BEV, BEV_NX, BEV_NY, Tracker, cf_to_ego, ego_to_cf, ego_to_world,
                       world_to_ego, vel_world_to_ego, wrap_angle)
from .track2d import Track2D, nms_merged
from .perception_algo import (Prep, Detector, DrivableModel, DrivableEngine, locate_box,
                              bev_from_objects, bev_drivable_from_mask)
from .lane_algo import LanePredictor
from .traffic_light_algo import TrafficLightDetector, classify as classify_traffic_lights, tl_child_main
from ..common.metrics import JsonlWriter
from ..common.meta import new_session_id, make_stamp

TOPIC_EGO = '/autopilot/ego/state'
TOPIC_OBJECTS = '/autopilot/perception/objects'
TOPIC_BEV = '/autopilot/perception/bev'
TOPIC_LANES = '/autopilot/perception/lanes'
TOPIC_TRAFFIC_LIGHTS = '/autopilot/perception/traffic_lights'


class PerceptionNode(Node):
    def __init__(self, cfg):
        super().__init__('autopilot_perception')
        self.cfg = cfg
        pc = cfg['perception']
        det = pc['detection']
        cal = ap_config.load_calib(cfg)
        validate_calibration(cal)
        self.camera_cal = cal
        self.camera_frame_id = ap_config.camera_input_frame(cfg, cal)
        self.camera_max_age_ns = int(float(cfg['system']['stale_s']) * 1e9)
        if not cal.get('calibrated', False):
            self.get_logger().warning('当前前视相机标定标记为未实测，输出仅供调试')
        device = str(pc.get('device', 'cuda'))
        self.z_ground = float(cal.get('z_ground', 0.0))
        self.out_w, self.out_h = int(pc['eval_width']), int(pc['eval_height'])
        self.prep = Prep(cal['K'], cal['D'], self.out_w, self.out_h, float(cal['width']))
        self.K_eval = self.prep.K_eval
        self.T = np.asarray(cal['T_vehicle_to_camera'], float)
        self.detector = Detector(ap_config.resolve_path(cfg, det['weight']),
                                 device=0 if device == 'cuda' else device,
                                 imgsz=det.get('imgsz'),
                                 conf=det.get('conf', 0.25),
                                 quantize=det.get('quantize'),
                                 class_map=det.get('class_map'),
                                 size_prior=det.get('size_prior'))
        use_cuda = str(device).startswith('cuda') and torch.cuda.is_available()
        drv_engine = pc.get('drivable_engine')
        drv_engine_path = ap_config.resolve_path(cfg, drv_engine) if drv_engine else None
        if use_cuda and drv_engine_path and os.path.exists(drv_engine_path):
            self.drivable = DrivableEngine(drv_engine_path, device=device)
            self.get_logger().info('可行驶区域使用 TensorRT 引擎：%s' % drv_engine_path)
        else:
            self.drivable = DrivableModel(ap_config.resolve_path(cfg, pc['drivable_weight']), device=device)
        lane_engine = pc.get('lane_engine')
        lane_engine_path = ap_config.resolve_path(cfg, lane_engine) if lane_engine else None
        if use_cuda and lane_engine_path and os.path.exists(lane_engine_path):
            self.lane = LanePredictor(repo=ap_config.resolve_path(cfg, pc['lane_repo']),
                                      ckpt=None, device=device, conf=pc.get('lane_conf'),
                                      amp=False, engine=lane_engine_path)
            self.get_logger().info('车道线使用 TensorRT 引擎：%s' % lane_engine_path)
        else:
            self.lane = LanePredictor(repo=ap_config.resolve_path(cfg, pc['lane_repo']),
                                      ckpt=ap_config.resolve_path(cfg, pc['lane_ckpt']),
                                      device=device, conf=pc.get('lane_conf'),
                                      amp=bool(pc.get('lane_amp', False)))
        self.det_conf = float(det.get('conf', 0.25))
        self.tl_cfg = dict(pc.get('traffic_light') or {})
        self.tl = None
        self.tl_remote = False
        self.tl_conn = None
        self.tl_proc = None
        tl_mode_cfg = str(self.tl_cfg.get('mode', 'async'))
        if bool(self.tl_cfg.get('enabled', False)):
            box_w = self._pick_weight(cfg, self.tl_cfg.get('box_engine'), self.tl_cfg.get('box_weight'),
                                      use_cuda)
            head_w = self._pick_weight(cfg, self.tl_cfg.get('head_engine'), self.tl_cfg.get('head_weight'),
                                       use_cuda)
            color_w = self._pick_weight(cfg, self.tl_cfg.get('color_engine'), self.tl_cfg.get('color_weight'),
                                        use_cuda)
            if box_w and head_w:
                if tl_mode_cfg == 'async':
                    # 红绿灯慢分支在独立进程运行，避免与主感知争用 GIL、CPU 与默认 CUDA 流
                    import multiprocessing as mp
                    ctx = mp.get_context('spawn')
                    parent_conn, child_conn = ctx.Pipe()
                    self.tl_proc = ctx.Process(
                        target=tl_child_main,
                        args=(child_conn, box_w, head_w, color_w, 0 if device == 'cuda' else device,
                              self.tl_cfg.get('imgsz'), self.tl_cfg.get('box_conf', 0.25),
                              self.tl_cfg.get('head_conf', 0.25), self.tl_cfg.get('color_conf', 0.25)),
                        name='perception-tl-proc', daemon=True)
                    self.tl_proc.start()
                    child_conn.close()
                    ready = None
                    deadline = time.time() + 180.0
                    while time.time() < deadline:
                        if parent_conn.poll(0.5):
                            ready = parent_conn.recv()
                            break
                        if not self.tl_proc.is_alive():
                            break
                    if ready and ready[0] == 'ready':
                        self.tl_conn = parent_conn
                        self.tl_remote = True
                    else:
                        self.get_logger().info('红绿灯异步进程启动失败：%r' % (ready,))
                        try:
                            parent_conn.close()
                        except Exception:
                            pass
                        try:
                            self.tl_proc.terminate()
                        except Exception:
                            pass
                        self.tl_proc = None
                    if self.tl_remote:
                        self.get_logger().info('红绿灯使用独立进程：灯框 %s，灯头 %s，颜色 %s' % (
                            box_w, head_w, color_w or '未配置（HSV 规则）'))
                else:
                    self.tl = TrafficLightDetector(
                        box_w, head_w, device=0 if device == 'cuda' else device,
                        imgsz=self.tl_cfg.get('imgsz'), box_conf=self.tl_cfg.get('box_conf', 0.25),
                        head_conf=self.tl_cfg.get('head_conf', 0.25),
                        color_weight=color_w, color_conf=self.tl_cfg.get('color_conf', 0.25))
                    self.get_logger().info('红绿灯使用：灯框 %s，灯头 %s，颜色 %s' % (
                        box_w, head_w, color_w or '未配置（HSV 规则）'))
            else:
                self.get_logger().info('红绿灯权重缺失，该分支不启用')
        self.tl_mode = tl_mode_cfg if (self.tl is not None or self.tl_remote) else 'off'
        self.tl_hz = float(self.tl_cfg.get('hz', 2.0))
        self.parallel = bool(pc.get('parallel', False))
        n_route = 4 if (self.tl is not None and self.tl_mode == 'sync') else 3
        self._streams = ([torch.cuda.Stream() for _ in range(n_route)]
                         if self.parallel and device == 'cuda' and torch.cuda.is_available() else None)
        # 常驻推理线程池：每帧新建带 CUDA 流的线程会在驱动层持续泄漏宿主内存（30 min 热稳态 RSS 增至 24 GB 并降频）
        self._pool = None
        if self.parallel:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=max(4, n_route),
                                            thread_name_prefix='perception-infer')
        self.method = str(pc.get('locate_method', 'hybrid'))
        self.hybrid_y_max = float(pc.get('hybrid_y_max', 35.0))
        self.nms_iou = float(pc.get('nms_iou', 0.55))
        t2 = pc.get('track2d', {})
        self.track2d = Track2D(iou=float(t2.get('iou', 0.3)), center_gate=float(t2.get('center_gate', 0.6)),
                               min_hits=int(t2.get('min_hits', 3)), max_age=int(t2.get('max_age', 2)),
                               ema=float(t2.get('ema', 0.6)), hi_conf=t2.get('hi_conf'),
                               hi_min_hits=int(t2.get('hi_min_hits', 1)))
        tk = pc['tracker']
        self.tracker = Tracker(gate=float(tk['gate']), max_age=int(tk['max_age']),
                               process_noise=float(tk['process_noise']),
                               meas_std=float(tk['meas_std']),
                               gate_k=float(tk.get('gate_k', 0.0)),
                               meas_k=float(tk.get('meas_k', 0.0)),
                               coast=int(tk.get('coast', 0)),
                               t2_gate_mult=float(tk.get('t2_gate_mult', 3.0)))
        self.min_hits = int(pc.get('min_track_hits', 2))
        rcfg = dict(pc.get('risk') or {})
        self.risk_enabled = bool(rcfg.get('enabled', True))
        self.risk_conf = float(rcfg.get('conf_min', 0.35))
        self.risk_horizon = float(rcfg.get('horizon_m', 60.0))
        self.risk_corridor = float(rcfg.get('corridor_half_w', 1.35))
        self.ego = EgoPoseTracker(cfg, wheelbase=float(cfg.get('control', {}).get('wheelbase', 3.005)))
        self.queue_mode = str(pc.get('queue', 'latest'))
        # 启动阶段完成三个引擎与红绿灯模型的加载和一次预热推理，避免运行中懒加载造成秒级停顿与跳帧
        try:
            dummy = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)
            small_w = self.prep(dummy)
            self._infer_routes(small_w, include_tl=False)
            if self.tl is not None:
                self.tl.predict(small_w)
        except Exception as e:
            self.get_logger().info('预热推理异常：%r' % (e,))
        # 预热后处理、定位与栅格路径，避免首个有效帧耗时明显高于稳态
        try:
            mask = np.zeros((self.out_h, self.out_w), dtype=bool)
            mask[self.out_h // 2:, self.out_w // 4:3 * self.out_w // 4] = True
            bev_drivable_from_mask(mask, self.K_eval, self.T, self.z_ground)
            bev_from_objects([dict(x=0.0, y=10.0, z=0.5, L=4.5, W=1.8, H=1.5, yaw=0.0)])
            box = [self.out_w * 0.35, self.out_h * 0.45, self.out_w * 0.5, self.out_h * 0.75]
            d = dict(cls='car', class_id=0, raw_cls='car', box=box, score=0.9, size_prior=None)
            nms_merged([d], self.nms_iou)
            self._decide_method(d, box)
            self._locate(d)
            self.track2d.update([], decide=self._decide_method, return_all=True)
            self.tracker.update(0.0, [])
            self.track2d.reset()
            self.tracker.reset()
        except Exception:
            pass
        # 预热对象（模型、标定与缓冲区）移入永久代，避免运行期分代回收扫描大量常驻对象造成回调长尾
        try:
            import gc
            gc.collect()
            gc.freeze()
        except Exception:
            pass

        qos_img = ap_config.camera_qos(cfg, depth=2)
        qos_ego = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=50)
        qos_out = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub_objects = self.create_publisher(Object3DArray, TOPIC_OBJECTS, qos_out)
        self.pub_bev = self.create_publisher(BevGrid, TOPIC_BEV, qos_out)
        self.pub_lanes = self.create_publisher(LaneArray, TOPIC_LANES, qos_out)
        self.pub_traffic_lights = self.create_publisher(TrafficLightArray, TOPIC_TRAFFIC_LIGHTS, qos_out)
        self.create_subscription(EgoState, TOPIC_EGO, self._on_ego, qos_ego)
        self.create_subscription(Image, ap_config.camera_topic(cfg), self._on_image, qos_img)

        self.metrics = JsonlWriter('perception')
        self.session_id = new_session_id()
        self.source_id = str(cfg['system'].get('data_source', 'phone'))
        self.frame_index = 0
        self.t_start = time.time()
        self.t_proc = 0.0
        self.t_lat = 0.0
        self.n_skip = 0
        self.n_dropped = 0
        self.n_reset = 0
        self.n_pose_wait = 0
        self._last_stamp = None
        self._prev_seg = None
        self._last_lanes = None
        self._last_lanes_stamp = 0
        self._seq = 0
        # 主路工作线程与有界队列
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue = collections.deque()
        self._queue_max = 1 if self.queue_mode == 'latest' else 0
        self._stop = False
        self._tl_raw = None
        self._tl_disabled = False
        self._tl_cond = threading.Condition(threading.Lock())
        self._tl_is_lane = self.tl_mode == 'async'
        self._worker = threading.Thread(target=self._main_loop, name='perception-main', daemon=True)
        self._worker.start()
        self._tl_worker = None
        if self._tl_is_lane:
            self._tl_worker = threading.Thread(target=self._tl_loop, name='perception-tl', daemon=True)
            self._tl_worker.start()

    @staticmethod
    def _pick_weight(cfg, engine, weight, use_cuda):
        if use_cuda and engine:
            p = ap_config.resolve_path(cfg, engine)
            if os.path.exists(p):
                return p
        if weight:
            p = ap_config.resolve_path(cfg, weight)
            if os.path.exists(p):
                return p
        return None

    # ------------------------------------------------------------ 订阅
    def _on_ego(self, msg):
        if msg.valid:
            self.ego.update(stamp_ns(msg), msg.x, msg.y, msg.heading, msg.v_long,
                            msg.yaw_rate, getattr(msg, 'steer_deg', 0.0), True,
                            getattr(msg, 'segment_id', 0))

    def _on_image(self, msg):
        t_recv = time.perf_counter_ns()
        error = image_error(msg, self.camera_cal, self.camera_frame_id,
                            self.get_clock().now().nanoseconds, self.camera_max_age_ns)
        if error:
            self.get_logger().warning(error, throttle_duration_sec=2.0)
            return
        with self._cond:
            if self._queue_max == 1 and len(self._queue) >= 1:
                self._queue.popleft()
                self.n_dropped += 1
            self._queue.append((msg, t_recv, time.perf_counter_ns()))
            self._cond.notify()
        if self._tl_is_lane:
            with self._tl_cond:
                self._tl_raw = (msg, t_recv)
                self._tl_cond.notify()

    # ------------------------------------------------------------ 推理
    def _infer_routes(self, small, include_tl=False):
        fns = [lambda: self.detector.predict(small, conf=self.det_conf),
               lambda: self.drivable.infer(small),
               lambda: self.lane.predict(small, self.K_eval, self.T, self.z_ground)]
        if include_tl and self.tl is not None:
            fns.append(lambda: self.tl.predict(small))
        if not self.parallel or self._pool is None:
            return [f() for f in fns]

        def work(i, fn):
            if self._streams is not None and i < len(self._streams):
                with torch.cuda.stream(self._streams[i]):
                    return fn()
            return fn()

        futs = [self._pool.submit(work, i, fn) for i, fn in enumerate(fns)]
        return [fu.result() for fu in futs]

    def _decide_method(self, d, box):
        if self.method in ('contact', 'width'):
            return self.method
        touch = box[3] >= self.out_h - 3
        rc = locate_box(box, d['cls'], self.K_eval, self.T, self.z_ground,
                        size_prior=d.get('size_prior'), method='contact', img_h=self.out_h)
        if (not touch) and rc is not None and rc['y'] <= self.hybrid_y_max:
            return 'contact'
        return 'width'

    def _locate(self, d):
        m = d.get('method') or self.method
        kw = dict(size_prior=d.get('size_prior'), img_h=self.out_h, hybrid_y_max=self.hybrid_y_max)
        r = locate_box(d['box'], d['cls'], self.K_eval, self.T, self.z_ground, method=m, **kw)
        if r is None and m in ('contact', 'width'):
            other = 'width' if m == 'contact' else 'contact'
            r = locate_box(d['box'], d['cls'], self.K_eval, self.T, self.z_ground, method=other, **kw)
        return r

    def _is_risk_geom(self, x_e, y_e):
        """ego FLU 下目标是否落在自车前方纵向通道内（x 前、y 左）。"""
        return (0.0 < x_e <= self.risk_horizon) and abs(y_e) <= self.risk_corridor

    def _is_risk_cf(self, x_r, y_f):
        """cf 系（locate_box 输出）下的风险几何，先换到 ego 再判。"""
        return self._is_risk_geom(*cf_to_ego(x_r, y_f))

    # ------------------------------------------------------------ 主路工作线程
    def _main_loop(self):
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait(0.1)
                if self._stop:
                    return
                msg, t_recv, _ = self._queue.popleft()
            try:
                self._process_frame(msg, t_recv)
            except Exception as e:  # 单帧异常不终止工作线程，记录后继续
                self.get_logger().info('感知帧处理异常：%r' % (e,))
                try:
                    self.metrics.write({'event': 'error', 'err': repr(e)})
                except Exception:
                    pass

    def _reset_state(self, reason):
        self.tracker.reset()
        self.track2d.reset()
        self._last_stamp = None
        self.n_reset += 1
        self.get_logger().info('片段复位：%s' % reason)

    def _get_pose_wait(self, stamp):
        for _ in range(15):
            pose, status, q = self.ego.pose_at(stamp)
            # 首帧图像时间戳可能略早于首条自车状态历史起点，此时接受 80 ms 内的 hold 外推
            if pose is not None and status in ('interp', 'hold'):
                return pose, status, q
            self.n_pose_wait += 1
            time.sleep(0.02)
        pose, status, q = self.ego.pose_at(stamp)
        return (pose if status != 'invalid' else None), status, q

    def _process_frame(self, msg, t_recv):
        stamp = stamp_ns(msg)
        mono_start = time.perf_counter_ns()
        seg = self.ego.segment_id
        if self._prev_seg is None:
            self._prev_seg = seg
        elif seg != self._prev_seg:
            self._prev_seg = seg
            self._reset_state('segment')
        if self._last_stamp is not None and (stamp < self._last_stamp - 1_000_000 or
                                             stamp - self._last_stamp > 2_500_000_000):
            self._reset_state('time_jump')
        pose, pstatus, pq = self._get_pose_wait(stamp)
        if pose is None:
            self.n_skip += 1
            self.metrics.write(dict(event='frame', seq=self._seq, stamp_ns=stamp,
                                    recv_mono_ns=t_recv, start_mono_ns=mono_start,
                                    end_mono_ns=time.perf_counter_ns(), published=False,
                                    reason='no_pose', dropped_total=self.n_dropped))
            self._seq += 1
            return
        self._last_stamp = stamp
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        small = self.prep(img)
        res = self._infer_routes(small, include_tl=(self.tl_mode == 'sync'))
        dets, mask, lanes = res[0], res[1], res[2]
        tl_det = res[3] if len(res) > 3 else None
        dets = nms_merged(dets, self.nms_iou)
        confirmed, provisional = self.track2d.update(dets, decide=self._decide_method,
                                                     return_all=True)
        objs = []
        for d in confirmed:
            r = self._locate(d)
            if r is None:
                continue
            r['cls'] = d['cls']
            r['raw_cls'] = d.get('raw_cls')
            r['class_id'] = int(d['class_id'])
            r['score'] = d['score']
            r['track2d_id'] = int(d['track2d_id'])
            r['risk'] = self._is_risk_cf(r['x'], r['y'])
            objs.append(r)
        prov_objs = []
        if self.risk_enabled:
            for d in provisional:
                if float(d.get('score', 0.0)) < self.risk_conf:
                    continue
                r = self._locate(d)
                if r is None:
                    continue
                if not self._is_risk_cf(r['x'], r['y']):
                    continue
                r['cls'] = d['cls']
                r['class_id'] = int(d['class_id'])
                r['score'] = d['score']
                r['track2d_id'] = int(d['track2d_id'])
                r['risk'] = True
                r['provisional'] = True
                prov_objs.append(r)
        drivable, valid = bev_drivable_from_mask(mask, self.K_eval, self.T, self.z_ground)
        pose_tuple = (float(pose[0]), float(pose[1]), float(pose[2]))
        preds = []
        for o in objs + prov_objs:
            wx, wy = ego_to_world(pose_tuple, *cf_to_ego(o['x'], o['y']))
            preds.append(dict(cls=o['cls'], x=wx, y=wy, dist=float(o['y']),
                              track2d_id=int(o['track2d_id']), obj=o,
                              provisional=bool(o.get('provisional', False))))
        try:
            tracks = self.tracker.update(stamp * 1e-9, preds)
        except Exception as e:
            self.get_logger().info('跟踪器异常：%r' % (e,))
            self.tracker.reset()
            tracks = []
        self.frame_index += 1
        arr = Object3DArray()
        set_stamp(arr, stamp)
        arr.header.frame_id = 'ego'
        arr.frame_index = self.frame_index
        boxes = []
        n_prov_out = 0
        for tr in tracks:
            o = tr['pw']['obj']
            provisional = bool(tr.get('provisional', False))
            if provisional and int(tr['hits']) < self.min_hits:
                if not bool(o.get('risk', False)):
                    continue
                confirm = 0
            else:
                if int(tr['hits']) < self.min_hits:
                    continue
                confirm = 1
            # 跟踪器世界系 -> 当前 ego FLU（x 前、y 左）；对象消息按 ego 输出
            x_e, y_e = world_to_ego(pose_tuple, tr['wx'], tr['wy'])
            vx, vy = vel_world_to_ego(pose_tuple, tr['vxw'], tr['vyw'])
            # 朝向：locate_box 的 yaw 在 cf 系（0 指右、pi/2 指前），转到 ego FLU（0 指前、pi/2 指左）
            # 即 yaw_e = yaw_cf - pi/2；车辆朝向不受自车航向旋转影响（只与相对朝向有关）
            yaw_e = wrap_angle(float(o['yaw']) - math.pi / 2.0)
            m = Object3D()
            m.track_id = int(tr['track_id'])
            m.class_id = int(o['class_id'])
            m.class_name = str(o['cls'])
            m.confidence = float(o['score']) * (0.5 ** int(tr['missed']) if tr['extrapolated'] else 1.0)
            m.x, m.y, m.z = float(x_e), float(y_e), float(o['z'])
            m.length, m.width, m.height = float(o['L']), float(o['W']), float(o['H'])
            m.yaw = float(yaw_e)
            m.vx, m.vy = float(vx), float(vy)
            m.tracked = True
            m.obs_age = float(tr.get('obs_age_s', 0.0))
            m.confirm_state = int(confirm)
            speed = float(np.hypot(tr['vxw'], tr['vyw']))
            m.motion_state = 2 if (speed > 1.0 and int(tr['hits']) >= 3) else 0
            m.risk = bool(self._is_risk_geom(x_e, y_e))
            m.sigma_x = float(tr.get('sigma_x', 0.0))
            m.sigma_y = float(tr.get('sigma_y', 0.0))
            m.sigma_vx = float(tr.get('sigma_vx', 0.0))
            m.sigma_vy = float(tr.get('sigma_vy', 0.0))
            m.occluded_frames = int(tr['missed'])
            arr.objects.append(m)
            if confirm == 0:
                n_prov_out += 1
            if confirm == 1 and not tr['extrapolated']:
                # bev_from_objects 吃 cf 框（locate_box 原始 yaw 为 cf 朝向），与 BEV IPM 同一 cf 输入口径
                x_r, y_f = ego_to_cf(x_e, y_e)
                boxes.append(dict(x=x_r, y=y_f, z=o['z'], L=o['L'], W=o['W'], H=o['H'], yaw=o['yaw']))
        obs, hgt = bev_from_objects(boxes)

        bev = BevGrid()
        set_stamp(bev, stamp)
        bev.header.frame_id = 'ego'
        bev.frame_index = self.frame_index
        bev.x_min = float(BEV['x_min'])
        bev.y_min = float(BEV['y_min'])
        bev.resolution = float(BEV['res'])
        bev.nx = int(BEV_NX)
        bev.ny = int(BEV_NY)
        dq = np.where(valid, np.round(np.clip(drivable, 0.0, 1.0) * 255.0), -1.0)
        # 直接以类型化 array 字节拷贝写入 ROS 字段，避免 7 万格逐元素 Python 整数列表转换
        a_drv = array.array('h')
        a_drv.frombytes(dq.astype(np.int16).reshape(-1).tobytes())
        bev.drivable = a_drv
        a_obs = array.array('B')
        a_obs.frombytes(((obs > 0.5).astype(np.uint8) * 255).reshape(-1).tobytes())
        bev.obstacle = a_obs
        a_h = array.array('H')
        a_h.frombytes(np.clip(np.round(hgt * 100.0), 0, 65535).astype(np.uint16).reshape(-1).tobytes())
        bev.height_cm = a_h
        a_val = array.array('B')
        a_val.frombytes((valid.astype(np.uint8) * 255).reshape(-1).tobytes())
        bev.valid = a_val

        la = LaneArray()
        set_stamp(la, stamp)
        la.header.frame_id = 'ego'
        la.frame_index = self.frame_index
        for l in lanes:
            lm = Lane()
            lm.score = float(l['score'])
            # lane_algo 输出 cf（x 右、y 前）：ego_x = cf_y，ego_y = -cf_x；Lane 消息按 ego FLU 输出
            ex, ey = cf_to_ego(np.asarray(l['x'], float), np.asarray(l['y'], float))
            lm.x = [float(v) for v in ex]
            lm.y = [float(v) for v in ey]
            lm.lane_id = 0
            n = len(lm.x)
            if n > 0:
                # side 取近段横向位置（ego y 左正）：左侧边界 y>0
                mean_y = float(np.mean(lm.y[:max(1, int(n * 0.4))]))
                lm.side = 1 if mean_y > 0.0 else 2
                lm.vis_y_max = float(np.max(lm.x))
            else:
                lm.side = 0
                lm.vis_y_max = 0.0
            lm.quality = float(l['score'])
            lm.extrapolated = False
            la.lanes.append(lm)
        self._last_lanes = lanes
        self._last_lanes_stamp = stamp

        tl_arr = None
        n_forward = 0
        if self.tl is not None and self.tl_mode == 'sync':
            tl_arr, n_forward = self._classify_publish_tl(tl_det, small, lanes, stamp,
                                                          self.frame_index)
        mono_end = time.perf_counter_ns()
        end_wall = self.get_clock().now().nanoseconds
        self.t_proc += (mono_end - mono_start) * 1e-9
        self.t_lat += (end_wall - stamp) * 1e-6
        self.metrics.write(dict(event='frame', seq=self._seq, frame_index=self.frame_index,
                                stamp_ns=stamp,
                                recv_mono_ns=t_recv, start_mono_ns=mono_start,
                                end_mono_ns=mono_end, end_wall_ns=int(end_wall), published=True,
                                dropped_total=self.n_dropped,
                                pose_status=pstatus, n_obj=len(arr.objects), n_prov=n_prov_out,
                                n_lane=len(la.lanes), n_tl=(len(tl_arr.lights) if tl_arr else 0)))
        self._seq += 1
        # 元数据：会话、片段、输入/输出时间与耗时（同一帧四路分支共用）
        seg = int(getattr(self.ego, 'segment_id', 0) or 0)
        out_ns = int(self.get_clock().now().nanoseconds)
        compute_ms = float((mono_end - mono_start) * 1e-6)
        from ..common.meta import fill_meta, STATUS_RUNNING
        for _msg in (arr, bev, la, tl_arr):
            if _msg is not None:
                fill_meta(_msg, self.session_id, seg, True, STATUS_RUNNING, '',
                          stamp, out_ns, compute_ms, source_id=self.source_id,
                          frame_index=self.frame_index)
        # 先记录处理完成时间再发布，保证观测“处理完成”时间不晚于下游收到消息后的规划时间
        self.pub_objects.publish(arr)
        self.pub_bev.publish(bev)
        self.pub_lanes.publish(la)
        if tl_arr is not None:
            self.pub_traffic_lights.publish(tl_arr)

    def _classify_publish_tl(self, tl_det, small, lanes, stamp, frame_index,
                             seg=None, out_ns=None, compute_ms=0.0):
        c = self.tl_cfg
        tl_list = classify_traffic_lights(
            tl_det, small, lanes, self.K_eval, self.T, self.z_ground,
            head_expand=float(c.get('head_expand', 0.3)),
            vehicle_classes=tuple(c.get('vehicle_classes', ())),
            forward_types=tuple(c.get('forward_types', ())),
            light_height=float(c.get('light_height', 5.0)),
            corridor_margin=float(c.get('corridor_margin', 0.5)),
            lane_width=float(c.get('lane_width', 3.5)),
            v_min=int(c.get('v_min', 130)), s_min=int(c.get('s_min', 70)),
            min_lit=int(c.get('min_lit', 12)))
        tl_arr = TrafficLightArray()
        set_stamp(tl_arr, stamp)
        tl_arr.header.frame_id = 'ego'
        tl_arr.frame_index = int(frame_index)
        tl_arr.session_id = int(self.session_id) & 0xFFFFFFFFFFFFFFFF
        tl_arr.segment_id = int(seg if seg is not None else (getattr(self.ego, 'segment_id', 0) or 0))
        tl_arr.source_id = self.source_id
        tl_arr.result_valid = True
        tl_arr.status = 'RUNNING'
        tl_arr.reason = ''
        tl_arr.input_stamp = make_stamp(stamp)
        tl_arr.output_stamp = make_stamp(int(out_ns if out_ns is not None
                                             else self.get_clock().now().nanoseconds))
        tl_arr.compute_ms = float(compute_ms)
        n_forward = 0
        for t in tl_list:
            m = TrafficLight()
            m.box_class = str(t['box_class'])
            m.box_score = float(t['box_score'])
            m.box = [float(v) for v in t['box']]
            m.head_count = int(t['head_count'])
            m.head_type = str(t['head_type'])
            m.head_score = float(t['head_score'])
            m.head_box = [float(v) for v in t['head_box']]
            m.color = int(t['color'])
            m.in_corridor = bool(t['in_corridor'])
            m.forward = bool(t['forward'])
            m.located = bool(t['located'])
            m.x = float(t['x'])
            m.y = float(t['y'])
            tl_arr.lights.append(m)
            n_forward += 1 if t['forward'] else 0
        return tl_arr, n_forward

    # ------------------------------------------------------------ 异步红绿灯线程
    def _tl_loop(self):
        period = 1.0 / max(self.tl_hz, 0.1)
        last_run = 0.0
        while not self._stop:
            if self._tl_disabled:
                time.sleep(0.1)
                continue
            with self._tl_cond:
                if self._tl_raw is None:
                    self._tl_cond.wait(0.05)
                raw = self._tl_raw
            if raw is None:
                continue
            now = time.monotonic()
            if now - last_run < period:
                time.sleep(min(0.02, period - (now - last_run)))
                continue
            with self._tl_cond:
                raw = self._tl_raw
                self._tl_raw = None
            if raw is None:
                continue
            last_run = time.monotonic()
            msg, t_recv = raw
            try:
                self._tl_process(msg, t_recv)
            except Exception as e:
                self.metrics.write({'event': 'tl_error', 'err': repr(e)})
                self.get_logger().info('红绿灯异步分支异常：%r' % (e,))
                if self.tl_remote:
                    self._tl_disabled = True

    def _tl_process(self, msg, t_recv):
        stamp = stamp_ns(msg)
        t0 = time.perf_counter_ns()
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        small = self.prep(img)
        if self.tl_remote:
            if self.tl_conn is None or not self.tl_proc.is_alive():
                raise RuntimeError('红绿灯异步进程不可用')
            shape = small.shape
            self.tl_conn.send((stamp, shape, np.ascontiguousarray(small).tobytes()))
            reply = self.tl_conn.recv()
            if not reply or reply[0] != 'ok':
                raise RuntimeError('红绿灯异步进程返回错误：%r' % (reply,))
            tl_det = reply[2]
        else:
            tl_det = self.tl.predict(small)
        lanes = self._last_lanes if (self._last_lanes is not None and
                                     abs(stamp - self._last_lanes_stamp) < 1_000_000_000) else []
        seg = int(getattr(self.ego, 'segment_id', 0) or 0)
        out_ns = int(self.get_clock().now().nanoseconds)
        arr, n_forward = self._classify_publish_tl(tl_det, small, lanes, stamp, self.frame_index,
                                                   seg=seg, out_ns=out_ns,
                                                   compute_ms=(time.perf_counter_ns() - t0) / 1e6)
        self.pub_traffic_lights.publish(arr)
        t1 = time.perf_counter_ns()
        self.metrics.write(dict(event='tl', stamp_ns=stamp, recv_mono_ns=t_recv,
                                start_mono_ns=t0, end_mono_ns=t1, n_lights=len(arr.lights),
                                n_forward=n_forward, lane_stale=bool(not lanes)))


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(PerceptionNode, cfg, ros_args)


if __name__ == '__main__':
    main()
