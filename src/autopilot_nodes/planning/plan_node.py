# -*- coding: utf-8 -*-
"""规划节点：多候选局部轨迹（mode=core）或兼容状态机（mode=legacy）。

core 模式的数据流（重构后）：
  /autopilot/world/objects|lanes|bev|status  由独立 world_model_node 提供感知后融合环境快照；
    规划进程不维护 LaneModel / EnvModel 历史，只把快照消息还原成规划接口（world_view）。
  /autopilot/ego/state  自车速度、横摆角速度等控制输入量。
  SafetyMonitor（观测年龄、位姿、停车可行性、暂定风险限速）
  LocalPlanner（路径候选、整车扫掠碰撞、动态预测、弯速曲线、拒绝理由）
输出 PlanState 含带时间轨迹 traj_*、mode/permission/behavior/reject_reasons，并补充
session_id、input_stamp、output_stamp、compute_ms 等元数据；同时发布 /autopilot/safety/status。

world 快照参考时刻为规划决策时间，其参考位姿、车道中心线、栅格与融合目标都在该时刻的规划系
（x 前、y 左）下。world 快照缺失、无效或过期时，规划输出失效结果（mode=2, permission=FAILED,
hold=true），不继续授权旧环境。

legacy 模式保留原状态机：直接消费 /autopilot/perception/objects|lanes，由本进程内的
EgoPoseTracker 提供位姿（旧基线对照，不经过环境模型）。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import math
import threading
import time

import numpy as np
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from autopilot_msgs.msg import (DrivingIntent, EgoState, IntentSupport, Object3DArray,
                                LaneArray, PlanState, BevGrid,
                                WorldObjects, WorldLanes, WorldBevGrid, ModuleStatus)

from ..common import config as ap_config
from ..common.config import stamp_ns, set_stamp
from ..localization.ego_odometry import EgoPoseTracker, world_to_plan
from .world_view import BEVView, objects_from_msg, lane_snap_from_msg
from .traj_planner import LaneChangeProgress, LocalPlanner
from ..safety.safety import SafetyMonitor
from .planner import Planner
from ..common.metrics import JsonlWriter
from ..common.meta import (new_session_id, make_stamp, make_module_status,
                   STATUS_RUNNING, STATUS_DEGRADED, STATUS_ERROR)

TOPIC_EGO = '/autopilot/ego/state'
TOPIC_OBJECTS = '/autopilot/perception/objects'
TOPIC_LANES = '/autopilot/perception/lanes'
TOPIC_BEV = '/autopilot/perception/bev'
TOPIC_PLAN = '/autopilot/plan/state'
TOPIC_WORLD_OBJECTS = '/autopilot/world/objects'
TOPIC_WORLD_LANES = '/autopilot/world/lanes'
TOPIC_WORLD_BEV = '/autopilot/world/bev'
TOPIC_WORLD_STATUS = '/autopilot/world/status'
TOPIC_SAFETY_STATUS = '/autopilot/safety/status'
TOPIC_INTENT_REQUEST = '/autopilot/intent/request'
TOPIC_INTENT_SUPPORT = '/autopilot/intent/support'

VEHICLE_CLASS_IDS = (0, 1, 2)


def center_kappa(qc, preview_dist, step=2.0):
    """由车道中心二次多项式生成 (kappa_d, kappa)（legacy 模式使用）。"""
    xs = np.linspace(2.0, 32.0, 121)
    yp = 2.0 * qc[0] * xs + qc[1]
    kappa = 2.0 * qc[0] / np.power(1.0 + yp * yp, 1.5)
    seg = np.sqrt(1.0 + yp * yp)
    sx = np.concatenate([[0.0], np.cumsum(0.5 * (seg[1:] + seg[:-1]) * np.diff(xs))])
    s_at_x2 = np.interp(2.0, xs, sx)
    k_tail = float(kappa[-1])
    d = np.arange(0.0, float(preview_dist) + 1e-6, step)
    kd, kv = [], []
    for di in d:
        s_target = di + s_at_x2
        if s_target <= sx[-1]:
            x_at = float(np.interp(s_target, sx, xs))
            yp_i = 2.0 * qc[0] * x_at + qc[1]
            k_i = 2.0 * qc[0] / (1.0 + yp_i * yp_i) ** 1.5
        else:
            k_i = k_tail
        kd.append(float(di))
        kv.append(float(k_i))
    return kd, kv


def arc_len(x, qc):
    if x <= 1.0:
        return float(x)
    xs = np.linspace(0.0, float(x), 25)
    yp = 2.0 * qc[0] * xs + qc[1]
    seg = np.sqrt(1.0 + yp * yp)
    return float(np.sum(0.5 * (seg[1:] + seg[:-1]) * np.diff(xs)))


def _to_world(pose, x_r, y_f):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return pose[0] + x_r * s + y_f * c, pose[1] - x_r * c + y_f * s


def _from_world(pose, wx, wy):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = wx - pose[0], wy - pose[1]
    return dx * s - dy * c, dx * c + dy * s


def _msg_stamp_ns(msg):
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def _input_stamp_ns(msg):
    return int(msg.input_stamp.sec) * 1_000_000_000 + int(msg.input_stamp.nanosec)


import importlib
from autopilot_nodes.visualization import node_manager as _nm
_PLAN_BASES = tuple(importlib.import_module(m).PlanPrivateMixin
                    for m in _nm.REGISTRY.get("plan_extensions", [])) or (object,)


class PlanNode(Node, *_PLAN_BASES):
    def __init__(self, cfg):
        super().__init__('autopilot_plan')
        self.cfg = cfg
        self.pc = cfg['plan']
        self.ln = self.pc['lane']
        self.tg = self.pc['target']
        self.hz = float(cfg['system']['plan_hz'])
        self.ego_half = float(self.pc['ego_half_len'])
        self.mode = str(self.pc.get('mode', 'core'))
        self.source_id = str(cfg['system'].get('data_source', 'phone'))
        self.session_id = new_session_id()
        self.local_planner = LocalPlanner(cfg)
        self.safety = SafetyMonitor(cfg, perception_period_s=0.2)
        # legacy 状态机与共享常量
        self.planner = Planner(cfg)
        self.planner.reset(float(self.pc['v_set']))
        self.xg = np.arange(float(self.ln['fit_x_min']), float(self.ln['fit_x_max']) + 1e-6,
                            float(self.ln['fit_step']))
        self.near = (float(self.ln['near_range'][0]), float(self.ln['near_range'][1]))
        self.center_world = None
        self.track_state = {}
        self.track_pos = {}
        self.s_e = 0.0
        self.t_prev = None
        self.n_step = 0
        # 输入缓存：自车状态
        self.ego_msg = None
        self.ego_stamp = None
        # legacy 输入
        self.lanes = None
        self.objects = None
        self.bev_msg_legacy = None
        self.stamps_legacy = dict(objects=None, lanes=None, bev=None)
        # core 模式输入：world 快照
        self.w_obj = None
        self.w_lane = None
        self.w_bev = None
        self.w_status = None
        self.w_recv_mono = None
        self.env_session = None
        self.env_segment = None
        self._obj_period_s = 0.2
        self._obj_last_stamp = None
        self.segment_id = None
        self.reset_count = 0
        self._plan_lock_busy = False
        self._last_plan_mono = 0
        self._last_plan_obs_stamp = None
        self._model_lock = threading.RLock()
        self._wake = threading.Event()
        self._pending_obs = False
        self._risk_pending = False
        self._timer_due = False
        self._world_timer_due = False
        self._stop = False
        self.metrics = JsonlWriter('plan')
        # 运行期意图请求（DrivingIntent 话题），与 ROS 参数两套来源并存：
        # 话题请求存在时覆盖参数；话题请求结束后回到参数来源。
        self.req_intent = None            # 当前请求：dict(kind, dir, intent_id, valid_s, recv_ns)
        self.req_support = None           # IntentSupport 最新一条
        self.intent_state = 'NONE'        # NONE / PENDING / ACTIVE / COMPLETED / REJECTED
        self.intent_reason = ''
        self.intent_id_out = 0
        self._lc_prev_started = False
        self._lc_meas = LaneChangeProgress()
        self._last_lc_w = 0.0
        self._intent_seen_bad = None      # 最近一次拒绝后锁存的请求号，避免重复触发
        # 路口请求准备期起点（单调查询时刻，首个请求拍初始化）：超时后终态拒绝并清请求，
        # 避免持续拒绝时 junction 候选一直不可行、规划只保留停车候选而永久停住。
        self._junction_prep_t0_ns = None
        self.declare_parameter('v_set', float(self.pc['v_set']))
        self.add_on_set_parameters_callback(self._on_ext_params)
        self._ext_init_params()
        self.declare_parameter('intent_lane_change_dir', 0)
        self.declare_parameter('intent_junction', '')
        self.declare_parameter('junction_permit', False)
        self.junction_exit = False
        self.declare_parameter('rear_obs_available', False)
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=20)
        qos_out = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub = self.create_publisher(PlanState, TOPIC_PLAN, qos)
        self.pub_safety = self.create_publisher(ModuleStatus, TOPIC_SAFETY_STATUS, qos_out)
        self.create_subscription(EgoState, TOPIC_EGO, self._on_ego, qos)
        self.create_subscription(DrivingIntent, TOPIC_INTENT_REQUEST, self._on_intent_request, qos)
        self.create_subscription(IntentSupport, TOPIC_INTENT_SUPPORT, self._on_intent_support, qos)
        if self.mode == 'legacy':
            self.ego = EgoPoseTracker(cfg, wheelbase=float(cfg['control']['wheelbase']))
            self.create_subscription(LaneArray, TOPIC_LANES, self._on_lanes, qos)
            self.create_subscription(Object3DArray, TOPIC_OBJECTS, self._on_objects, qos)
            self.create_subscription(BevGrid, TOPIC_BEV, self._on_bev, qos)
        else:
            self.create_subscription(WorldObjects, TOPIC_WORLD_OBJECTS, self._on_world_objects, qos)
            self.create_subscription(WorldLanes, TOPIC_WORLD_LANES, self._on_world_lanes, qos)
            self.create_subscription(WorldBevGrid, TOPIC_WORLD_BEV, self._on_world_bev, qos)
            self.create_subscription(ModuleStatus, TOPIC_WORLD_STATUS, self._on_world_status, qos)
        self.timer = self.create_timer(1.0 / self.hz, self._on_timer)
        self._worker = threading.Thread(target=self._plan_loop, name='plan-worker', daemon=True)
        self._worker.start()

    def _on_ext_params(self, params):
        res = self._ext_validate_params(params)
        return res if res is not None else SetParametersResult(successful=True)

    def _ext_init_params(self):
        pass

    def _ext_validate_params(self, params):
        return None

    def _ext_is_limited_ego(self, ego):
        return False

    def _ext_limited_v_set(self, v_set):
        return v_set

    def _cruise_v_set(self, ego):
        v_set = float(self.get_parameter('v_set').value)
        if self._ext_is_limited_ego(ego):
            v_set = self._ext_limited_v_set(v_set)
        return v_set

    # ------------------------------------------------------------ 订阅
    def _reset_all(self, reason):
        if self.mode == 'legacy':
            self.ego.reset(reason)
        self.local_planner.reset()
        self.safety.reset()
        self.planner.reset(float(self.pc['v_set']))
        self.center_world = None
        self.track_state = {}
        self.track_pos = {}
        self.s_e = 0.0
        self._last_plan_obs_stamp = None
        self._obj_period_s = 0.2
        self._obj_last_stamp = None
        self.reset_count += 1
        self.get_logger().info('规划片段复位：%s' % reason)

    def _reset_core(self, reason):
        self.local_planner.reset()
        self.safety.reset()
        self._last_plan_obs_stamp = None
        self._obj_period_s = 0.2
        self._obj_last_stamp = None
        self.reset_count += 1
        self.get_logger().info('规划环境会话复位：%s' % reason)

    def _on_ego(self, msg):
        if not msg.valid:
            return
        seg = int(getattr(msg, 'segment_id', 0))
        stamp = stamp_ns(msg)
        if self.mode == 'legacy':
            if self.segment_id is None:
                self.segment_id = seg
            elif seg != self.segment_id:
                self.segment_id = seg
                self._reset_all('segment')
            if self.ego_stamp is not None and stamp < self.ego_stamp - 1_000_000:
                self._reset_all('time_reverse')
            self.ego_stamp = stamp
            self.ego_msg = msg
            self.ego.update(stamp, msg.x, msg.y, msg.heading, msg.v_long, msg.yaw_rate,
                            getattr(msg, 'steer_deg', 0.0), True, seg)
        else:
            # core 模式只取纵向速度与横摆角速度等控制输入量；位姿对齐由 world_model 负责
            if self.ego_stamp is not None and stamp < self.ego_stamp - 1_000_000:
                self._reset_core('time_reverse')
            self.ego_stamp = stamp
            self.ego_msg = msg

    # ---- legacy 原始感知订阅（仅 mode=legacy 注册）
    def _on_lanes(self, msg):
        stamp = stamp_ns(msg)
        with self._model_lock:
            self.stamps_legacy['lanes'] = stamp
            self.lanes = msg

    def _on_objects(self, msg):
        stamp = stamp_ns(msg)
        with self._model_lock:
            self.stamps_legacy['objects'] = stamp
            self.objects = msg
        self._pending_obs = True
        self._wake.set()

    def _on_bev(self, msg):
        stamp = stamp_ns(msg)
        with self._model_lock:
            self.stamps_legacy['bev'] = stamp
            self.bev_msg_legacy = msg

    # ---- 运行时意图请求与车辆侧支撑证据（DrivingIntent / IntentSupport）
    def _on_intent_request(self, msg):
        with self._model_lock:
            iid = int(getattr(msg, 'intent_id', 0) or 0)
            if bool(getattr(msg, 'cancel', False)):
                if self.req_intent is not None and iid in (0, int(self.req_intent.get('intent_id', 0))):
                    self.req_intent = None
                    if self.intent_state in ('PENDING', 'ACTIVE'):
                        self.intent_state = 'COMPLETED'
                        self.intent_reason = 'canceled'
                elif iid == 0 and self.intent_state in ('PENDING', 'ACTIVE'):
                    self.intent_state = 'COMPLETED'
                    self.intent_reason = 'canceled'
                return
            kind = str(getattr(msg, 'kind', '') or '').upper()
            if not kind or iid == 0:
                return
            # 同一请求号重复到达时只刷新有效期，不重置请求起点
            if self.req_intent is not None and int(self.req_intent.get('intent_id', 0)) == iid:
                self.req_intent['valid_s'] = float(getattr(msg, 'valid_s', 0.0) or 0.0)
                self.req_intent['recv_ns'] = time.perf_counter_ns()
                return
            self.req_intent = dict(kind=kind, dir=int(getattr(msg, 'dir', 0) or 0), intent_id=iid,
                                   valid_s=float(getattr(msg, 'valid_s', 0.0) or 0.0),
                                   recv_ns=time.perf_counter_ns())
            self.intent_state = 'PENDING'
            self.intent_reason = ''
            self.intent_id_out = iid
            self._lc_prev_started = False
            self._lc_meas.reset()
            self._junction_prep_t0_ns = None
            self._intent_seen_bad = None

    def _on_intent_support(self, msg):
        with self._model_lock:
            self.req_support = msg

    # ---- core 模式 world 快照订阅
    def _on_world_lanes(self, msg):
        with self._model_lock:
            self.w_lane = msg

    def _on_world_bev(self, msg):
        with self._model_lock:
            self.w_bev = msg

    def _on_world_status(self, msg):
        with self._model_lock:
            self.w_status = msg

    def _on_world_objects(self, msg):
        self.w_recv_mono = time.perf_counter_ns()
        sid = int(msg.session_id)
        seg = int(msg.segment_id)
        reset_reason = None
        with self._model_lock:
            if self.env_session is None:
                self.env_session = sid
                self.env_segment = seg
            elif sid != self.env_session:
                self.env_session = sid
                self.env_segment = seg
                reset_reason = 'world_session'
            elif seg != self.env_segment:
                self.env_segment = seg
                reset_reason = 'segment'
            elif (self._last_plan_obs_stamp is not None
                  and _input_stamp_ns(msg) < int(self._last_plan_obs_stamp) - 1_000_000):
                reset_reason = 'time_reverse'
            self.w_obj = msg
        if reset_reason is not None:
            self._reset_core(reset_reason)
            if reset_reason == 'segment':
                self._close_intent_on_segment()
        trig = str(getattr(msg, 'trigger', 'obs'))
        # world_model 的触发节奏与原 plan_node 相同：obs/risk 由新观测触发，timer 为周期复查。
        # 规划直接跟随该触发来源，不再用本进程定时器重复判断。
        if trig == 'timer':
            self._timer_due = True
            self._world_timer_due = True
        else:
            self._pending_obs = True
            if trig == 'risk' or bool(getattr(msg, 'risk_pending', False)):
                self._risk_pending = True
        self._wake.set()

    # ------------------------------------------------------------ 定时与工作线程
    def _on_timer(self):
        self._timer_due = True
        self._wake.set()

    def _plan_loop(self):
        period = 1.0 / max(self.hz, 1.0)
        while not self._stop:
            if not (self._pending_obs or self._risk_pending or self._timer_due):
                self._wake.wait(0.02)
                self._wake.clear()
                continue
            obs = self._pending_obs
            risk = self._risk_pending
            world_timer = self._world_timer_due
            self._pending_obs = False
            self._risk_pending = False
            self._timer_due = False
            self._world_timer_due = False
            if self.mode == 'legacy':
                if self.ego_msg is None or self.objects is None or self.lanes is None:
                    continue
            else:
                if self.ego_msg is None:
                    continue
            now_mono = time.perf_counter_ns()
            since = (now_mono - self._last_plan_mono) * 1e-9
            if risk:
                if since < 0.015:
                    self._risk_pending = True
                    time.sleep(0.004)
                    continue
                trig = 'risk'
            elif obs:
                if since < 0.02:
                    self._pending_obs = True
                    time.sleep(0.004)
                    continue
                trig = 'obs'
            else:
                if since < 0.8 * period:
                    continue
                if self.mode == 'core':
                    # core 模式的规划节奏完全跟随 world_model 快照：obs/risk 快照走观测触发，
                    # timer 快照（感知中断时的降级/失效快照）走定时触发。本进程定时器只在
                    # world 链路过期后补发失效规划，避免与 world 快照重复规划。
                    if not world_timer:
                        if self.w_obj is None:
                            # 尚无任何环境快照：与旧基线一致，等到首帧环境输入再规划
                            continue
                        if self.w_recv_mono is not None and (now_mono - self.w_recv_mono) * 1e-9 < 1.5 * period:
                            continue
                else:
                    if (self._last_plan_obs_stamp is not None
                            and self._last_plan_obs_stamp == self.stamps_legacy['objects']
                            and self.w_recv_mono is not None
                            and (now_mono - self.w_recv_mono) * 1e-9 < 1.5 * period):
                        continue
                trig = 'timer'
            now_clock_ns = int(self.get_clock().now().nanoseconds)
            if self.mode == 'core':
                try:
                    self._plan_core(now_clock_ns, trigger=trig, now_mono=now_mono)
                except Exception as e:
                    self.get_logger().info('规划异常：%r' % (e,))
            else:
                try:
                    self._step_legacy(now_clock_ns)
                except Exception as e:
                    self.get_logger().info('legacy 规划异常：%r' % (e,))

    # ============================================================ core 模式
    def _perception_period_s(self, obj_stamp):
        st = obj_stamp
        if st is not None and st > 0:
            if self._obj_last_stamp is not None and st > self._obj_last_stamp:
                dt = (st - self._obj_last_stamp) * 1e-9
                if 0.02 <= dt <= 1.0:
                    self._obj_period_s = 0.7 * self._obj_period_s + 0.3 * dt
            self._obj_last_stamp = st
        return float(np.clip(self._obj_period_s, 0.05, 0.5))

    def _consistent_world(self, obj, timeout_s=0.012):
        """取与 obj 快照同一会话、同一片段、同一帧号的车道与栅格消息；等待回调到达至多 timeout_s。"""
        t_end = time.perf_counter() + timeout_s
        sid = int(obj.session_id)
        seg = int(obj.segment_id)
        frame = int(obj.frame_index)
        while True:
            with self._model_lock:
                lane = self.w_lane
                bev = self.w_bev
            ok_lane = (lane is not None and int(lane.session_id) == sid
                       and int(lane.segment_id) == seg and int(lane.frame_index) == frame)
            ok_bev = (bev is not None and int(bev.session_id) == sid
                      and int(bev.segment_id) == seg and int(bev.frame_index) == frame)
            if ok_lane and ok_bev:
                return lane, bev
            if time.perf_counter() >= t_end:
                return (lane if ok_lane else None), (bev if ok_bev else None)
            time.sleep(0.001)

    def _world_link_stale(self, now_mono_ns):
        if self.w_recv_mono is None:
            return True
        fail_age = float(self.pc['safety'].get('fail_age_s', 0.5))
        return (now_mono_ns - self.w_recv_mono) * 1e-9 > fail_age

    def _plan_core(self, now_clock_ns, trigger='timer', now_mono=None):
        if self._plan_lock_busy:
            return
        if self.ego_msg is None:
            return
        mono = now_mono if now_mono is not None else time.perf_counter_ns()
        if trigger != 'timer' and (mono - self._last_plan_mono) < 15_000_000:
            return
        self._plan_lock_busy = True
        t_calc0 = time.perf_counter_ns()
        try:
            self._last_plan_mono = mono
            with self._model_lock:
                obj = self.w_obj
            if obj is None:
                self._publish_failed_plan(now_clock_ns, trigger, 'world_no_input',
                                          obs_frame=0, obs_age=0.0, t0=t_calc0)
                return
            # 环境模型进程已停止或长时间没有新快照：不沿用旧环境授权
            if self._world_link_stale(mono):
                self._publish_failed_plan(now_clock_ns, trigger, 'world_stale',
                                          obs_frame=int(obj.frame_index),
                                          obs_age=max(0.0, (now_clock_ns - _input_stamp_ns(obj)) * 1e-9),
                                          t0=t_calc0)
                return
            lane_msg, bev_msg = self._consistent_world(obj)
            snap_ns = _msg_stamp_ns(obj)
            obs_frame_used = int(obj.frame_index)
            obs_stamp_used = _input_stamp_ns(obj) if bool(obj.result_valid) else None
            stamps_used = dict(
                objects=obs_stamp_used,
                lanes=(_input_stamp_ns(lane_msg) if (lane_msg is not None and bool(lane_msg.result_valid)) else None),
                bev=(_input_stamp_ns(bev_msg) if (bev_msg is not None and bool(bev_msg.result_valid)) else None))
            if lane_msg is None or bev_msg is None:
                # 同一帧环境分支不全：按无效世界处理
                self._publish_failed_plan(snap_ns, trigger, 'world_incomplete',
                                          obs_frame=obs_frame_used,
                                          obs_age=(0.0 if obs_stamp_used is None else
                                                   max(0.0, (snap_ns - obs_stamp_used) * 1e-9)),
                                          t0=t_calc0)
                return
            ego = self.ego_msg
            v_ego = max(0.0, float(ego.v_long))
            yaw_rate = float(ego.yaw_rate)
            pose_now = (float(obj.ref_x), float(obj.ref_y), float(obj.ref_heading))
            pstatus = str(obj.pose_status)
            pq = float(obj.pose_quality)
            now_ns = snap_ns
            t_lane0 = time.perf_counter_ns()
            lane_snap = lane_snap_from_msg(lane_msg)
            objects = objects_from_msg(obj)
            bev = BEVView(bev_msg, objects, self.cfg)
            t_lane1 = time.perf_counter_ns()
            t_env0 = t_lane1
            t_env1 = t_lane1
            env_branch_ok = bool(obj.result_valid) and bool(lane_msg.result_valid) and bool(bev_msg.result_valid)
            if not env_branch_ok:
                # world 分支无效时不允许当作有效观测：统一按缺失处理，由安全监控进入失效
                stamps_used = dict(objects=None, lanes=None, bev=None)
            objs_plan = []
            for o in bev.objects:
                xf, yl = world_to_plan(pose_now, o['wx'], o['wy'])
                d = dict(o)
                d['xf'], d['yl'], d['radius'] = float(xf), float(yl), 0.5 * math.hypot(o['L'], o['W'])
                objs_plan.append(d)
            period = self._perception_period_s(obs_stamp_used)
            self.safety.set_period(period)
            lane_conflict = bool(lane_snap and lane_snap.get('conflict', False))
            pre = self.safety.evaluate(now_ns, stamps_used, pstatus, pq, lane_conflict, True,
                                       record=False)
            risk_v_cap, risk_hit = self.safety.risk_limit(
                objs_plan, v_ego, final_gap=float(self.pc['stop'].get('final_gap', 4.0)))
            intent = self._intent(now_clock_ns, int(obj.segment_id))
            self.local_planner.set_v_set(self._cruise_v_set(ego))
            t_local0 = time.perf_counter_ns()
            out = self.local_planner.plan(
                now_ns, pose_now, v_ego, yaw_rate, lane_snap, bev, intent, pre,
                risk_v_cap, pre['reasons'], period)
            t_local1 = time.perf_counter_ns()
            stop_first = bool(out['stop_feasible'])
            first_reject = str(out['reject_reasons'])[:300]
            first_diag = out.get('diag', {})
            final = self.safety.evaluate(now_ns, stamps_used, pstatus, pq, lane_conflict,
                                         stop_first, record=True)
            if final['mode'] != pre['mode']:
                out = self.local_planner.plan(
                    now_ns, pose_now, v_ego, yaw_rate, lane_snap, bev, intent, final,
                    risk_v_cap, final['reasons'], period)
            reasons = list(final['reasons'])
            if risk_v_cap is not None:
                reasons.append('risk_cap')
            if final['mode'] == 2:
                out['emg'] = True
                out['a_min'] = float(self.cfg['control']['long'].get('a_min', -5.0))
                out['permission'] = 'FAILED'
                out['hold'] = True
                out['v_ref'] = 0.0
            elif final['mode'] == 1:
                out['permission'] = 'LIMITED'
            out['mode'] = int(final['mode'])
            out['mode_reasons'] = ','.join(reasons)
            out['request_takeover'] = bool(final.get('request_takeover', False))
            intent_meta = self._assess_intent(out, lane_snap, now_ns, pose_now=pose_now)

            t_plan_done = time.perf_counter_ns()
            out_ns = int(self.get_clock().now().nanoseconds)
            m = PlanState()
            set_stamp(m, now_ns)
            m.header.frame_id = 'ego'
            m.state = str(out['state'])
            m.v_ref = float(out['v_ref'])
            m.v_set = float(out['v_set'])
            m.v_curve = float(out['v_curve'])
            m.curve_active = bool(out['curve_active'])
            m.curve_fast = bool(out['curve_fast'])
            m.kappa_max = float(out['kappa_max'])
            m.ycoef = [float(c) for c in out['ycoef']]
            m.perc = True
            m.gap = float(out['gap'])
            m.gap_des = float(out['gap_des'])
            m.s_rem = float(out['s_rem'])
            m.has_a_ff = bool(out['has_a_ff'])
            m.a_ff = float(out['a_ff'])
            m.a_min = float(out['a_min'])
            m.emg = bool(out['emg'])
            m.hold = bool(out['hold'])
            m.lc_phase = str(intent_meta.get('lc_phase', 'NONE'))
            m.lc_w = float(intent_meta.get('lc_w', 0.0))
            m.intent_id = int(intent_meta.get('intent_id', 0))
            m.intent_state = str(intent_meta.get('intent_state', 'NONE'))
            m.intent_reason = str(intent_meta.get('intent_reason', ''))
            m.target_kind = str(out['target_kind'])
            m.mode = int(out['mode'])
            m.mode_reasons = str(out['mode_reasons'])
            m.behavior = str(out['behavior'])
            m.permission = str(out['permission'])
            m.reject_reasons = str(out['reject_reasons'])[:900]
            m.obs_frame = int(obs_frame_used)
            age = 0.0 if obs_stamp_used is None else max(
                0.0, (now_ns - obs_stamp_used) * 1e-9)
            m.obs_age = float(age)
            m.stale = bool(age > float(self.pc['safety'].get('fail_age_s', 0.5)))
            m.lat_target = float(out['lat_target'])
            tr = out['traj']
            m.traj_t = [float(v) for v in tr['t']]
            m.traj_x = [float(v) for v in tr['x']]
            m.traj_y = [float(v) for v in tr['y']]
            m.traj_heading = [float(v) for v in tr['heading']]
            m.traj_kappa = [float(v) for v in tr['kappa']]
            m.traj_v = [float(v) for v in tr['v']]
            m.traj_a = [float(v) for v in tr['a']]
            m.traj_t_end = float(out.get('traj_t_end', 0.0))
            m.v_ref_reason = str(out.get('v_ref_reason', ''))
            # 元数据
            seg = int(getattr(obj, 'segment_id', 0))
            m.session_id = int(self.session_id) & 0xFFFFFFFFFFFFFFFF
            m.segment_id = seg
            m.source_id = self.source_id
            m.valid = bool(int(out['mode']) != 2)
            m.status = (STATUS_RUNNING if int(out['mode']) == 0 else
                        (STATUS_DEGRADED if int(out['mode']) == 1 else STATUS_ERROR))
            m.input_stamp = (make_stamp(obs_stamp_used) if obs_stamp_used is not None
                             else make_stamp(now_ns))
            m.output_stamp = make_stamp(out_ns)
            m.compute_ms = float((t_plan_done - t_calc0) / 1e6)
            self.pub.publish(m)
            self._publish_safety(m, final, stamps_used, now_ns, out_ns, obj, pose_now,
                                 pstatus, pq, lane_conflict)

            self.n_step += 1
            self._last_plan_obs_stamp = obs_stamp_used
            self.metrics.write(dict(
                event='plan', seq=self.n_step, stamp_ns=int(now_ns),
                mono_ns=int(time.perf_counter_ns()),
                trigger=trigger,
                v_ego=round(v_ego, 3), mode=int(m.mode), behavior=m.behavior,
                permission=m.permission, state=m.state, v_ref=round(float(m.v_ref), 3),
                obs_frame=int(m.obs_frame), obs_age=round(float(age), 4),
                lane_ok=bool(lane_snap), lane_ids=(list(lane_snap.get('boundary_ids', [])) if lane_snap else []),
                lane_conflict=lane_conflict, lane_degraded=bool(lane_snap and lane_snap.get('degraded', False)),
                v_ref_reason=str(out.get('v_ref_reason', '')),
                stop_feasible=bool(out['stop_feasible']),
                pre_mode=int(pre['mode']), final_mode=int(final['mode']),
                stop_first=stop_first, pose_status=pstatus,
                first_reject=first_reject, first_diag=first_diag,
                risk_cap=(None if risk_v_cap is None else round(float(risk_v_cap), 3)),
                reject=m.reject_reasons[:300], reasons=m.mode_reasons,
                diag=out.get('diag', {}),
                plan_ms=round((time.perf_counter_ns() - t_calc0) / 1e6, 2),
                lane_ms=round((t_lane1 - t_lane0) / 1e6, 2),
                env_ms=round((t_env1 - t_env0) / 1e6, 2),
                local_ms=round((t_local1 - t_local0) / 1e6, 2),
                world_session=int(obj.session_id), world_frame=int(obj.frame_index),
                world_trigger=str(getattr(obj, 'trigger', '')),
                world_compute_ms=round(float(obj.compute_ms), 2),
                candidates=(out.get('candidates') or [])))
        finally:
            self._plan_lock_busy = False

    def _publish_safety(self, plan_msg, final, stamps_used, now_ns, out_ns, obj, pose_now,
                        pstatus, pq, lane_conflict):
        mode = int(final['mode'])
        names = ['objects', 'lanes', 'bev']
        st_stamps = []
        st_ages = []
        for n in names:
            t = stamps_used.get(n)
            st_stamps.append(int(t) if t is not None else int(now_ns))
            st_ages.append(-1.0 if t is None else max(0.0, (int(now_ns) - int(t)) * 1e-9))
        seg = int(getattr(obj, 'segment_id', 0))
        detail = ('mode=%d permission=%s hold=%s emg=%s lane_conflict=%s pose_status=%s '
                  'request_takeover=%s profile=%s reasons=%s' % (
                      mode, str(plan_msg.permission), bool(plan_msg.hold), bool(plan_msg.emg),
                      bool(lane_conflict), pstatus, bool(final.get('request_takeover', False)),
                      ap_config.profile_name(self.cfg) or 'none',
                      ','.join(final.get('reasons', []))))
        st = make_module_status(
            'safety', self.source_id, self.session_id, seg, int(obj.frame_index),
            mode != 2, (STATUS_RUNNING if mode == 0 else (STATUS_DEGRADED if mode == 1 else STATUS_ERROR)),
            ','.join(final.get('reasons', [])), now_ns, out_ns, float(plan_msg.compute_ms),
            input_names=names, input_stamps=st_stamps, input_ages=st_ages, detail=detail)
        self.pub_safety.publish(st)

    def _publish_failed_plan(self, now_ns, trigger, reason, obs_frame=0, obs_age=0.0, t0=None):
        """环境缺失/过期时发布失效规划，撤销授权但不退出进程。"""
        t0 = t0 if t0 is not None else time.perf_counter_ns()
        out_ns = int(self.get_clock().now().nanoseconds)
        m = PlanState()
        set_stamp(m, int(now_ns))
        m.header.frame_id = 'ego'
        m.state = 'FAILED'
        m.v_ref = 0.0
        m.v_set = self._cruise_v_set(self.ego_msg)
        m.v_curve = 0.0
        m.curve_active = False
        m.curve_fast = False
        m.kappa_max = 0.0
        m.ycoef = [0.0, 0.0, 0.0]
        m.perc = False
        m.gap = float('nan')
        m.gap_des = float('nan')
        m.s_rem = float('nan')
        m.has_a_ff = False
        m.a_ff = 0.0
        m.a_min = float(self.cfg['control']['long'].get('a_min', -5.0))
        m.emg = True
        m.hold = True
        m.lc_phase = 'NONE'
        m.lc_w = 0.0
        with self._model_lock:
            m.intent_id = int(self.intent_id_out or 0)
            m.intent_state = str(self.intent_state or 'NONE')
            m.intent_reason = str(self.intent_reason or '')
        m.target_kind = ''
        m.mode = 2
        m.mode_reasons = str(reason)
        m.behavior = 'STOP'
        m.permission = 'FAILED'
        m.reject_reasons = ''
        m.obs_frame = int(obs_frame)
        m.obs_age = float(obs_age)
        m.stale = True
        m.lat_target = 0.0
        m.traj_t = []
        m.traj_x = []
        m.traj_y = []
        m.traj_heading = []
        m.traj_kappa = []
        m.traj_v = []
        m.traj_a = []
        m.traj_t_end = 0.0
        m.v_ref_reason = 'world_unavailable'
        seg = int(self.env_segment or 0)
        m.session_id = int(self.session_id) & 0xFFFFFFFFFFFFFFFF
        m.segment_id = seg
        m.source_id = self.source_id
        m.valid = False
        m.status = STATUS_ERROR
        m.input_stamp = make_stamp(now_ns)
        m.output_stamp = make_stamp(out_ns)
        m.compute_ms = float((time.perf_counter_ns() - t0) / 1e6)
        self.pub.publish(m)
        self.n_step += 1
        self.metrics.write(dict(
            event='plan', seq=self.n_step, stamp_ns=int(now_ns),
            mono_ns=int(time.perf_counter_ns()), trigger=trigger,
            v_ego=round(float(self.ego_msg.v_long), 3) if self.ego_msg is not None else 0.0,
            mode=2, behavior='STOP', permission='FAILED', state='FAILED', v_ref=0.0,
            obs_frame=int(obs_frame), obs_age=round(float(obs_age), 4),
            lane_ok=False, lane_ids=[], lane_conflict=False, lane_degraded=False,
            v_ref_reason='world_unavailable', stop_feasible=False,
            pre_mode=2, final_mode=2, stop_first=False, pose_status='invalid',
            first_reject='', first_diag={}, risk_cap=None, reject='', reasons=str(reason),
            diag={}, plan_ms=round((time.perf_counter_ns() - t0) / 1e6, 2),
            lane_ms=0.0, env_ms=0.0, local_ms=0.0, candidates=[],
            world_unavailable=True))

    def _intent(self, now_ns, segment_id):
        """汇总规划意图：话题请求（DrivingIntent + IntentSupport）优先，否则取 ROS 参数。"""
        with self._model_lock:
            req = dict(self.req_intent) if self.req_intent is not None else None
            sup = self.req_support
            ego = self.ego_msg
        if req is not None:
            if self._intent_expired(req):
                with self._model_lock:
                    self.req_intent = None
                    if self.intent_state in ('PENDING', 'ACTIVE'):
                        self.intent_state = 'REJECTED'
                        self.intent_reason = 'request_expired'
                req = None
        if req is not None:
            intent = {}
            kind = req['kind']
            iid = int(req['intent_id'])
            if (sup is None or ego is None or int(sup.intent_id) != iid
                    or int(sup.segment_id) != segment_id or int(ego.segment_id) != segment_id
                    or not sup.source_id or sup.source_id != ego.source_id
                    or not 0 <= now_ns - stamp_ns(sup) <= float(self.cfg['system']['stale_s']) * 1e9):
                sup = None
            if kind == 'LANE_CHANGE':
                d = int(req['dir'])
                if d != 0:
                    d = 1 if d > 0 else -1
                    lc = dict(dir=d, rear_obs_available=False)
                    if sup is not None:
                        gaps = {}
                        if bool(sup.has_front_gap):
                            gaps['front'] = float(sup.front_gap)
                        if bool(sup.has_rear_gap):
                            gaps['rear'] = float(sup.rear_gap)
                        lc['rear_obs_available'] = bool(sup.rear_obs_available) and all(
                            math.isfinite(gap) for gap in gaps.values())
                        if gaps and lc['rear_obs_available']:
                            lc['adj_gaps'] = gaps
                    intent['lane_change'] = lc
            elif kind == 'JUNCTION':
                d = int(req['dir'])
                dir_s = 'straight' if d == 0 else ('left' if d > 0 else 'right')
                j = dict(dir=dir_s, permit=False, exit_available=False)
                if sup is not None:
                    j['permit'] = bool(sup.junction_permit)
                    j['exit_available'] = bool(sup.exit_available)
                    if str(sup.exit_key):
                        j['exit_key'] = str(sup.exit_key)
                    if len(sup.exit_polyline_x) >= 2 and len(sup.exit_polyline_x) == len(sup.exit_polyline_y):
                        j['exit_polyline'] = [[float(x), float(y)] for x, y in
                                             zip(sup.exit_polyline_x, sup.exit_polyline_y)]
                intent['junction'] = j
            return intent
        d = int(self.get_parameter('intent_lane_change_dir').value)
        intent = {}
        if d != 0:
            intent['lane_change'] = dict(
                dir=d, rear_obs_available=bool(self.get_parameter('rear_obs_available').value))
        j = str(self.get_parameter('intent_junction').value or '')
        if j:
            intent['junction'] = dict(
                dir=j, permit=bool(self.get_parameter('junction_permit').value),
                exit_available=bool(self.junction_exit))
        return intent

    @staticmethod
    def _intent_expired(req):
        vs = float(req.get('valid_s', 0.0) or 0.0)
        if vs <= 0.0:
            return False
        return (time.perf_counter_ns() - int(req.get('recv_ns', 0))) * 1e-9 > vs

    def _close_intent_on_segment(self):
        """车道参考切换（车道模型重置并递增 segment）时结束当前请求。"""
        with self._model_lock:
            req = self.req_intent
            if req is None:
                return
            if req['kind'] == 'LANE_CHANGE' and self.intent_state in ('PENDING', 'ACTIVE'):
                self.req_intent = None
                self.intent_state = 'COMPLETED'
                self.intent_reason = 'lane_changed'
            elif req['kind'] == 'JUNCTION' and self.intent_state in ('PENDING', 'ACTIVE'):
                self.req_intent = None
                self.intent_state = 'COMPLETED'
                self.intent_reason = 'junction_passed'

    def _lc_progress(self, out, lane_snap, direction, pose_now=None, width=None):
        """换道横向进度 0~1（锚线法，见 traj_planner.LaneChangeProgress）。

        不使用本拍轨迹末点 y 坐标相对幅值的比例：5 s 时域末端几乎总已到目标幅值
        （离线复现 v=2~8 m/s 下 y_end 都等于 3.5 m，首拍即 COMPLETED）；也不使用
        自车相对“当前车道中心”的绝对偏差（车道模型切到目标车道后偏差跳回 0）。
        锚线在进入 LANE_CHANGE 执行首拍锁存原车道中心线，之后每拍量自车相对该
        固定锚线的横向位移；带宽取实测 lane_snap.width（目标侧重复适用），完成
        判据为剩余残差带 <= 5%。时域截断/慢速时进度随时长自然爬升，不会提前完成。
        返回 (progress:float, done:bool)。
        """
        if pose_now is None:
            return float(getattr(self, '_last_lc_w', 0.0)), False
        w, done = self._lc_meas.update(pose_now, lane_snap, int(direction), width=width)
        self._last_lc_w = float(w)
        return float(w), bool(done)

    def _junction_progress_done(self, out, lane_snap):
        """路口连接段驶过判定：traj_planner 已按出口折线几何判定车进入出口中段
        （junction_exited），且实测车道中心线残差在出口中心带内。

        不依赖 segment 变化，也不依赖车辆接口独有回执。
        """
        if not bool(out.get('junction_exited', False)) and not bool(out.get('junction_done', False)):
            return False
        return self._junction_lane_centered(lane_snap)

    @staticmethod
    def _junction_lane_centered(lane_snap):
        """lane_snap 实测中心线在自车 x=0 处横向偏差是否已在中心带内（<=12% 带宽）。"""
        xs = np.asarray((lane_snap or {}).get('xs', []), float)
        ys = np.asarray((lane_snap or {}).get('y', []), float)
        if xs.size < 4 or ys.size != xs.size or xs[-1] < 3.0:
            return True
        y_at = float(np.interp(0.0, xs, ys))
        w = float((lane_snap or {}).get('width', 3.5) or 3.5)
        return abs(y_at) <= 0.12 * max(w, 1.0)

    def _assess_intent(self, out, lane_snap, now_ns, pose_now=None):
        """根据本次规划结果更新请求状态与换道进度，返回 PlanState 意图字段字典。"""
        with self._model_lock:
            req = dict(self.req_intent) if self.req_intent is not None else None
            state = self.intent_state
            reason = self.intent_reason
            iid_out = int(self.intent_id_out or 0)
        meta = dict(lc_phase='NONE', lc_w=0.0, intent_id=iid_out,
                    intent_state=state, intent_reason=reason)
        if req is None:
            return meta
        kind = req['kind']
        behavior = str(out.get('behavior', ''))
        rej = str(out.get('reject_reasons', '') or '')
        if kind == 'LANE_CHANGE':
            lc_key = 'lane_change_L' if int(req['dir']) > 0 else 'lane_change_R'
            if behavior == 'LANE_CHANGE':
                width = float((lane_snap or {}).get('width', 3.5) or 3.5)
                w, done = self._lc_progress(out, lane_snap, int(req['dir']),
                                            pose_now=pose_now, width=width)
                if not getattr(self, '_lc_prev_started', False):
                    # 首次被选为执行：锚线已在 update 内锁存原车道中心线
                    self._lc_prev_started = True
                meta['lc_phase'] = 'EXECUTE'
                meta['lc_w'] = w
                with self._model_lock:
                    if self.intent_state != 'ACTIVE':
                        self.intent_state = 'ACTIVE'
                        self.intent_reason = ''
                    meta['intent_state'] = 'ACTIVE'
                    meta['intent_reason'] = ''
                if done:
                    with self._model_lock:
                        self.req_intent = None
                        self.intent_state = 'COMPLETED'
                        self.intent_reason = 'lane_changed'
                    meta['intent_state'] = 'COMPLETED'
                    meta['intent_reason'] = 'lane_changed'
                    meta['lc_phase'] = 'DONE'
                    meta['lc_w'] = 1.0
            else:
                # 尚未被选中执行：从拒绝理由中提取该候选的状态
                seg = None
                for part in rej.split(';'):
                    if part.startswith(lc_key + ':'):
                        seg = part.split(':', 1)[1]
                        break
                if seg is not None:
                    if 'prepare_timeout' in seg:
                        with self._model_lock:
                            self.req_intent = None
                            self.intent_state = 'REJECTED'
                            self.intent_reason = 'prepare_timeout'
                            self._lc_lat0 = None
                        meta.update(intent_state='REJECTED', intent_reason='prepare_timeout',
                                    lc_phase='DONE')
                    else:
                        with self._model_lock:
                            self.intent_state = 'PENDING'
                            self.intent_reason = seg
                        meta.update(intent_state='PENDING', intent_reason=seg, lc_phase='PREPARE')
                else:
                    # 候选未生成（意图字段缺失或路径不可用）
                    with self._model_lock:
                        if self.intent_state == 'PENDING':
                            self.intent_reason = self.intent_reason or 'no_lane_change_candidate'
                        meta['intent_reason'] = self.intent_reason
        elif kind == 'JUNCTION':
            if self.intent_state == 'ACTIVE' and self._junction_progress_done(out, lane_snap):
                # 已驶过出口：即使本拍候选回落为 LANE_KEEP 也要结束请求
                with self._model_lock:
                    self.req_intent = None
                    self.intent_state = 'COMPLETED'
                    self.intent_reason = 'junction_passed'
                meta.update(intent_state='COMPLETED', intent_reason='junction_passed',
                            lc_phase='DONE')
                return meta
            if behavior == 'JUNCTION':
                with self._model_lock:
                    if self.intent_state != 'ACTIVE':
                        self.intent_state = 'ACTIVE'
                        self.intent_reason = ''
                        self._junction_prep_t0_ns = None
                    completed = bool(out.get('junction_done', False)) or \
                        self._junction_progress_done(out, lane_snap)
                    if completed:
                        self.req_intent = None
                        self.intent_state = 'COMPLETED'
                        self.intent_reason = 'junction_passed'
                    state_now = self.intent_state
                    reason_now = self.intent_reason
                if completed:
                    meta.update(intent_state='COMPLETED', intent_reason='junction_passed',
                                lc_phase='DONE')
                else:
                    meta.update(intent_state='ACTIVE', intent_reason='', lc_phase='EXECUTE')
            else:
                seg = None
                for part in rej.split(';'):
                    if part.startswith('junction_'):
                        seg = part.split(':', 1)[1]
                        break
                with self._model_lock:
                    if self.intent_state == 'PENDING':
                        terminal = bool(seg) and (
                            'no_permission_evidence' in seg or 'no_junction_exit' in seg
                            or 'junction_disabled' in seg or 'no_junction_exit_path' in seg
                            or 'exit_path_blocked' in seg)
                        if terminal:
                            # 终态拒绝必须清掉请求：否则 _intent() 每拍仍返回 junction 意图，
                            # traj_planner 的 strict_unk 持续生效（未知空间一律不授权、只许可停车），
                            # 车辆会停在原地不再起步，界面上表现为“点了路口就卡死”。
                            self.req_intent = None
                            self.intent_state = 'REJECTED'
                            self.intent_reason = seg
                        else:
                            # 非终态拒绝（mode_limited / turn_radius / collision /
                            # insufficient_stop_distance 等）：与换道 prepare_max_s 对齐，首次出现
                            # 请求开始计时，超过 junction.prepare_max_s 仍未被选中则终态拒绝并清请求。
                            # 没有这一超时，只要条件持续不满足，reject_reasons 中 junction 候选一直不可行，
                            # traj_planner 强制只保留 stop 候选，车辆在路口前永久停住不再起步。
                            self.intent_reason = seg or self.intent_reason
                            t_now_ns = int(now_ns) if now_ns is not None else 0
                            if self._junction_prep_t0_ns is None:
                                self._junction_prep_t0_ns = t_now_ns
                            pm_s = float(self.pc.get('junction', {}).get('prepare_max_s', 8.0))
                            if (t_now_ns - self._junction_prep_t0_ns) * 1e-9 > pm_s:
                                self.req_intent = None
                                self.intent_state = 'REJECTED'
                                self.intent_reason = 'junction_prepare_timeout'
                    state_now = self.intent_state
                    reason_now = self.intent_reason
                meta.update(intent_state=state_now, intent_reason=reason_now,
                            lc_phase=('DONE' if state_now in ('REJECTED', 'COMPLETED')
                                      else 'PREPARE'))
        return meta

    # ============================================================ legacy 模式
    def _step_legacy(self, now_ns):
        t = now_ns * 1e-9
        dt = 1.0 / self.hz if self.t_prev is None else max(1e-3, t - self.t_prev)
        self.t_prev = t
        ego = self.ego_msg
        pose_n = (float(ego.x), float(ego.y), float(ego.heading))
        center = None
        width = float(self.ln['nominal_width'])
        pose_f = self.ego.pose_at(stamp_ns(self.lanes))
        if pose_f is not None:
            center, width = self._lane_center(self.lanes, pose_f, pose_n)
        if center is not None:
            wx, wy = _to_world(pose_n, -center[1], center[0])
            self.center_world = (now_ns, wx, wy)
        elif (self.center_world is not None
              and (now_ns - self.center_world[0]) * 1e-9 <= float(self.ln['hold_s'])):
            x_r, y_f = _from_world(pose_n, self.center_world[1], self.center_world[2])
            center = (y_f, -x_r)
        ycoef = self._fit(center[0], center[1]) if center is not None else None
        lane_ok = ycoef is not None
        if not lane_ok:
            ycoef = [0.0, 0.0, 0.0]
        pose_o = self.ego.pose_at(stamp_ns(self.objects))
        if pose_o is None:
            return
        lead, obstacle = self._targets(pose_o, pose_n, ycoef, lane_ok, t)
        if lane_ok:
            kd, kv = center_kappa(ycoef, float(self.pc['curve']['preview_dist']))
        else:
            kd, kv = [0.0], [0.0]
        self.s_e += max(0.0, float(ego.v_long)) * dt
        obs = dict(perc=True, perc_frame=int(self.objects.frame_index), path_pts=None,
                   curve_fast=False, s_e=float(self.s_e), lat_e=-float(ycoef[2]),
                   ycoef=ycoef, kappa_d=kd, kappa=kv, lead=lead, obstacle=obstacle,
                   lane_width=float(width))
        ego_d = dict(v=float(ego.v_long), yaw_rate=float(ego.yaw_rate), steer_deg=float(ego.steer_deg))
        self.planner.set_v_set(self._cruise_v_set(ego))
        out = self.planner.step(obs, ego_d, dt, t)
        m = PlanState()
        set_stamp(m, now_ns)
        m.header.frame_id = 'ego'
        m.state = str(out['state'])
        m.v_ref = float(out['v_ref'])
        if not lane_ok:
            m.v_ref = min(m.v_ref, float(self.ln['lost_v_max']))
        m.v_set = float(out['v_set'])
        m.v_curve = float(out['v_curve'])
        m.curve_active = bool(out['curve_active'])
        m.curve_fast = bool(out['curve_fast'])
        m.kappa_max = float(out['kappa_max'])
        m.ycoef = [float(c) for c in out['ycoef']]
        m.perc = bool(out['perc'])
        m.gap = float('nan') if out['gap'] is None else float(out['gap'])
        m.gap_des = float('nan') if out['gap_des'] is None else float(out['gap_des'])
        m.s_rem = float('nan') if out['s_rem'] is None else float(out['s_rem'])
        m.has_a_ff = out['a_ff'] is not None
        m.a_ff = 0.0 if out['a_ff'] is None else float(out['a_ff'])
        m.a_min = float(out['a_min'])
        m.emg = bool(out['emg'])
        m.hold = bool(out['hold'])
        m.lc_phase = str(out['lc_phase'])
        m.lc_w = float(out['lc_w'])
        with self._model_lock:
            m.intent_id = int(self.intent_id_out or 0)
            m.intent_state = str(self.intent_state or 'NONE')
            m.intent_reason = str(self.intent_reason or '')
        m.target_kind = '' if out['target'] is None else str(out['target']['kind'])
        m.mode = 0
        m.mode_reasons = 'legacy'
        m.behavior = m.state
        m.permission = 'ALLOW' if m.mode == 0 else 'LIMITED'
        m.obs_frame = int(self.objects.frame_index)
        m.obs_age = max(0.0, (now_ns - stamp_ns(self.objects)) * 1e-9)
        m.stale = bool(m.obs_age > float(self.cfg['system'].get('stale_s', 0.5)))
        m.lat_target = 0.0
        m.session_id = int(self.session_id) & 0xFFFFFFFFFFFFFFFF
        m.segment_id = int(self.segment_id or 0)
        m.source_id = self.source_id
        m.valid = not m.stale
        m.status = STATUS_RUNNING if not m.stale else STATUS_DEGRADED
        m.input_stamp = make_stamp(stamp_ns(self.objects))
        m.output_stamp = make_stamp(int(self.get_clock().now().nanoseconds))
        m.compute_ms = 0.0
        self.pub.publish(m)
        self._last_plan_obs_stamp = stamp_ns(self.objects)
        self.w_recv_mono = time.perf_counter_ns()
        self.n_step += 1

    def _lane_center(self, lanes_msg, pose_f, pose_n):
        nominal = float(self.ln['nominal_width'])
        left = right = None
        left_m = right_m = None
        for l in lanes_msg.lanes:
            x = np.asarray(l.x, float)
            y = np.asarray(l.y, float)
            if len(x) < 4:
                continue
            x_r, y_f = self._frame_to_now(pose_f, pose_n, x, y)
            xf, yl = y_f, -x_r
            order = np.argsort(xf)
            xf, yl = xf[order], yl[order]
            g = np.interp(self.xg, xf, yl, left=np.nan, right=np.nan)
            m = (self.xg >= self.near[0]) & (self.xg <= self.near[1]) & np.isfinite(g)
            if m.sum() < 3:
                continue
            mean = float(np.mean(g[m]))
            if mean > 0.3 and (left_m is None or mean < left_m):
                left, left_m = g, mean
            elif mean < -0.3 and (right_m is None or mean > right_m):
                right, right_m = g, mean
        if left is not None and right is not None:
            both = np.isfinite(left) & np.isfinite(right)
            if both.sum() < 6:
                return None, nominal
            yc = np.where(both, 0.5 * (left + right), np.nan)
            return (self.xg, yc), float(np.median((left - right)[both]))
        if left is None and right is None:
            return None, nominal
        g, m, sign = (left, left_m, 1.0) if left is not None else (right, right_m, -1.0)
        if not (1.0 <= abs(m) <= 5.5):
            return None, nominal
        return (self.xg, g - sign * 0.5 * nominal), nominal

    def _fit(self, xf, yl):
        ok = np.isfinite(xf) & np.isfinite(yl)
        if ok.sum() < 6:
            return None
        x, y = xf[ok], yl[ok]
        w = 1.0 / (1.0 + x / 15.0)
        c = np.polyfit(x, y, 2, w=w)
        if (abs(c[0]) > float(self.ln['max_c2']) or abs(c[1]) > float(self.ln['max_c1'])
                or abs(c[2]) > float(self.ln['max_c0'])):
            return None
        return [float(c[0]), float(c[1]), float(c[2])]

    def _track_speed(self, tid, v_raw, t):
        tg = self.tg
        st = self.track_state.get(tid)
        if st is None or t - st['t'] > float(tg['reset_s']):
            st = dict(v=v_raw, a=0.0, t=t)
        else:
            dt = max(1e-3, t - st['t'])
            v_new = st['v'] + min(1.0, dt / float(tg['v_tau'])) * (v_raw - st['v'])
            a_raw = (v_new - st['v']) / dt
            st['a'] += min(1.0, dt / float(tg['a_tau'])) * (a_raw - st['a'])
            st['v'] = v_new
            st['t'] = t
        self.track_state[tid] = st
        if abs(st['v']) < float(tg['static_v_floor']):
            return 0.0, 0.0
        return max(0.0, st['v']), float(np.clip(st['a'], -8.0, 4.0))

    def _static_by_disp(self, tid, wx, wy, dist, t):
        tg = self.tg
        win = float(tg.get('static_window_s', 1.0))
        thr = float(tg.get('static_disp', 1.0)) + float(tg.get('static_disp_k', 0.05)) * max(0.0, dist)
        h = self.track_pos.setdefault(tid, [])
        h.append((t, wx, wy))
        while len(h) > 1 and t - h[0][0] > win:
            h.pop(0)
        if len(h) < 2 or t - h[0][0] < 0.4 * win:
            return None
        return math.hypot(wx - h[0][1], wy - h[0][2]) < thr

    def _targets(self, pose_o, pose_n, ycoef, lane_ok, t):
        corridor = float(self.tg['corridor_y'])
        lead = obstacle = None
        for o in self.objects.objects:
            if not o.tracked:
                continue
            x_r, y_f = self._frame_to_now(pose_o, pose_n, float(o.x), float(o.y))
            _, vy = self._vel_to_now(pose_o, pose_n, float(o.vx), float(o.vy))
            xf, yl = float(y_f), float(-x_r)
            if xf <= 0.0:
                continue
            y_rel = yl - (float(np.polyval(ycoef, xf)) if lane_ok else 0.0)
            if abs(y_rel) > corridor:
                continue
            v, a = self._track_speed(int(o.track_id), float(vy), t)
            wx_o, wy_o = _to_world(pose_o, float(o.x), float(o.y))
            if self._static_by_disp(int(o.track_id), wx_o, wy_o, float(o.y), t):
                v, a = 0.0, 0.0
            half = 0.5 * float(o.length)
            gap = (arc_len(xf, ycoef) if lane_ok else xf) - self.ego_half - half
            tgt = dict(x_center=xf, y=y_rel, y_body=yl, gap=float(gap), v=v, v_s=v, a=a,
                       half_len=half)
            if int(o.class_id) in VEHICLE_CLASS_IDS:
                if lead is None or gap < lead['gap']:
                    lead = tgt
            else:
                if obstacle is None or gap < obstacle['gap']:
                    obstacle = tgt
        return lead, obstacle

    @staticmethod
    def _frame_to_now(pose_f, pose_n, x_r, y_f):
        wx, wy = _to_world(pose_f, x_r, y_f)
        return _from_world(pose_n, wx, wy)

    @staticmethod
    def _vel_to_now(pose_f, pose_n, vx_r, vy_f):
        c0, s0 = math.cos(pose_f[2]), math.sin(pose_f[2])
        vxw = vx_r * s0 + vy_f * c0
        vyw = -vx_r * c0 + vy_f * s0
        c1, s1 = math.cos(pose_n[2]), math.sin(pose_n[2])
        return vxw * s1 - vyw * c1, vxw * c1 + vyw * s1


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(PlanNode, cfg, ros_args)


if __name__ == '__main__':
    main()
