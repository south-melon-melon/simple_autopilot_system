# -*- coding: utf-8 -*-
"""环境模型节点：感知后融合，独立进程运行。

职责（对应 docs/模块化ROS2自动驾驶系统重构任务.md 第 9 节）：
  EgoState    -> EgoPoseTracker（位姿历史与位姿-观测时间对齐）
  objects     -> EnvModel.update_objects（目标时序融合、静态记忆、迟到/重复帧处理）
  lanes       -> LaneModel.update（持久边界 ID、运动补偿关联、历史保留）
  bev         -> EnvModel.update_drivable（可行驶与空闲证据、局部记忆）
触发节奏与原 plan_node 相同：目标更新触发 obs、暂定风险候选触发 risk、感知中断时触发 timer。
每次触发在快照时刻生成同一参考位姿下的三路融合结果并发布：
  /autopilot/world/objects  WorldObjects
  /autopilot/world/lanes    WorldLanes
  /autopilot/world/bev      WorldBevGrid
  /autopilot/world/status   ModuleStatus
规划进程不再维护 LaneModel / EnvModel 历史，只消费这些话题。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import array
import time

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from autopilot_msgs.msg import (EgoState, Object3DArray, LaneArray, BevGrid,
                                WorldObjects, WorldObject, WorldLanes, WorldBevGrid)
from autopilot_msgs.msg import ModuleStatus

from ..common import config as ap_config
from ..common.config import stamp_ns, set_stamp
from ..common.meta import (new_session_id, fill_meta, make_module_status,
                   STATUS_WAITING_INPUT, STATUS_RUNNING, STATUS_DEGRADED, STATUS_ERROR)
from ..localization.ego_odometry import EgoPoseTracker
from .lane_model import LaneModel
from .env_model import EnvModel
from ..common.metrics import JsonlWriter

TOPIC_EGO = '/autopilot/ego/state'
TOPIC_OBJECTS = '/autopilot/perception/objects'
TOPIC_LANES = '/autopilot/perception/lanes'
TOPIC_BEV = '/autopilot/perception/bev'
TOPIC_WORLD_OBJECTS = '/autopilot/world/objects'
TOPIC_WORLD_LANES = '/autopilot/world/lanes'
TOPIC_WORLD_BEV = '/autopilot/world/bev'
TOPIC_WORLD_STATUS = '/autopilot/world/status'


import importlib
from autopilot_nodes.visualization import node_manager as _nm
_WM_BASES = tuple(importlib.import_module(m).WorldModelPrivateMixin
                  for m in _nm.REGISTRY.get("world_model_extensions", [])) or (object,)


class WorldModelNode(Node, *_WM_BASES):
    def __init__(self, cfg):
        super().__init__('autopilot_world_model')
        self.cfg = cfg
        self.pc = cfg['plan']
        self.hz = float(cfg['system']['plan_hz'])
        self.source_id = str(cfg['system'].get('data_source', 'phone'))
        self.session_id = new_session_id()
        self.ego = EgoPoseTracker(cfg, wheelbase=float(cfg['control']['wheelbase']))
        self.lane_model = LaneModel(cfg)
        self.env_model = EnvModel(cfg)
        # 输入缓存
        self.ego_msg = None
        self.ego_stamp = None
        self.objects = None
        self.lanes = None
        self.bev_msg = None
        self.stamps = dict(objects=None, lanes=None, bev=None)
        # 各感知分支最近一条消息的 result_valid；False 时该分支按缺失处理，只保留时间戳供年龄判断
        self.branch_valid = dict(objects=False, lanes=False, bev=False)
        # 各感知分支的会话号：感知进程重启后 session_id 变化，需要丢弃旧会话的融合历史
        self.src_sessions = dict(objects=None, lanes=None, bev=None)
        self._ext_lane_reference = None
        self.obj_recv_mono = None
        self.segment_id = None
        self.reset_count = 0
        self.n_snap = 0
        self._model_lock = None
        import threading
        self._model_lock = threading.RLock()
        self._wake = threading.Event()
        self._pending_obs = False
        self._risk_pending = False
        self._timer_due = False
        self._stop = False
        self._last_emit_mono = 0
        self._last_emit_input_stamp = None
        self._last_status = None
        self._last_status_ns = 0
        self.metrics = JsonlWriter('world')
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=20)
        qos_out = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub_objects = self.create_publisher(WorldObjects, TOPIC_WORLD_OBJECTS, qos_out)
        self.pub_lanes = self.create_publisher(WorldLanes, TOPIC_WORLD_LANES, qos_out)
        self.pub_bev = self.create_publisher(WorldBevGrid, TOPIC_WORLD_BEV, qos_out)
        self.pub_status = self.create_publisher(ModuleStatus, TOPIC_WORLD_STATUS, qos_out)
        self.create_subscription(EgoState, TOPIC_EGO, self._on_ego, qos)
        self.create_subscription(Object3DArray, TOPIC_OBJECTS, self._on_objects, qos)
        self.create_subscription(LaneArray, TOPIC_LANES, self._on_lanes, qos)
        self.create_subscription(BevGrid, TOPIC_BEV, self._on_bev, qos)
        self.timer = self.create_timer(1.0 / self.hz, self._on_timer)
        self.status_timer = self.create_timer(0.5, self._on_status_timer)
        self._worker = threading.Thread(target=self._world_loop, name='world-worker', daemon=True)
        self._worker.start()
        self._publish_status_waiting(self.get_clock().now().nanoseconds)

    # ------------------------------------------------------------ 订阅
    def _reset_all(self, reason):
        self.ego.reset(reason)
        self.lane_model.reset()
        self.env_model.reset()
        self.stamps = dict(objects=None, lanes=None, bev=None)
        self.objects = None
        self.lanes = None
        self.bev_msg = None
        self.ego_stamp = None
        self._last_emit_input_stamp = None
        self.branch_valid = dict(objects=False, lanes=False, bev=False)
        self.reset_count += 1
        self.get_logger().info('环境模型片段复位：%s' % reason)

    def _on_ego(self, msg):
        if msg.valid:
            self._on_ego_inner(msg)

    def _on_ego_inner(self, msg):
        if not msg.valid:
            return
        seg = int(getattr(msg, 'segment_id', 0))
        if self.segment_id is None:
            self.segment_id = seg
        elif seg != self.segment_id:
            self.segment_id = seg
            self._reset_all('segment')
        stamp = stamp_ns(msg)
        if self.ego_stamp is not None and stamp < self.ego_stamp - 1_000_000:
            self._reset_all('time_reverse')
        self.ego_stamp = stamp
        self.ego_msg = msg
        self.ego.update(stamp, msg.x, msg.y, msg.heading, msg.v_long, msg.yaw_rate,
                        getattr(msg, 'steer_deg', 0.0), True, seg)

    def _flush_src_sessions(self, branch, msg):
        """记录感知分支的会话号；进程重启导致 session_id 变化时立即清理旧会话的融合状态。

        调用方已持有 _model_lock，必须在本次 update 之前调用，避免把旧会话的轨迹与新会话的
        观测混在同一目标上（目标 track_id 不能跨 session_id 复用）。返回发生会话变化的分支名。
        """
        try:
            sid = int(getattr(msg, 'session_id', 0) or 0)
        except Exception:
            sid = 0
        if sid == 0:
            return None
        old = self.src_sessions.get(branch)
        if old is None:
            self.src_sessions[branch] = sid
            return None
        if sid != old:
            # 同一新会话内的其余分支随后到达时不再重复复位
            self.src_sessions = dict(objects=sid, lanes=sid, bev=sid)
            self.lane_model.reset()
            self.env_model.reset()
            self.get_logger().info('感知来源会话变化（%s），清理融合状态' % branch)
            return branch
        return None

    def _ext_on_lanes(self, msg):
        pass

    def _on_lanes(self, msg):
        stamp = stamp_ns(msg)
        with self._model_lock:
            self.stamps['lanes'] = stamp
            self.lanes = msg
            self.branch_valid['lanes'] = bool(getattr(msg, 'result_valid', True))
            self._flush_src_sessions('lanes', msg)
            pose, status, _ = self.ego.pose_at(stamp)
            if pose is None:
                return
            if self.branch_valid['lanes']:
                self._ext_on_lanes(msg)
                lanes = [dict(x=l.x, y=l.y, score=l.score) for l in msg.lanes]
                self.lane_model.update(lanes, pose, stamp, frame_index=getattr(msg, 'frame_index', None))

    def _on_objects(self, msg):
        stamp = stamp_ns(msg)
        self.obj_recv_mono = time.perf_counter_ns()
        risk_new = False
        with self._model_lock:
            self.stamps['objects'] = stamp
            self.objects = msg
            self.branch_valid['objects'] = bool(getattr(msg, 'result_valid', True))
            self._flush_src_sessions('objects', msg)
            pose, status, _ = self.ego.pose_at(stamp)
            if pose is None:
                return
            items = []
            for o in msg.objects:
                items.append(dict(
                    track_id=int(o.track_id), class_id=int(o.class_id), cls=str(o.class_name),
                    x=float(o.x), y=float(o.y), z=float(o.z), length=float(o.length),
                    width=float(o.width), height=float(o.height), yaw=float(o.yaw),
                    vx=float(o.vx), vy=float(o.vy), confidence=float(o.confidence),
                    confirm_state=int(o.confirm_state), motion_state=int(o.motion_state),
                    risk=bool(o.risk), sigma_x=float(o.sigma_x), sigma_y=float(o.sigma_y),
                    sigma_vx=float(o.sigma_vx), sigma_vy=float(o.sigma_vy),
                    occluded_frames=int(o.occluded_frames), obs_age=float(o.obs_age)))
                if int(o.confirm_state) == 0:
                    risk_new = True
            if self.branch_valid['objects']:
                self.env_model.update_objects(items, pose, stamp,
                                              frame_index=getattr(msg, 'frame_index', None))
        self._pending_obs = True
        if risk_new:
            self._risk_pending = True
        self._wake.set()

    def _on_bev(self, msg):
        stamp = stamp_ns(msg)
        with self._model_lock:
            self.stamps['bev'] = stamp
            self.bev_msg = msg
            self.branch_valid['bev'] = bool(getattr(msg, 'result_valid', True))
            self._flush_src_sessions('bev', msg)
            pose, status, _ = self.ego.pose_at(stamp)
            if pose is None:
                return
            items = dict(x_min=float(msg.x_min), y_min=float(msg.y_min),
                         resolution=float(msg.resolution), nx=int(msg.nx), ny=int(msg.ny),
                         drivable=msg.drivable, valid=msg.valid)
            if self.branch_valid['bev']:
                self.env_model.update_drivable(items, pose, stamp,
                                               frame_index=getattr(msg, 'frame_index', None))

    # ------------------------------------------------------------ 定时与工作线程
    def _on_timer(self):
        self._timer_due = True
        self._wake.set()

    def _on_status_timer(self):
        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_status_ns < 400_000_000:
            return
        if self._last_status is not None:
            self.pub_status.publish(self._last_status)
            self._last_status_ns = now_ns
        else:
            self._publish_status_waiting(now_ns)

    def _perception_period_s(self):
        if not hasattr(self, '_obj_period_s'):
            self._obj_period_s = 0.2
            self._obj_last_stamp = None
        st = self.stamps.get('objects')
        if st is not None:
            if self._obj_last_stamp is not None and st > self._obj_last_stamp:
                dt = (st - self._obj_last_stamp) * 1e-9
                if 0.02 <= dt <= 1.0:
                    self._obj_period_s = 0.7 * self._obj_period_s + 0.3 * dt
            self._obj_last_stamp = st
        return float(np.clip(self._obj_period_s, 0.05, 0.5))

    def _world_loop(self):
        period = 1.0 / max(self.hz, 1.0)
        while not self._stop:
            if not (self._pending_obs or self._risk_pending or self._timer_due):
                self._wake.wait(0.02)
                self._wake.clear()
                continue
            obs = self._pending_obs
            risk = self._risk_pending
            self._pending_obs = False
            self._risk_pending = False
            self._timer_due = False
            if self.ego_msg is None or self.objects is None or self.lanes is None:
                continue
            now_mono = time.perf_counter_ns()
            since = (now_mono - self._last_emit_mono) * 1e-9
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
                # 定时触发仅用于感知中断时输出降级/失效环境快照；观测正常到达时由 obs 触发，
                # 避免重复快照
                if (self._last_emit_input_stamp is not None
                        and self._last_emit_input_stamp == self.stamps['objects']
                        and self.obj_recv_mono is not None
                        and (now_mono - self.obj_recv_mono) * 1e-9 < 1.5 * period):
                    continue
                trig = 'timer'
            now_ns = int(self.get_clock().now().nanoseconds)
            try:
                self._snapshot_and_publish(now_ns, trigger=trig)
            except Exception as e:
                self.get_logger().info('环境模型异常：%r' % (e,))

    # ------------------------------------------------------------ 快照与发布
    def _snapshot_and_publish(self, now_ns, trigger='timer'):
        t0 = time.perf_counter_ns()
        with self._model_lock:
            if self.ego_msg is None:
                return
            ego = self.ego_msg
            pose_now, pstatus, pq = self.ego.pose_at(now_ns)
            if pose_now is None:
                pose_now = (float(ego.x), float(ego.y), float(ego.heading))
                pstatus = 'invalid'
            pose_now = (float(pose_now[0]), float(pose_now[1]), float(pose_now[2]))
            latest_in = max([int(v) for v in (self.stamps['objects'], self.stamps['lanes'],
                                              self.stamps['bev']) if v is not None] or [int(now_ns)])
            if latest_in > now_ns:
                now_ns = latest_in
                pose_now2, pstatus2, pq2 = self.ego.pose_at(now_ns)
                if pose_now2 is not None:
                    pose_now = (float(pose_now2[0]), float(pose_now2[1]), float(pose_now2[2]))
                    pstatus = pstatus2
                    pq = pq2
            obs_msg = self.objects
            stamps_used = dict(self.stamps)
            branch_valid = dict(self.branch_valid)
            obs_frame_used = int(getattr(obs_msg, 'frame_index', 0)) if obs_msg is not None else 0
            lane_snap = self.lane_model.snapshot(pose_now, now_ns)
            bev = self.env_model.snapshot(now_ns, pose_now)
            lanes_world = self.lane_model.lanes_for_msg(pose_now, now_ns)
            seg = int(self.segment_id or 0)
            risk_pending = any(int(o.get('confirm', 1)) == 0 for o in bev.objects)
        self._last_emit_mono = time.perf_counter_ns()
        self._last_emit_input_stamp = stamps_used['objects']
        period = self._perception_period_s()
        fail_age = float(self.pc['safety'].get('fail_age_s', 0.5))
        normal_age = float(self.pc['safety'].get('normal_age_s', 0.20))
        limit_age = max(normal_age, 2.0 * period)
        fail_age = max(fail_age, limit_age + 1e-3)
        ages = {}
        for name in ('objects', 'lanes', 'bev'):
            st = stamps_used.get(name)
            ages[name] = None if st is None else max(0.0, (int(now_ns) - int(st)) * 1e-9)
        missing = [n for n in ('objects', 'lanes', 'bev') if ages[n] is None]
        branch_invalid = [n for n in ('objects', 'lanes', 'bev')
                          if ages[n] is not None and not branch_valid.get(n, True)]
        reasons = []
        if missing:
            reasons.append('missing:' + ','.join(missing))
        if branch_invalid:
            reasons.append('invalid:' + ','.join(branch_invalid))
        if any(a is not None and a > fail_age for a in ages.values()):
            reasons.append('obs_age_fail')
        if pstatus == 'invalid':
            reasons.append('pose_invalid')
        any_limited = any(a is not None and a > limit_age for a in ages.values())
        if any_limited:
            reasons.append('obs_age_limited')
        if (missing or branch_invalid
                or any(a is not None and a > fail_age for a in ages.values())
                or pstatus == 'invalid'):
            overall_valid = False
            status = STATUS_ERROR
        elif any_limited or pstatus == 'extrap':
            # 'hold' 是反馈采样间隙内的短时外推（ego.motion.normal_extrap_s），属于正常插值范围
            overall_valid = True
            status = STATUS_DEGRADED
        else:
            overall_valid = True
            status = STATUS_RUNNING
        reason = ','.join(reasons)
        out_ns = int(self.get_clock().now().nanoseconds)
        compute_ms = (time.perf_counter_ns() - t0) / 1e6
        self._publish_all(now_ns, out_ns, compute_ms, pose_now, pstatus, pq, seg,
                          obs_frame_used, stamps_used, lane_snap, bev, lanes_world,
                          overall_valid, status, reason, trigger, risk_pending,
                          ages, limit_age, fail_age, branch_valid)
        self.n_snap += 1
        self.metrics.write(dict(
            event='snapshot', seq=self.n_snap, stamp_ns=int(now_ns), trigger=trigger,
            session_id=int(self.session_id), segment_id=seg, valid=bool(overall_valid),
            status=status, reason=reason, obs_frame=obs_frame_used,
            n_obj=len(bev.objects), lane_ok=bool(lane_snap),
            lane_degraded=bool(lane_snap and lane_snap.get('degraded', False)),
            risk_pending=bool(risk_pending),
            pose_status=pstatus,
            age_objects=(None if ages['objects'] is None else round(ages['objects'], 4)),
            age_lanes=(None if ages['lanes'] is None else round(ages['lanes'], 4)),
            age_bev=(None if ages['bev'] is None else round(ages['bev'], 4)),
            compute_ms=round(compute_ms, 2)))

    def _publish_all(self, stamp_ns_used, out_ns, compute_ms, pose, pstatus, pq, seg,
                     frame_index, stamps_used, lane_snap, bev, lanes_world,
                     overall_valid, status, reason, trigger, risk_pending,
                     ages, limit_age, fail_age, branch_valid):
        src = self.source_id
        branch_ok = dict(branch_valid or {})

        def branch_valid(stamp, name):
            if stamp is None:
                return False, 'missing'
            if not branch_ok.get(name, True):
                return False, 'invalid:' + name
            age = max(0.0, (int(stamp_ns_used) - int(stamp)) * 1e-9)
            if age > fail_age:
                return False, 'obs_age_fail'
            if pstatus == 'invalid':
                return False, 'pose_invalid'
            return True, ''

        # ---- WorldObjects
        mo = WorldObjects()
        set_stamp(mo, int(stamp_ns_used))
        mo.header.frame_id = 'world'
        mo.frame_index = int(frame_index)
        ov, owhy = branch_valid(stamps_used.get('objects'), 'objects')
        fill_meta(mo, self.session_id, seg, ov,
                  status if ov else STATUS_ERROR, owhy or ('' if ov else reason),
                  stamps_used.get('objects') or int(stamp_ns_used), out_ns, compute_ms,
                  source_id=src, frame_index=frame_index)
        mo.ref_x = float(pose[0])
        mo.ref_y = float(pose[1])
        mo.ref_heading = float(pose[2])
        mo.pose_quality = float(pq)
        mo.pose_status = str(pstatus)
        mo.trigger = str(trigger)
        mo.risk_pending = bool(risk_pending)
        for o in bev.objects:
            wo = WorldObject()
            wo.track_id = int(o['id'])
            wo.class_name = str(o.get('cls', ''))
            wo.class_id = int(o.get('class_id', 0))
            wo.wx = float(o['wx'])
            wo.wy = float(o['wy'])
            wo.vwx = float(o.get('vwx', 0.0))
            wo.vwy = float(o.get('vwy', 0.0))
            wo.length = float(o['L'])
            wo.width = float(o['W'])
            wo.height = float(o['H'])
            wo.sigma_x = float(o.get('sigma_x', 0.0))
            wo.sigma_y = float(o.get('sigma_y', 0.0))
            wo.risk = bool(o.get('risk', False))
            wo.confirm_state = int(o.get('confirm', 1))
            wo.motion_state = int(o.get('motion_state', 0))
            wo.age_s = float(o.get('age_s', 0.0))
            wo.confidence = float(o.get('confidence', 0.0))
            wo.occluded = int(o.get('occluded', 0))
            wo.unknown_motion = bool(o.get('unknown_motion', False))
            wo.yaw_w = float(o.get('yaw_w', 0.0))
            wo.yaw_known = bool(o.get('yaw_known', False))
            mo.objects.append(wo)
        self.pub_objects.publish(mo)

        # ---- WorldLanes
        ml = WorldLanes()
        set_stamp(ml, int(stamp_ns_used))
        ml.header.frame_id = 'world'
        ml.frame_index = int(frame_index)
        lv, lwhy = branch_valid(stamps_used.get('lanes'), 'lanes')
        fill_meta(ml, self.session_id, seg, lv,
                  status if lv else STATUS_ERROR, lwhy or ('' if lv else reason),
                  stamps_used.get('lanes') or int(stamp_ns_used), out_ns, compute_ms,
                  source_id=src, frame_index=frame_index)
        ml.ref_x = float(pose[0])
        ml.ref_y = float(pose[1])
        ml.ref_heading = float(pose[2])
        ml.pose_quality = float(pq)
        ml.pose_status = str(pstatus)
        ml.trigger = str(trigger)
        if lane_snap is not None:
            ml.has_snapshot = True
            ml.xs = [float(v) for v in np.asarray(lane_snap['xs'], float)]
            ml.y = [float(v) for v in np.asarray(lane_snap['y'], float)]
            ml.kappa = [float(v) for v in np.asarray(lane_snap['kappa'], float)]
            ml.ycoef = [float(v) for v in (lane_snap.get('ycoef') or [])]
            ml.vis = float(lane_snap.get('vis', 0.0))
            ml.width = float(lane_snap.get('width', 3.5))
            ml.single_side = bool(lane_snap.get('single_side', False))
            ml.conflict = bool(lane_snap.get('conflict', False))
            ml.degraded = bool(lane_snap.get('degraded', False))
            ml.boundary_ids = [int(v) for v in (lane_snap.get('boundary_ids') or [])]
            ml.x_hi = float(lane_snap.get('x_hi', 0.0))
            ml.x_lo = float(lane_snap.get('x_lo', 0.0))
        else:
            ml.has_snapshot = False
            ml.vis = 0.0
            ml.width = float(self.lane_model.width_est)
        from autopilot_msgs.msg import Lane
        for l in lanes_world:
            lm = Lane()
            lm.score = float(l.get('score', 0.0))
            lm.x = [float(v) for v in l.get('x', [])]
            lm.y = [float(v) for v in l.get('y', [])]
            lm.lane_id = int(l.get('lane_id', 0))
            lm.side = int(l.get('side', 0))
            lm.vis_y_max = float(l.get('vis_y_max', 0.0))
            lm.quality = float(l.get('quality', 0.0))
            lm.extrapolated = bool(l.get('extrapolated', False))
            ml.lanes.append(lm)
        self.pub_lanes.publish(ml)

        # ---- WorldBevGrid
        mb = WorldBevGrid()
        set_stamp(mb, int(stamp_ns_used))
        mb.header.frame_id = 'world'
        mb.frame_index = int(frame_index)
        bv, bwhy = branch_valid(stamps_used.get('bev'), 'bev')
        fill_meta(mb, self.session_id, seg, bv,
                  status if bv else STATUS_ERROR, bwhy or ('' if bv else reason),
                  stamps_used.get('bev') or int(stamp_ns_used), out_ns, compute_ms,
                  source_id=src, frame_index=frame_index)
        mb.ref_x = float(pose[0])
        mb.ref_y = float(pose[1])
        mb.ref_heading = float(pose[2])
        mb.pose_quality = float(pq)
        mb.pose_status = str(pstatus)
        mb.trigger = str(trigger)
        from .env_model import GX0, GY0, GRES, GNX, GNY
        mb.x_min = float(GX0)
        mb.y_min = float(GY0)
        mb.resolution = float(GRES)
        mb.nx = int(GNX)
        mb.ny = int(GNY)
        a = array.array('B')
        a.frombytes((bev.free.astype(np.uint8) * 255).reshape(-1).tobytes())
        mb.free = a
        a = array.array('B')
        a.frombytes((bev.occupancy.astype(np.uint8) * 255).reshape(-1).tobytes())
        mb.occupancy = a
        a = array.array('B')
        a.frombytes((bev.occupancy_static.astype(np.uint8) * 255).reshape(-1).tobytes())
        mb.occupancy_static = a
        a = array.array('B')
        a.frombytes((np.clip(np.round(bev.drivable * 255.0), 0, 255)
                     .astype(np.uint8)).reshape(-1).tobytes())
        mb.drivable = a
        a = array.array('B')
        a.frombytes((bev.visible.astype(np.uint8) * 255).reshape(-1).tobytes())
        mb.visible = a
        mb.obs_age_s = float(bev.obs_age_s) if np.isfinite(bev.obs_age_s) else -1.0
        self.pub_bev.publish(mb)

        # ---- WorldModel status
        names = ['objects', 'lanes', 'bev']
        st_stamps = [stamps_used.get(n) for n in names]
        st_ages = [ages.get(n) for n in names]
        status_msg = make_module_status(
            'world_model', src, self.session_id, seg, frame_index,
            overall_valid, status, reason, stamps_used.get('objects') or int(stamp_ns_used),
            out_ns, compute_ms,
            input_names=names, input_stamps=[int(s) if s is not None else int(out_ns) for s in st_stamps],
            input_ages=[a if a is not None else -1.0 for a in st_ages],
            detail='trigger=%s pose_status=%s n_obj=%d lane=%s' % (
                trigger, pstatus, len(bev.objects), '1' if lane_snap else '0'))
        self._last_status = status_msg
        self._last_status_ns = out_ns
        self.pub_status.publish(status_msg)

    def _publish_status_waiting(self, now_ns):
        msg = make_module_status(
            'world_model', self.source_id, self.session_id, int(self.segment_id or 0), 0,
            False, STATUS_WAITING_INPUT, 'waiting for ego/objects/lanes/bev', now_ns, now_ns,
            0.0, input_names=['objects', 'lanes', 'bev'],
            input_stamps=[int(now_ns)] * 3, input_ages=[-1.0, -1.0, -1.0])
        self.pub_status.publish(msg)
        self._last_status = msg
        self._last_status_ns = now_ns


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(WorldModelNode, cfg, ros_args)


if __name__ == '__main__':
    main()
