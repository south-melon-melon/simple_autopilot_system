# -*- coding: utf-8 -*-
"""控制节点：按 system.control_hz 运行 controller.py，发布 /autopilot/control/command。

- 优先消费规划发布的带时间轨迹 traj_*（control.use_traj），按当前时间推进前瞻点；
  轨迹过期、规划失效（mode=2）、自车状态无效或输入超时由本节点独立否决，输出驻车制动。
- 记录期望转角、最终受限转角与实际反馈，三者可离线核对。
"""
from autopilot_nodes import bootstrap  # noqa: F401  必须在导入 rclpy 之前

import math
import time

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from autopilot_msgs.msg import EgoState, PlanState, ControlCommand

from ..common import config as ap_config
from ..common.config import stamp_ns, set_stamp
from .controller import Controller, traj_veto_reason, make_path_frame
from ..common.metrics import JsonlWriter
from ..common.meta import new_session_id

TOPIC_EGO = '/autopilot/ego/state'
TOPIC_PLAN = '/autopilot/plan/state'
TOPIC_CONTROL = '/autopilot/control/command'


class ControlNode(Node):
    def __init__(self, cfg):
        super().__init__('autopilot_control')
        self.cfg = cfg
        self.hz = float(cfg['system']['control_hz'])
        self.stale_ns = float(cfg['system']['stale_s']) * 1e9
        self.veto_on_limited = bool(cfg['control'].get('veto_on_limited', False))
        self.use_traj = (cfg['plan'].get('mode', 'core') == 'core'
                         and bool(cfg['control'].get('use_traj', True)))
        self.hold_brake = float(cfg['control']['long']['hold_brake'])
        self.ctrl = Controller(cfg)
        self.plan = None
        self.plan_t = 0
        self.plan_stamp = None
        self.ego = None
        self.ego_t = 0
        self.n_veto = 0
        # 最近一次实际输出的横向指令，用于否决/失效期间保持，不直接归零转角
        self.last_steer = 0.0
        self.last_steer_raw = 0.0
        self.last_delta_deg = 0.0
        self.last_delta_raw_deg = 0.0
        self.metrics = JsonlWriter('control')
        self.n_step = 0
        self.session_id = new_session_id()
        self.source_id = str(cfg['system'].get('data_source', 'phone'))
        self.segment_id = 0
        self.plan_session = None
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, depth=20)
        self.pub = self.create_publisher(ControlCommand, TOPIC_CONTROL, qos)
        self.create_subscription(PlanState, TOPIC_PLAN, self._on_plan, qos)
        self.create_subscription(EgoState, TOPIC_EGO, self._on_ego, qos)
        self.timer = self.create_timer(1.0 / self.hz, self._on_timer)

    def _on_plan(self, msg):
        psid = int(getattr(msg, 'session_id', 0) or 0)
        if self.plan_session is not None and psid != self.plan_session:
            self.ctrl.reset()
        self.plan_session = psid
        self.plan = msg
        self.plan_t = self.get_clock().now().nanoseconds
        self.plan_stamp = stamp_ns(msg)
        self.segment_id = int(getattr(msg, 'segment_id', 0) or 0)

    def _on_ego(self, msg):
        self.ego = msg
        self.ego_t = self.get_clock().now().nanoseconds

    def _veto_reason(self, now):
        if self.plan is None or self.ego is None:
            return 'no_input'
        if not bool(self.ego.valid):
            return 'ego_invalid'
        if now - self.ego_t > self.stale_ns or now - self.plan_t > self.stale_ns:
            return 'input_stale'
        plan_age = (now - self.plan_stamp) * 1e-9 if self.plan_stamp is not None else 99.0
        if not -0.1 <= plan_age <= self.stale_ns * 1e-9:
            return 'plan_age'
        if bool(self.plan.stale):
            return 'obs_stale'
        if int(self.plan.mode) == 2:
            return 'mode_failed'
        if not self.plan.valid or int(self.plan.mode) not in (0, 1):
            return 'plan_invalid'
        if self.veto_on_limited and int(self.plan.mode) == 1:
            return 'mode_limited'
        obs_age = float(self.plan.obs_age) + max(0.0, plan_age)
        if not 0 <= obs_age <= self.stale_ns * 1e-9:
            return 'obs_age'
        values = [self.ego.v_long, self.ego.yaw_rate, self.ego.steer_deg,
                  self.plan.v_ref, self.plan.a_min, *self.plan.ycoef]
        if self.plan.has_a_ff:
            values.append(self.plan.a_ff)
        if not all(map(math.isfinite, values)):
            return 'input_nonfinite'
        if self.use_traj:
            return traj_veto_reason(self.plan, plan_age, float(self.ego.v_long))
        return ''

    def _on_timer(self):
        now = self.get_clock().now().nanoseconds
        dt = 1.0 / self.hz
        out = ControlCommand()
        set_stamp(out, now)
        out.header.frame_id = 'ego'
        reason = self._veto_reason(now)
        plan_age = ((now - self.plan_stamp) * 1e-9) if self.plan_stamp is not None else 0.0
        out.plan_frame = int(getattr(self.plan, 'obs_frame', 0)) if self.plan is not None else 0
        out.plan_age = float(max(0.0, plan_age))
        out.obs_age = float((max(0.0, plan_age) + float(getattr(self.plan, 'obs_age', 0.0)))
                            if self.plan is not None else 0.0)
        out.session_id = int(self.session_id & 0xFFFFFFFFFFFFFFFF)
        out.segment_id = int(self.segment_id or 0)
        out.plan_session_id = int(self.plan_session or 0)
        out.source_id = self.source_id
        out.vetoed = bool(reason)
        out.veto_reason = reason
        if reason:
            self.n_veto += 1
            # 否决/失效时保持上一有效横向指令，不直接归零转角；纵向输出制动，紧急失效时加强制动
            out.steer = float(self.last_steer)
            out.steer_raw = float(self.last_steer_raw)
            out.throttle = 0.0
            emg = bool(self.plan is not None and (int(self.plan.mode) == 2 or bool(self.plan.emg)))
            out.brake = max(self.hold_brake,
                            float(self.cfg['control']['long'].get('hold_brake_emg', self.hold_brake))
                            if emg else 0.0)
            out.delta_deg = float(self.last_delta_deg)
            out.delta_raw_deg = float(self.last_delta_raw_deg)
            out.a_cmd = 0.0
            out.v_err = 0.0
            self.pub.publish(out)
            self.metrics.write(dict(event='ctrl', seq=self.n_step, stamp_ns=int(now),
                                    mono_ns=int(time.perf_counter_ns()),
                                    vetoed=True, reason=reason, plan_age=out.plan_age,
                                    obs_age=out.obs_age, plan_frame=int(out.plan_frame)))
            self.n_step += 1
            return
        p, e = self.plan, self.ego
        path_pts = make_path_frame(p, out.plan_age) if self.use_traj else None
        ycoef = (0.0, 0.0, 0.0) if self.use_traj and path_pts is None else p.ycoef
        plan = dict(v_ref=float(p.v_ref), ycoef=ycoef, hold=bool(p.hold),
                    state=str(p.state), a_ff=float(p.a_ff) if p.has_a_ff else None,
                    a_min=float(p.a_min), emg=bool(p.emg), curve_fast=bool(p.curve_fast),
                    perc=bool(p.perc), path_pts=path_pts)
        ego = dict(v=float(e.v_long), yaw_rate=float(e.yaw_rate), steer_deg=float(e.steer_deg))
        r = self.ctrl.step(plan, ego, dt)
        out.steer = float(r['steer'])
        out.steer_raw = float(r.get('steer_raw', r['steer']))
        out.throttle = float(r['throttle'])
        out.brake = float(r['brake'])
        out.delta_deg = float(r['delta_deg'])
        out.delta_raw_deg = float(r.get('delta_raw_deg', r['delta_deg']))
        out.a_cmd = float(r['a_cmd'])
        out.v_err = float(r['v_err'])
        self.last_steer = float(out.steer)
        self.last_steer_raw = float(out.steer_raw)
        self.last_delta_deg = float(out.delta_deg)
        self.last_delta_raw_deg = float(out.delta_raw_deg)
        self.pub.publish(out)
        self.metrics.write(dict(
            event='ctrl', seq=self.n_step, stamp_ns=int(now), mono_ns=int(time.perf_counter_ns()),
            vetoed=False, reason='',
            plan_age=out.plan_age, obs_age=out.obs_age, plan_frame=int(out.plan_frame),
            state=str(p.state), mode=int(p.mode), behavior=str(p.behavior),
            v=round(float(e.v_long), 3), v_ref=round(float(p.v_ref), 3),
            steer=round(out.steer, 4), steer_raw=round(out.steer_raw, 4),
            delta_deg=round(out.delta_deg, 3), delta_raw_deg=round(out.delta_raw_deg, 3),
            delta_actual=round(float(e.steer_deg), 3),
            throttle=round(out.throttle, 3), brake=round(out.brake, 3),
            a_cmd=round(out.a_cmd, 3)))
        self.n_step += 1


def main():
    args, ros_args = ap_config.parse_args()
    cfg = ap_config.load_config(args.config)
    ap_config.spin(ControlNode, cfg, ros_args)


if __name__ == '__main__':
    main()
