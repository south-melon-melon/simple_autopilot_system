# -*- coding: utf-8 -*-
"""自车局部运动估计与位姿历史。

- EgoOdometry：以底盘纵向速度积分距离，以去零偏横摆角速度积分航向，中点航向更新平面位置；
  停车估计横摆零偏；有实际前轮转角时用 v*tan(delta)/L 校验横摆；信号缺失、间隔过大或
  残差异常时降低质量。仅有车速时不能假设航向不变继续正常过弯（横摆缺失时质量下降）。
- EgoPoseTracker：把 EgoState 反馈接到 EgoOdometry，按 ego.motion.pose_source 选择
  反馈推算或参考位姿，维护可区分插值、受限外推与失效的位姿历史。
坐标：世界系 X 东、Y 北，heading 自 +X 逆时针；ego 自车坐标系 FLU（x 前、y 左，原点后轴中心地面投影），
规划系与 ego 同轴同向、原点取当前规划时刻自车；cf 相机地面系（x 右、y 前）仅感知内部使用。
"""
import bisect
import collections
import math
import threading

# 位姿状态
INTERP = 'interp'
EXTRAP = 'extrap'
INVALID = 'invalid'


class EgoOdometry:
    """反馈推算自车位姿。时间单位 ns，速度 m/s，横摆角速度 rad/s。"""

    def __init__(self, wheelbase=3.005, max_extrap_s=0.25, time_jump_s=0.5,
                 yaw_bias_still_v=0.05, yaw_bias_tau_s=2.0, standstill_s=1.5,
                 curvature_tol=0.08, hist_max=2000, normal_extrap_s=0.08,
                 freeze_stationary_heading=False):
        self.wheelbase = float(wheelbase)
        self.max_extrap_s = float(max_extrap_s)
        self.normal_extrap_s = float(normal_extrap_s)
        self.time_jump_s = float(time_jump_s)
        self.bias_v = float(yaw_bias_still_v)
        self.bias_tau = float(yaw_bias_tau_s)
        self.standstill_s = float(standstill_s)
        self.curv_tol = float(curvature_tol)
        self.hist_max = int(hist_max)
        self.freeze_stationary_heading = bool(freeze_stationary_heading)
        self.reset()

    def reset(self):
        # (t_ns, x, y, h, v, yaw_rate, quality, v_lat)
        self.hist = collections.deque(maxlen=self.hist_max)
        self.x = 0.0
        self.y = 0.0
        self.h = 0.0
        self.yaw_bias = 0.0
        self.standstill_t = 0.0
        self.curv_resid = None
        self.quality = 1.0
        self.last_t = None
        self.last_v = 0.0
        self.last_w = 0.0
        self.last_valid_t = None
        self.n_gap = 0
        self.n_resid = 0
        self.n_reset = 0

    def seed(self, t_ns, x, y, heading):
        """以第一条有效位姿作为局部固定系起点。"""
        self.reset()
        self.x, self.y, self.h = float(x), float(y), float(heading)
        self.hist.append((int(t_ns), self.x, self.y, self.h, 0.0, 0.0, 1.0, 0.0))
        self.last_t = int(t_ns)
        self.last_valid_t = int(t_ns)

    def update(self, t_ns, v_long, yaw_rate, steer_deg=None, valid=True):
        """推进一步。返回事件列表：['reset']、['gap']、['curv']、['invalid']。"""
        events = []
        t_ns = int(t_ns)
        if not valid:
            self.quality = max(0.0, self.quality * 0.5)
            return ['invalid']
        if self.last_t is None:
            self.seed(t_ns, self.x, self.y, self.h)
            return events
        if t_ns == self.last_t:
            # 同一时间戳重复到达（多订阅者或重发）不重复积分
            if self.hist and self.hist[-1][0] == t_ns:
                it = self.hist[-1]
                self.hist[-1] = (t_ns, it[1], it[2], it[3], float(v_long), float(yaw_rate),
                                 it[6], it[7])
            self.last_v = float(v_long)
            self.last_w = float(yaw_rate)
            return events
        if t_ns < self.last_t:
            # 时间回退必须开始新片段
            self.reset()
            self.seed(t_ns, 0.0, 0.0, 0.0)
            self.n_reset += 1
            return ['reset']
        dt = (t_ns - self.last_t) * 1e-9
        v = float(v_long)
        w_raw = float(yaw_rate)
        q = 1.0
        if dt > self.time_jump_s:
            events.append('gap')
            self.n_gap += 1
            q *= 0.5
        # 停车零偏估计
        if abs(v) < self.bias_v:
            self.standstill_t += dt
            if self.standstill_t >= self.standstill_s:
                # 仅在静止且持续较久后向当前角速度平均，抑制零偏
                alpha = min(1.0, dt / max(self.bias_tau, 1e-3))
                self.yaw_bias += alpha * (w_raw - self.yaw_bias)
        else:
            self.standstill_t = 0.0
        w = w_raw - self.yaw_bias
        if self.freeze_stationary_heading and abs(v) < self.bias_v:
            w = 0.0
        # 用实际前轮角校验横摆
        if steer_deg is not None:
            w_pred = v * math.tan(math.radians(float(steer_deg))) / max(self.wheelbase, 1e-3)
            resid = w - w_pred
            self.curv_resid = resid
            if abs(resid) > self.curv_tol and abs(v) > 0.5:
                events.append('curv')
                self.n_resid += 1
                q *= 0.7
        # 中点航向积分
        h_mid = self.h + 0.5 * w * dt
        ds = v * dt
        self.x += ds * math.cos(h_mid)
        self.y += ds * math.sin(h_mid)
        self.h = _wrap(self.h + w * dt)
        self.last_t = t_ns
        self.last_v = v
        self.last_w = w
        self.last_valid_t = t_ns
        self.quality = float(min(1.0, max(0.0, 0.5 * self.quality + 0.5 * q)))
        self.hist.append((t_ns, self.x, self.y, self.h, v, w, self.quality, 0.0))
        return events

    def pose_at(self, t_ns):
        """返回 (pose, status, quality)。status ∈ {'interp','extrap','invalid'}。"""
        if not self.hist:
            return None, INVALID, 0.0
        t_ns = int(t_ns)
        ts = [it[0] for it in self.hist]
        i = bisect.bisect_left(ts, t_ns)
        if i < len(ts) and ts[i] == t_ns:
            it = self.hist[i]
            return (it[1], it[2], it[3]), INTERP, it[6]
        if 0 < i < len(ts):
            t0, x0, y0, h0, v0, w0, q0, _ = self.hist[i - 1]
            t1, x1, y1, h1, v1, w1, q1, _ = self.hist[i]
            a = (t_ns - t0) / float(t1 - t0)
            return ((x0 + a * (x1 - x0), y0 + a * (y1 - y0), _wrap(h0 + a * _wrap(h1 - h0))),
                    INTERP, 0.5 * (q0 + q1))
        if t_ns > ts[-1]:
            dt = (t_ns - ts[-1]) * 1e-9
            if dt > self.max_extrap_s:
                return None, INVALID, 0.0
            t_last, x, y, h, v, w, q, _ = self.hist[-1]
            h_mid = h + 0.5 * w * dt
            st = 'hold' if dt <= self.normal_extrap_s else EXTRAP
            return ((x + v * dt * math.cos(h_mid), y + v * dt * math.sin(h_mid), _wrap(h + w * dt)),
                    st, q * max(0.0, 1.0 - dt / max(self.max_extrap_s, 1e-3)))
        # 早于历史起点
        dt = (ts[0] - t_ns) * 1e-9
        if dt <= self.max_extrap_s:
            t0, x, y, h, v, w, q, _ = self.hist[0]
            h_mid = h - 0.5 * w * dt
            st = 'hold' if dt <= self.normal_extrap_s else EXTRAP
            return ((x - v * dt * math.cos(h_mid), y - v * dt * math.sin(h_mid), _wrap(h - w * dt)),
                    st, q * max(0.0, 1.0 - dt / max(self.max_extrap_s, 1e-3)))
        return None, INVALID, 0.0


class EgoPoseTracker:
    """节点共用的位姿历史入口，消费 EgoState 字段。

    pose_source = feedback：用 v_long 与 yaw_rate 积分；首条有效状态或片段切换时以该条
        x、y、heading 作为局部固定系起点（只作原点，不用于后续位置更新）。
    pose_source = reference：直接采用 EgoState 的 x、y、heading（离线归因对照）。
    """

    def __init__(self, cfg, wheelbase=3.005):
        m = dict((cfg.get('ego') or {}).get('motion') or {})
        self.source = str(m.get('pose_source', 'feedback'))
        self.segment_id = None
        self.started = False
        self.n_reset = 0
        self._lk = threading.RLock()
        self.odom = EgoOdometry(
            wheelbase=wheelbase, max_extrap_s=float(m.get('max_extrap_s', 0.25)),
            time_jump_s=float(m.get('time_jump_s', 0.5)),
            yaw_bias_still_v=float(m.get('yaw_bias_still_v', 0.05)),
            yaw_bias_tau_s=float(m.get('yaw_bias_tau_s', 2.0)),
            standstill_s=float(m.get('standstill_s', 1.5)),
            curvature_tol=float(m.get('curvature_tol', 0.08)),
            normal_extrap_s=float(m.get('normal_extrap_s', 0.08)))

    def reset(self, reason='manual'):
        with self._lk:
            self.odom.reset()
            self.started = False
            self.n_reset += 1
            return ['reset:' + str(reason)]

    def update(self, t_ns, x, y, heading, v_long, yaw_rate, steer_deg=0.0, valid=True,
               segment_id=0):
        with self._lk:
            return self._update_locked(t_ns, x, y, heading, v_long, yaw_rate, steer_deg,
                                       valid, segment_id)

    def _update_locked(self, t_ns, x, y, heading, v_long, yaw_rate, steer_deg, valid,
                       segment_id):
        events = []
        if self.segment_id is None:
            self.segment_id = int(segment_id)
        elif int(segment_id) != self.segment_id:
            self.segment_id = int(segment_id)
            self.odom.reset()
            self.started = False
            events.append('reset:segment')
            self.n_reset += 1
        if not valid:
            self.odom.quality = max(0.0, self.odom.quality * 0.5)
            self.odom.last_valid_t = None
            return events + ['invalid']
        if not self.started:
            if self.source == 'reference':
                if self.odom.hist and int(t_ns) <= self.odom.hist[-1][0]:
                    self.odom.reset()
                    events.append('reset:time')
                    self.n_reset += 1
                self.odom.seed(t_ns, x, y, heading)
                self.odom.hist[-1] = (int(t_ns), float(x), float(y), float(heading),
                                      float(v_long), float(yaw_rate), 1.0, 0.0)
                self.odom.last_v = float(v_long)
                self.odom.last_w = float(yaw_rate)
            else:
                self.odom.seed(t_ns, x, y, heading)
                self.odom.last_v = float(v_long)
                self.odom.last_w = float(yaw_rate)
            self.started = True
            return events
        if self.source == 'reference':
            if int(t_ns) < self.odom.hist[-1][0]:
                self.odom.reset()
                self.odom.seed(t_ns, x, y, heading)
                events.append('reset:time')
                self.n_reset += 1
                return events
            if int(t_ns) == self.odom.hist[-1][0]:
                self.odom.hist[-1] = (int(t_ns), float(x), float(y), float(heading),
                                      float(v_long), float(yaw_rate), 1.0, 0.0)
                return events
            self.odom.x, self.odom.y, self.odom.h = float(x), float(y), float(heading)
            self.odom.last_t = int(t_ns)
            self.odom.last_v = float(v_long)
            self.odom.last_w = float(yaw_rate)
            self.odom.last_valid_t = int(t_ns)
            self.odom.hist.append((int(t_ns), float(x), float(y), float(heading),
                                   float(v_long), float(yaw_rate), 1.0, 0.0))
            return events
        ev = self.odom.update(t_ns, v_long, yaw_rate, steer_deg=steer_deg, valid=True)
        if 'reset' in ev:
            self.n_reset += 1
            # 时间回退后以当前状态重新建立起点
            self.odom.seed(t_ns, x, y, heading)
        return events + ev

    def pose_at(self, t_ns):
        with self._lk:
            return self.odom.pose_at(t_ns)

    def latest(self):
        with self._lk:
            if not self.odom.hist:
                return None, INVALID, 0.0
            it = self.odom.hist[-1]
            return (it[1], it[2], it[3]), INTERP, it[6]

    def latest_t(self):
        with self._lk:
            return self.odom.hist[-1][0] if self.odom.hist else None


def _wrap(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def ego_plan_from_vehicle(x_r, y_f):
    """旧 cf 相机地面系 (x 右, y 前) -> 规划系/ego (x 前, y 左)，等价于 geometry.cf_to_ego。"""
    return y_f, -x_r


def vehicle_from_ego_plan(xf, yl):
    return -yl, xf


def plan_to_world(pose, xf, yl):
    """ego/规划系点（以该 pose 自车后轴中心为原点，x 前 y 左）-> 世界系。"""
    X, Y, h = pose
    c, s = math.cos(h), math.sin(h)
    # 规划系 x 沿 heading，y 沿 heading 左法向 (-sin, cos)
    return X + xf * c - yl * s, Y + xf * s + yl * c


def world_to_plan(pose, wx, wy):
    X, Y, h = pose
    c, s = math.cos(h), math.sin(h)
    dx, dy = wx - X, wy - Y
    return dx * c + dy * s, -dx * s + dy * c
