# -*- coding: utf-8 -*-
"""独立安全监控与降级判定。

输入自车状态、三主路观测时间与候选轨迹的停车可行性，输出运行模式：
  0 正常；1 受限；2 失效。判定规则遵循 Spec 2.3：
  - 受限：必要视觉分支超过两个目标更新周期未取得新观测、连续无新观测周期达到门限、
    或车道候选冲突；禁止新换道、绕行、起步和提高目标速度。
  - 失效：必要观测年龄超过 500 ms、位姿不可信、无可证停车轨迹或关键时钟无效；
    撤销正常授权、记录原因并请求接管。
  - 恢复：需有效新观测重新建立连续路径且停车检查通过。
首次检出即进入风险判断的暂定目标单独触发速度限制，不等待确认。
"""
import math



class SafetyMonitor:
    def __init__(self, cfg, perception_period_s=0.2):
        s = dict(((cfg.get('plan') or {}).get('safety') or {}))
        p = dict(cfg.get('plan') or {})
        self.cfg_normal = float(s.get('normal_age_s', 0.20))
        self.cfg_limited = float(s.get('limited_age_s', 0.40))
        self.cfg_fail = float(s.get('fail_age_s', 0.50))
        self.limited_cycles = int(s.get('limited_cycles', 2))
        self.stop_margin_s = float(s.get('stop_margin_s', 0.25))
        self.takeover = bool(s.get('takeover_on_fail', True))
        self.min_risk_conf = float(s.get('min_risk_conf', 0.35))
        self.risk_decel = float(s.get('risk_decel', 1.5))
        self.ego_half_len = float(p.get('ego_half_len', 3.898))
        self.ego_half_w = float(p.get('ego_half_width', 1.082))
        self.corridor_half_w = float(s.get('corridor_half_w', 1.35))
        self.perception_period_s = float(perception_period_s)
        self.reset()

    def reset(self):
        self.mode = 2
        self.mode_reasons = ['init']
        self.cycles_stale = 0
        self.request_takeover = False
        self.last_fresh_t = None
        self.n_normal = 0
        self.n_limited = 0
        self.n_failed = 0

    def set_period(self, period_s):
        self.perception_period_s = max(0.02, float(period_s))

    def evaluate(self, now_ns, obs_stamps, pose_status, pose_quality, lane_conflict,
                 stop_feasible, record=True):
        """obs_stamps: dict 分支名 -> 曝光时间戳 ns（None 表示缺失）。

        返回 dict(mode, reasons, permission, v_cap_ratio, allow_new_behavior, hold,
        request_takeover, ages)。
        """
        now_ns = int(now_ns)
        ages = {}
        missing = []
        for name in ('objects', 'lanes', 'bev'):
            t = obs_stamps.get(name)
            if t is None:
                missing.append(name)
                ages[name] = None
            else:
                ages[name] = max(0.0, (now_ns - int(t)) * 1e-9)
        limit_age = max(self.cfg_normal, 2.0 * self.perception_period_s)
        fail_age = max(self.cfg_fail, limit_age + 1e-3)
        reasons = list(missing and ['missing:' + ','.join(missing)] or [])
        limited = False
        failed = False
        if missing:
            failed = True
        if any(a is not None and a > fail_age for a in ages.values()):
            failed = True
            reasons.append('obs_age_fail')
        if pose_status == 'invalid':
            failed = True
            reasons.append('pose_invalid')
        elif pose_status == 'extrap':
            limited = True
            reasons.append('pose_extrap')
        if not stop_feasible:
            failed = True
            reasons.append('no_stop_trajectory')
        any_limited = any(a is not None and a > limit_age for a in ages.values())
        if any_limited:
            limited = True
            reasons.append('obs_age_limited')
            if record:
                self.cycles_stale += 1
        else:
            if record:
                self.cycles_stale = 0
        if self.cycles_stale >= self.limited_cycles:
            limited = True
            reasons.append('stale_cycles')
        if lane_conflict:
            limited = True
            reasons.append('lane_conflict')
        if failed:
            mode = 2
        elif limited:
            mode = 1
        else:
            mode = 0
        # 模式切换与恢复记录
        if mode != self.mode:
            self.mode = mode
        self.mode_reasons = reasons
        if record:
            if mode == 0:
                self.n_normal += 1
            elif mode == 1:
                self.n_limited += 1
            else:
                self.n_failed += 1
        self.request_takeover = bool(mode == 2 and self.takeover)
        return dict(
            mode=mode, reasons=reasons, ages=ages,
            permission=('ALLOW' if mode == 0 else ('LIMITED' if mode == 1 else 'FAILED')),
            allow_new_behavior=(mode == 0),
            v_cap_ratio=(1.0 if mode == 0 else (0.5 if mode == 1 else 0.0)),
            hold=(mode == 2), request_takeover=self.request_takeover)

    def risk_limit(self, objects_plan, v_ego, final_gap=4.0):
        """暂定风险候选的速度限制。objects_plan: 当前规划系下的目标 dict 列表。"""
        v_cap = None
        hit = None
        for o in objects_plan:
            if int(o.get('confirm', 1)) != 0 or not o.get('risk', False):
                continue
            if float(o.get('confidence', 0.0)) < self.min_risk_conf:
                continue
            if float(o.get('age_s', 0.0)) > 0.5:
                continue
            xl = float(o.get('xf', 0.0))
            yl = float(o.get('yl', 0.0))
            if abs(yl) > self.ego_half_w + self.corridor_half_w:
                continue
            rad = 0.5 * math.hypot(float(o.get('L', 2.0)), float(o.get('W', 2.0)))
            dist_front = xl - rad - self.ego_half_len
            if dist_front < -0.5:
                dist_front = 0.0
            # 下界距离对应的可停速度
            s_allow = max(0.0, dist_front - final_gap)
            v_allowed = math.sqrt(2.0 * self.risk_decel * s_allow)
            if v_cap is None or v_allowed < v_cap:
                v_cap = v_allowed
                hit = o
        return v_cap, hit
