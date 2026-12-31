# -*- coding: utf-8 -*-
"""控制层：横向控制器（lateral.py，config control.lateral 选择）+ 速度 PI 纵向。

横向与纵向控制器实现。相对原文件的改动只有
import 路径，算法与参数未改。
输出与驱动后端解耦：本模块给出 steer(归一化) / throttle / brake 及中间量。"""
import math

import numpy as np

from .lateral import make_lateral


def traj_veto_reason(plan, plan_age, v_now):
    """轨迹时间接口检查：非单调或长度不一致、已过期、剩余段不足时返回拒绝原因。"""
    if plan is None:
        return 'traj_invalid'
    arrays = [np.asarray(getattr(plan, 'traj_' + key), float)
              for key in ('t', 'x', 'y', 'heading', 'kappa', 'v', 'a')]
    ts, xs, ys = arrays[:3]
    if (not ts.size or any(a.shape != ts.shape or not np.isfinite(a).all() for a in arrays)
            or ts[0] < 0 or not np.all(np.diff(ts) > 0)):
        return 'traj_invalid'
    stationary_hold = bool(plan.hold) and abs(v_now) <= 0.5 and float(plan.v_ref) <= 0.05
    if ts.size == 1:
        return '' if stationary_hold else 'traj_short'
    if plan_age > float(ts[-1]) + 0.02:
        return 'traj_expired'
    seg = np.hypot(np.diff(xs), np.diff(ys))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    v_now = max(0.0, float(v_now))
    if s[-1] >= 1.0:
        s_cur = float(np.interp(min(max(plan_age, 0.0), float(ts[-1])), ts, s))
        if s[-1] - s_cur < max(0.5, 0.4 * v_now):
            return 'traj_short'
    elif not stationary_hold and (v_now > 0.5 or s[-1] < 1e-6):
        return 'traj_short'
    return ''


def make_path_frame(p, age_s):
    """由带时间轨迹构造当前车体系的前瞻点函数，按 traj_t 时间插值推进并消除规划龄期内位姿变化。"""
    xs = np.asarray(p.traj_x, float)
    ys = np.asarray(p.traj_y, float)
    hs = np.asarray(p.traj_heading, float)
    ks = np.asarray(p.traj_kappa, float)
    ts = np.asarray(p.traj_t, float)
    if xs.size < 2 or any(a.shape != xs.shape or not np.isfinite(a).all()
                          for a in (xs, ys, hs, ks, ts)):
        return None
    seg = np.hypot(np.diff(xs), np.diff(ys))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6 or not np.all(np.diff(ts) > 0):
        return None
    t_cur = float(min(max(age_s, 0.0), ts[-1]))
    s_cur = float(np.interp(t_cur, ts, s))
    hd0 = float(np.interp(s_cur, s, hs))
    c, sn = math.cos(-hd0), math.sin(-hd0)
    x0 = float(np.interp(s_cur, s, xs))
    y0 = float(np.interp(s_cur, s, ys))

    def frame(ld):
        st = min(s[-1], s_cur + float(ld))
        xt = float(np.interp(st, s, xs))
        yt = float(np.interp(st, s, ys))
        dx, dy = xt - x0, yt - y0
        xf = c * dx - sn * dy
        yl = sn * dx + c * dy
        hrel = float(np.interp(st, s, hs) - hd0)
        return xf, yl, hrel, float(np.interp(st, s, ks))
    return frame


class Controller:
    def __init__(self, cfg):
        c = cfg["control"]
        self.c = c
        self.cfg = cfg
        tbl = np.asarray(c["steer_table"], float)
        # 按前轮转角升序排列，建立 转角->steer 反查表
        order = np.argsort(tbl[:, 1])
        self.wheel_ang = tbl[order, 1]
        self.steer_of_ang = tbl[order, 0]
        self.wheelbase = float(c["wheelbase"])
        lc = c.get("lateral") or {}
        self.lat_type = str(lc.get("type", "pp"))
        self.lat_params = dict(lc.get("params") or {})
        self.reset()

    def reset(self):
        self.integ = 0.0
        self.steer_cmd = 0.0
        self.steer_cmd_prev = 0.0
        self.last_delta_deg = 0.0
        self.steer_raw = 0.0
        self.delta_raw_deg = 0.0
        self.throttle_cmd = 0.0
        self.brake_cmd = 0.0
        self.v_ref_f = None
        self.v_ref_f_prev = None
        self.a_ref_dot = 0.0
        self.a_cmd_prev = 0.0
        self.steer_f = None
        self._thr_init = False
        self.lat = make_lateral(self.lat_type, self.cfg, self.lat_params)
        self.lat.reset()

    def _steer_from_wheel(self, delta_deg):
        ang = float(np.clip(delta_deg, float(self.wheel_ang[0]), float(self.wheel_ang[-1])))
        return float(np.interp(ang, self.wheel_ang, self.steer_of_ang))

    def step(self, plan, ego, dt):
        c = self.c
        v = max(0.0, float(ego["v"]))
        # ---- 横向：config control.lateral 选择的控制器（pp/stanley/lqr/ffpid）----
        ego_lat = ego if "yaw_rate_raw" not in ego else dict(ego, yaw_rate=ego["yaw_rate_raw"])
        lat_obs = {"ycoef": plan["ycoef"]}
        if plan.get("perc", False) and v > 10.0:
            # 高速段限制纯跟踪曲率需求对应的横向加速度（抑制转向尖峰与弯前超调）；低速段不限制保证急弯跟踪
            cmax = self.lat_params.get("perc_a_lat_max")
            if cmax:
                lat_obs["a_lat_cap"] = float(cmax)
        pp = plan.get("path_pts")
        if callable(pp):
            lat_obs["path_frame"] = pp
            # 为使用曲率前馈/横摆误差模型的控制器补充路径曲率与前瞻曲率（PP 在 path_frame 分支不读这两项）
            try:
                lat_obs["kappa_path"] = float(pp(0.0)[3])
                lat_obs["kappa_ref"] = float(pp(max(0.5, v * 0.25))[3])
            except Exception:
                pass
        elif pp:
            arr = np.asarray(pp, float)
            if arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] >= 2:
                order = np.argsort(arr[:, 0])
                ax, ay = arr[order, 0], arr[order, 1]

                def _path_frame(ld, _ax=ax, _ay=ay):
                    x = float(ld)
                    y = float(np.interp(x, _ax, _ay))
                    return x, y, 0.0, 0.0
                lat_obs["path_frame"] = _path_frame
        lat_out = self.lat.step(lat_obs, ego_lat, dt)
        steer_lim = float(lat_out["steer"])
        delta_expected = float(lat_out["delta_deg"])
        steer_raw = steer_lim
        # 可选横向指令一阶低通（抑制低更新率感知路径噪声引起的转向抖动）
        tau_lat = float(self.lat_params.get("tau", 0.0) or 0.0)
        if tau_lat > 0.0:
            if self.steer_f is None:
                self.steer_f = steer_lim
            else:
                a_f = min(1.0, dt / (tau_lat + dt))
                self.steer_f += a_f * (steer_lim - self.steer_f)
            steer_raw = float(self.steer_f)
        # 最终统一限幅：转角幅值与每控制步变化率只在这里施加一次，报告与发送使用同一结果
        rate = float(self.c.get("steer_rate_per_tick", 0.12)) * max(dt / 0.05, 0.1)
        steer = float(np.clip(steer_raw, self.steer_cmd_prev - rate, self.steer_cmd_prev + rate))
        steer = float(np.clip(steer, -1.0, 1.0))
        self.steer_cmd_prev = steer
        self.steer_cmd = steer
        delta_deg = float(np.interp(steer, self.steer_of_ang, self.wheel_ang))
        self.last_delta_deg = delta_deg
        lat_diag = lat_out.get("diag") or {}
        ld = float(lat_diag.get("ld", 0.0))
        y_t = float(lat_diag.get("y_t", 0.0))
        kappa = float(lat_diag.get("kappa_cmd", 0.0))

        # ---- 纵向：速度 PI -> 油门/刹车 ----
        lg = c["long"]
        v_ref_raw = float(plan["v_ref"])
        if self.v_ref_f is None:
            self.v_ref_f = v_ref_raw
        else:
            tau = float(lg.get("vref_tau", 0.0))
            # 弯道限速触发降速时加快参考跟踪，缩短弯前制动延迟
            if plan.get("curve_fast") and v_ref_raw < self.v_ref_f - 0.15:
                tau = float(lg.get("vref_tau_curve", tau))
            alpha = min(1.0, dt / max(tau + 1e-6, 1e-6))
            self.v_ref_f += alpha * (v_ref_raw - self.v_ref_f)
        if self.v_ref_f_prev is not None:
            self.a_ref_dot = float((self.v_ref_f - self.v_ref_f_prev) / max(dt, 1e-6))
        self.v_ref_f_prev = self.v_ref_f
        emg = bool(plan.get("emg", False))
        if plan["hold"]:
            self.integ *= 0.9
            self.a_cmd_prev = 0.0
            # 失效/紧急降级保持优先于普通驻车保持：使用更强的制动，正常情况下仍用 hold_brake
            brake_hold = float(lg.get("hold_brake_emg", lg["hold_brake"])) if emg else float(lg["hold_brake"])
            throttle, brake = 0.0, brake_hold
            a_cmd = 0.0
            e = 0.0
        else:
            e = float(self.v_ref_f) - v
            amin = float(plan.get("a_min", lg["a_min"]))
            if plan.get("a_ff") is not None:
                # 停障 M4 直接加速度前馈 + 小速度反馈
                a_raw = float(np.clip(float(plan["a_ff"]) + float(lg.get("kp_stop", 0.6)) * e,
                                      amin, lg["a_max"]))
                slew_rate = float(lg.get("a_stop_slew", 3.0))
                if emg:
                    # 紧急制动：所需减速度超出舒适下限，按紧急变化率施加
                    slew_rate = float(lg.get("a_slew_emg", slew_rate))
                slew = slew_rate * dt
                self.integ *= 0.95
            else:
                # 参考速度变化率前馈（弯前减速/跟车间距律变化时提供所需加减速度）
                # 负向限幅覆盖设定速度斜坡（约 -1.67 m/s²）与弯前减速；无曲线降速需求时保留较大负前馈，
                # 避免斜坡减速段持续跟踪滞后。
                ff_lo = -3.5 if (plan.get("curve_fast") and self.a_ref_dot < -0.3) else -2.2
                a_ff_dot = float(np.clip(self.a_ref_dot, ff_lo, 1.5))
                a_p = lg["kp"] * e + a_ff_dot
                # 条件积分抗饱和：指令已饱和且误差同向时不再累积积分
                sat_hi = (a_p + self.integ) > lg["a_max"] and e > 0.0
                sat_lo = (a_p + self.integ) < amin and e < 0.0
                if not (sat_hi or sat_lo):
                    self.integ = float(np.clip(self.integ + lg["ki"] * e * dt,
                                               -lg["i_clamp"], lg["i_clamp"]))
                a_raw = float(np.clip(a_p + self.integ, amin, lg["a_max"]))
                # 紧急让行（a_min 低于舒适下限）时放宽加速度变化率，保证制动及时建立
                comfort_min = float(lg.get("a_comfort_min", amin))
                slew_rate = lg.get("a_stop_slew", lg.get("a_slew", 999.0)) if amin < comfort_min - 1e-6 else lg.get("a_slew", 999.0)
                # 非紧急速度 PI 分支从减速向加速释放时放宽减速度撤销斜率，避免对称低 a_slew 把车速压到目标以下
                if (not emg) and self.a_cmd_prev < 0.0 and a_raw > self.a_cmd_prev:
                    slew_rate = max(float(slew_rate), float(lg.get("a_slew_release", 4.0)))
                # 弯道限速降速（curve_active）且需减速时，放宽变化率上限使制动及时建立
                if plan.get("curve_fast") and (self.a_ref_dot < -0.3 or e < -0.3):
                    slew_rate = float(lg.get("a_slew_curve", slew_rate))
                if emg:
                    slew_rate = float(lg.get("a_slew_emg", slew_rate))
                slew = float(slew_rate) * dt
            a_cmd = float(np.clip(a_raw, self.a_cmd_prev - slew, self.a_cmd_prev + slew))
            self.a_cmd_prev = a_cmd
            # 带档纵向踏板模型：
            # 巡航零加速度油门 th0(v) = th_hold_slope*v + th_hold_0（exp004 稳态 trace 拟合），
            # 油门灵敏度 gain(v) = throttle_gain_v*v + throttle_gain_0，滑行减速度 coast(v) = gain*th0；
            # 巡航/跟车/速控用油门反解 th = th0 + a_cmd/gain，指令低于 -coast 时再叠加刹车。
            # 停障静态目标（plan.a_ff 非空）走直接刹车通道：throttle=0，a ≈ -brake_gain*brake
            # （tools/probe_pedal_map.py：throttle=0 时 brake 0.25/0.50 → -1.07/-2.06 m/s²）。
            pm = lg.get("pedal_model") or lg  # 车型踏板映射子块（与通用 PI 参数隔离）
            gain = max(float(pm["throttle_gain_v"]) * v + float(pm["throttle_gain_0"]), 1.0)
            th0 = float(pm["th_hold_slope"]) * v + float(pm["th_hold_0"])
            coast = gain * th0
            if plan["state"] == "STOP" and not plan["hold"] and plan.get("a_ff") is not None:
                if a_cmd >= 0.0:
                    # 停稳位置偏差修正（蠕动靠拢）：走正常油门反解
                    throttle = float(np.clip(th0 + a_cmd / gain, 0.0, lg["throttle_max"]))
                    brake = 0.0
                else:
                    throttle = 0.0
                    brake = float(np.clip(-a_cmd / float(pm["brake_gain"]), 0.0, 1.0))
            else:
                th_des = th0 + a_cmd / gain
                if th_des >= 0.0:
                    throttle = float(np.clip(th_des, 0.0, lg["throttle_max"]))
                    brake = 0.0
                else:
                    throttle = 0.0
                    extra = -a_cmd - coast
                    if extra > lg["deadband"]:
                        brake = float(np.clip(extra / float(pm["brake_gain"]), 0.0, 1.0))
                    else:
                        brake = 0.0
        # FOLLOW 分支低速时禁止用刹车：低档位松油门本身已有较强减速，
        # 叠加刹车会触发锁死式减速。停障/保持分支不受此限制（其指标不含舒适性）。
        pm_cut = (lg.get("pedal_model") or lg).get("low_speed_brake_cutoff", 0.0)
        cut = (not plan["hold"]) and plan["state"] == "FOLLOW" and v < float(pm_cut)
        if cut:
            brake = 0.0
            throttle = max(throttle, 0.10)
        # 目标速度已明确归零但尚未进入保持（如 stop_go 的零速窗或跟随态短路径 v_ref=0）：
        # 直接收油并按车速给比例低刹车，避开低速油门反解地板效应与 v_ref_f 滤波残留油门导致的蠕行/推近。
        scheduled_stop = bool((not plan["hold"]) and (not emg) and plan.get("a_ff") is None
                              and v_ref_raw <= 0.05)
        if scheduled_stop:
            self.integ *= 0.85
            throttle = 0.0
            brake = float(np.clip(0.10 + 0.10 * v, 0.12, 0.55))
            a_cmd = 0.0
        # 片段起始已有车速时，首个非保持控制步直接把油门预置到巡航平衡油门附近，
        # 避免油门从 0 按速率爬升期间车辆因滑行损失 1.5~2 m/s 初速。
        if (not self._thr_init) and (not plan["hold"]) and v > 2.0:
            self._thr_init = True
            if throttle > 0.0:
                self.throttle_cmd = max(self.throttle_cmd,
                                        float(np.clip(th0, 0.0, lg["throttle_max"])))
        # 油门/刹车指令速率限制，避免阶跃造成 jerk 尖峰；收油方向可更快以减小响应滞后
        tr = float(lg.get("throttle_rate_down", lg["throttle_rate"])) if throttle < self.throttle_cmd else float(lg["throttle_rate"])
        if plan.get("curve_fast") and throttle < self.throttle_cmd:
            tr = max(tr, float(lg.get("throttle_rate_down_curve", tr)))
        br = float(lg["brake_rate"])
        if scheduled_stop:
            br = max(br, 0.08)
        if plan.get("curve_fast") and plan.get("a_ff") is None and plan.get("a_min", 0.0) < float(lg.get("a_comfort_min", 0.0)) - 1e-6:
            br = float(lg.get("brake_rate_curve", br))
        if emg:
            # 紧急制动：收油与刹车按紧急速率执行（舒适速率下制动建立需 0.8~1.2 s，
            # 目标以 -6 m/s² 急刹时该延迟直接导致追尾）
            tr = max(tr, float(lg.get("throttle_rate_down_emg", tr)))
            br = max(br, float(lg.get("brake_rate_emg", br)))
        throttle = float(np.clip(throttle, self.throttle_cmd - tr, self.throttle_cmd + tr))
        if cut:
            brake = 0.0  # 低速保护：刹车立即撤销，不做速率缓降
        else:
            brake = float(np.clip(brake, self.brake_cmd - br, self.brake_cmd + br))
        self.throttle_cmd, self.brake_cmd = throttle, brake
        self.steer_raw = float(steer_raw)
        self.delta_raw_deg = float(delta_expected)
        return {
            "steer": steer,
            "steer_raw": float(steer_raw),
            "throttle": throttle,
            "brake": brake,
            "delta_deg": delta_deg,
            "delta_raw_deg": float(delta_expected),
            "wheel_deg_actual": float(ego.get("steer_deg", 0.0)),
            "ld": ld,
            "y_t": float(y_t),
            "kappa_cmd": float(kappa),
            "a_cmd": float(a_cmd),
            "v_err": float(e),
        }
