# -*- coding: utf-8 -*-
"""一阶段规划层：LANE_KEEP / FOLLOW / STOP 三状态机与纵向三支律、横向参考路径。


- 横向参考：yref(x) = c2 x^2 + c1 x + c0（车体系，车道中心线拟合）；lateral_L>0 时
  y_plan = yref(x) - yref(0) * exp(-x/L)，闭环默认 L=0，直接跟踪 yref。
- 纵向 LANE_KEEP：v_ref = min(v_set, 弯道限速)；弯道限速 v_lim = sqrt(a_lat_max/|kappa|)，
  并按 v_allow = sqrt(v_lim^2 + 2 a_dec d) 做弯前减速规划。
- 纵向 FOLLOW：v_ref = v_lead + kp_gap (gap - (s0 + T v))，限幅 [0, v_set]。
- 纵向 STOP ：M4，v_ref = sqrt(2 a_stop max(gap - final_gap, 0))，停稳保持，
  目标移除并保持满 hold_time 后延迟 restart_delay 起步。
"""
import math

import numpy as np


class Planner:
    def __init__(self, cfg):
        self.pc = cfg["plan"]
        self.ctrl = cfg["control"]["long"]
        self.state = "LANE_KEEP"
        self.seen = 0
        self.lost = 0
        self.seen_t = 0.0
        self.lost_t = 0.0
        self.hold_t = 0.0
        self.absent_t = 0.0
        self.v_set = 0.0
        self.follow_hold_v = None
        self.transitions = []
        self.prev_lead_v = None
        self.lead_v_f = None
        self.lead_acc_f = 0.0
        self._emg_frame = None
        self._emg_cnt = 0
        self._lc_reset()

    def _lc_reset(self):
        self.lc = {
            "phase": "NONE", "dir": 0, "trigger_t": None, "t_prep": 0.0,
            "s_start": None, "s_abort": None, "w": 0.0, "w_abort": 0.0, "result": None,
        }

    def reset(self, v_set):
        self.state = "LANE_KEEP"
        self.seen = 0
        self.lost = 0
        self.seen_t = 0.0
        self.lost_t = 0.0
        self.hold_t = 0.0
        self.absent_t = 0.0
        self.v_set = float(v_set)
        self.follow_hold_v = None
        self.transitions = []
        self.prev_lead_v = None
        self.lead_v_f = None
        self.lead_acc_f = 0.0
        self._emg_frame = None
        self._emg_cnt = 0
        self._lc_reset()

    def set_v_set(self, v_set):
        """速度跟随工况：运行时更新巡航设定速度（m/s）。"""
        self.v_set = float(v_set)

    def request_lane_change(self, direction, trigger_t=2.0):
        """请求触发式变道：direction=+1 向左、-1 向右；trigger_t 为触发时刻（s）。"""
        self.lc.update({"dir": int(direction), "trigger_t": float(trigger_t)})

    def _lc_len(self, v):
        c = self.pc["lane_change"]
        return float(np.clip(c["lc_dist_base"] * max(v, 1.0), c["lc_dist_min"], c["lc_dist_max"]))

    def _adj_safety(self, adj, v):
        c = self.pc["lane_change"]
        front = None if adj is None else adj.get("front")
        rear = None if adj is None else adj.get("rear")
        if front is not None:
            gap, rel = float(front["gap"]), v - float(front["v"])
            if gap < c["safe_front_gap"] or (rel > 0.0 and gap / max(rel, 0.1) < c["safe_time_gap"]):
                return False
        if rear is not None:
            gap, rel = float(rear["gap"]), float(rear["v"]) - v
            if gap < c["safe_rear_gap"] or (rel > 0.0 and gap / max(rel, 0.1) < c["safe_time_gap"]):
                return False
        return True

    def _adj_abort(self, adj, v):
        c = self.pc["lane_change"]
        for key in ("front", "rear"):
            tgt = None if adj is None else adj.get(key)
            if tgt is None:
                continue
            gap = float(tgt["gap"])
            rel = (v - float(tgt["v"])) if key == "front" else (float(tgt["v"]) - v)
            if gap < c["execute_abort_gap"]:
                return True
            if rel > 0.0 and gap / max(rel, 0.1) < c["execute_abort_ttc"]:
                return True
        return False

    def _lc_update(self, obs, v, dt, t):
        lc = self.lc
        if lc["trigger_t"] is None:
            return
        adj = obs.get("adj")
        if lc["phase"] == "NONE" and t is not None and t >= lc["trigger_t"]:
            lc["phase"] = "PREPARE"
            lc["t_prep"] = 0.0
            lc["result"] = None
        if lc["phase"] == "PREPARE":
            lc["t_prep"] += dt
            if self._adj_safety(adj, v):
                lc["phase"] = "EXECUTE"
                lc["w"] = 0.0
                lc["s_start"] = float(obs["s_e"])
            elif lc["t_prep"] >= self.pc["lane_change"]["prepare_max_s"]:
                lc["phase"] = "DONE"
                lc["result"] = "rejected"
                lc["w"] = 0.0
        elif lc["phase"] == "EXECUTE":
            L = self._lc_len(v)
            p = float(np.clip((float(obs["s_e"]) - lc["s_start"]) / max(L, 1.0), 0.0, 1.0))
            lc["w"] = p * p * p * (10.0 + p * (-15.0 + 6.0 * p))
            if self._adj_abort(adj, v):
                lc["phase"] = "ABORT"
                lc["s_abort"] = float(obs["s_e"])
                lc["w_abort"] = lc["w"]
            elif p >= 1.0:
                lc["phase"] = "DONE"
                lc["result"] = "completed"
                lc["w"] = 1.0
        elif lc["phase"] == "ABORT":
            c = self.pc["lane_change"]
            L = self._lc_len(v) * float(c.get("abort_dist_factor", 1.0))
            p = float(np.clip((float(obs["s_e"]) - lc["s_abort"]) / max(L, 1.0), 0.0, 1.0))
            lc["w"] = lc["w_abort"] * (1.0 - p * p * (3.0 - 2.0 * p))
            if p >= 1.0:
                lc["phase"] = "DONE"
                lc["result"] = "aborted"
                lc["w"] = 0.0

    # ---------------- 工具 ----------------
    def _curve_limit(self, obs):
        c = self.pc["curve"]
        kd = np.asarray(obs.get("kappa_d", []), float)
        kv = np.asarray(obs.get("kappa", []), float)
        if kv.size == 0:
            return float("inf"), 0.0
        ak = np.abs(kv)
        vlim = np.sqrt(c["a_lat_max"] / np.maximum(ak, 1e-4))
        vallow = np.sqrt(vlim * vlim + 2.0 * c["a_dec"] * np.maximum(kd, 0.0))
        return float(np.min(vallow)), float(np.max(ak))

    def _ycoef(self, obs):
        c2, c1, c0 = obs["ycoef"]
        L = float(self.pc.get("lateral_L", 0.0))
        if L > 0.0:
            return c2, c1, c0 - c0  # 保留接口位，闭环默认 L=0
        return c2, c1, c0

    def _select_target(self, obs):
        """同车道最近目标：返回 (kind, dict) 或 (None, None)。kind ∈ {'lead','obstacle'}"""
        f = self.pc["follow"]
        s = self.pc["stop"]
        best = None
        for kind, key, rng in (("obstacle", "obstacle", s["detect_range"]),
                               ("lead", "lead", f["max_gap"])):
            t = obs.get(key)
            if t is None:
                continue
            if abs(t["y"]) > f["corridor_y"]:
                continue
            if t["gap"] < -1.0 or t["gap"] > rng:
                continue
            if best is None or t["gap"] < best[1]["gap"]:
                best = (kind, t)
        if best is None:
            return None, None
        # 目标类型按速度判定：静止归 STOP，运动归 FOLLOW
        t = best[1]
        if t["v"] < self.pc["stop"]["static_speed"]:
            return "static", t
        return "moving", t

    # ---------------- 主步进 ----------------
    def step(self, obs, ego, dt, t=None):
        f = self.pc["follow"]
        s = self.pc["stop"]
        v = max(0.0, float(ego["v"]))
        self._lc_update(obs, v, dt, t)
        kind, tgt = self._select_target(obs)
        gap = float(tgt["gap"]) if tgt is not None else None
        lead_v = float(tgt["v"]) if tgt is not None else None
        # 舒适路速度：感知模式取低带宽估计 v_s；GT 旁路无该字段，等于精确速度
        lead_v_s = float(tgt.get("v_s", tgt["v"])) if tgt is not None else None
        # 前车速度分两路使用：
        # 舒适路（lead_v_f）：低带宽估计再做 tau=0.6 s 一阶平滑，用于 FOLLOW 速度参考与状态判定，
        #   抑制测距噪声经 kp_gap 放大为速度/间距振荡（单目测距 5 Hz、σ_x≈0.3~0.5 m 时逐帧速度
        #   噪声约 1~2 m/s）；
        # 安全路（lead_v、tgt["a"]）：目标 KF 的原始估计，用于紧急制动判据，不加额外滞后。
        # 原实现只有平滑后的单一通道，急刹时速度估计滞后 0.6 s 以上，必然追尾。
        is_perc = bool(obs.get("perc", False))
        if kind == "moving" and lead_v is not None:
            if is_perc:
                if self.lead_v_f is None:
                    self.lead_v_f = float(lead_v_s)
                else:
                    alpha_v = min(1.0, dt / 0.6)
                    self.lead_v_f += alpha_v * (float(lead_v_s) - self.lead_v_f)
                self.lead_acc_f = float(tgt.get("a", 0.0)) if tgt is not None else 0.0
            else:
                self.lead_v_f = float(lead_v)
                if self.prev_lead_v is None:
                    raw_acc = 0.0
                else:
                    raw_acc = float(np.clip((self.lead_v_f - self.prev_lead_v) / max(dt, 1e-6), -12.0, 12.0))
                alpha = min(1.0, dt / 0.25)
                self.lead_acc_f += alpha * (raw_acc - self.lead_acc_f)
            self.prev_lead_v = float(self.lead_v_f)
        else:
            self.prev_lead_v = None
            self.lead_v_f = None
            self.lead_acc_f = 0.0

        # 确认/丢失计数（按时间，与 GT 逐帧 0.05 s 基线一致：confirm 2 帧=0.1 s、lost 10 帧=0.5 s）
        if tgt is None:
            self.lost += 1
            self.seen = 0
            self.seen_t = 0.0
            self.lost_t += dt
            self.absent_t += dt
        else:
            self.seen += 1
            self.lost = 0
            self.lost_t = 0.0
            self.seen_t += dt
            self.absent_t = 0.0
        confirm_t = float(f["confirm_frames"]) * 0.05
        lost_t_max = float(f["lost_frames"]) * 0.05

        old_state = self.state
        if self.state == "LANE_KEEP":
            if tgt is not None and self.seen_t >= confirm_t - 1e-6:
                self.state = "STOP" if kind == "static" else "FOLLOW"
                self.hold_t = 0.0
                self.follow_hold_v = None
        elif self.state == "FOLLOW":
            if self.lost_t >= lost_t_max - 1e-6:
                self.state = "LANE_KEEP"
            elif tgt is not None and kind == "static":
                self.state = "STOP"
                self.hold_t = 0.0
            elif (tgt is not None and kind == "moving" and lead_v < s.get("trigger_speed", 2.0)
                  and gap is not None and gap < 25.0):
                # 前车进入低速终段（且已接近）：交由 STOP 分支以 M4 律完成停车，避免低速档位突变；
                # 远距低速估计错误（如测距偏差导致远距速度偏低）不应触发 STOP
                self.state = "STOP"
                self.hold_t = 0.0
        elif self.state == "STOP":
            # 目标重新运动、速度超过门限且间距打开 -> 恢复 FOLLOW
            trig_v = s.get("trigger_speed", 2.0)
            if (tgt is not None and kind == "moving" and lead_v >= trig_v
                    and gap > s["final_gap"] + s["restart_gap_open"]):
                self.state = "FOLLOW"
                self.hold_t = 0.0
            elif tgt is not None and kind == "moving":
                # 目标在动但速度低/距离尚近：留在 STOP，以目标速度为上限缓慢跟随
                pass
            elif tgt is None:
                # 目标移除：保持满 hold_time 且缺失满 restart_delay 后起步
                if v < s["hold_speed"]:
                    pass
                if self.hold_t >= s["hold_time"] and self.absent_t >= s["restart_delay"]:
                    self.state = "LANE_KEEP"
                    self.hold_t = 0.0
        if self.state != old_state:
            self.transitions.append({"t": None, "from": old_state, "to": self.state})

        # 停稳保持计时
        holding = False
        if self.state == "STOP" and tgt is not None:
            s_rem0 = gap - s["final_gap"]
            if v < s["hold_speed"] and s_rem0 <= s["hold_margin"]:
                self.hold_t += dt
                holding = True
            else:
                self.hold_t = 0.0
        elif self.state == "STOP" and tgt is None:
            if v < s["hold_speed"]:
                self.hold_t += dt
                holding = True

        # 纵向参考速度
        v_ref = self.v_set
        gap_des = None
        s_rem = None
        a_ff = None
        if self.state == "FOLLOW" and tgt is not None:
            gap_des = f["s0"] + f["T"] * v
            lv = float(self.lead_v_f) if self.lead_v_f is not None else float(lead_v)
            v_ref = lv + f["kp_gap"] * (gap - gap_des)
            v_ref = float(np.clip(v_ref, 0.0, self.v_set))
            self.follow_hold_v = float(v_ref)
        elif self.state == "FOLLOW" and tgt is None:
            # 目标短时丢失（遮挡/漏检）：保持丢失前参考速度，不直接加速到 v_set
            v_ref = min(self.v_set, float(self.follow_hold_v) if self.follow_hold_v is not None else v)
        elif self.state == "STOP":
            if tgt is not None:
                s_rem = gap - s["final_gap"]
                # 执行延迟补偿：有效制动距离扣除反应距离 v * lag_t
                s_eff = max(s_rem - v * float(s.get("lag_t", 0.0)), 0.0)
                if holding or s_rem <= 0.0:
                    v_ref = 0.0
                else:
                    v_ref = math.sqrt(max(2.0 * s["a_stop"] * s_eff, 0.0))
                if kind == "moving":
                    # 前车在动但距离近：限速为前车速度（用低带宽估计，避免测速噪声直接进入参考速度）
                    v_ref = min(v_ref, max(float(lead_v_s if lead_v_s is not None else lead_v), 0.0))
                if kind == "static" and not holding:
                    # M4 加速度前馈：刚好在 final_gap 停住所需要的减速度
                    a_ff = -(v * v) / (2.0 * max(s_eff, 0.05))
                    a_ff = float(np.clip(a_ff, float(self.ctrl["a_min"]), 0.0))
                # 停障律在远处会给出高于巡航设定速度的参考值，参考速度不超过 v_set
                v_ref = min(v_ref, self.v_set)
            else:
                v_ref = 0.0
                if v > 0.05:
                    a_ff = -2.0

        # 加速度指令下限：常规跟踪用舒适下限；停障/紧急让行用全制动力
        a_min_out = float(self.ctrl.get("a_comfort_min", self.ctrl["a_min"]))
        emg_out = False
        if self.state == "STOP":
            a_min_out = float(self.ctrl["a_min"])
            if a_ff is not None and a_ff < float(self.ctrl.get("a_comfort_min", self.ctrl["a_min"])):
                # 所需减速度已超出舒适下限：按紧急响应速率施加，不能受舒适变化率限制
                emg_out = True
        elif self.state == "FOLLOW" and tgt is not None:
            lv_e = float(self.lead_v_f) if self.lead_v_f is not None else float(lead_v)
            closing = max(0.0, v - lv_e)
            a_req = closing * closing / (2.0 * max(gap - f["s0"], 0.5))
            if is_perc:
                # 感知模式：安全路用 KF 原始速度与加速度，不经舒适路平滑。
                # 目标减速时按"以当前减速度减速到停止"预测其停车距离，自车须能在剩余距离内停住。
                # 目标速度/加速度估计噪声大（30 m 外速度 ±2 m/s、加速度 ±2 m/s²），
                # 单帧判据会误触发，故分两级确认：
                #   1) 目标单帧减速度 <= emg_a_strong，或所需减速度 >= emg_need_imm：立即生效；
                #   2) 目标减速度 <= emg_a_soft 且所需减速度超过舒适下限的 90%：需连续两次感知更新确认。
                closing_s = max(0.0, v - float(lead_v))
                a_req_s = closing_s * closing_s / (2.0 * max(gap - f["s0"], 0.5))
                a_t = float(tgt.get("a", 0.0))
                a_soft = float(f.get("emg_a_soft", -2.5))
                a_strong = float(f.get("emg_a_strong", -4.0))
                need_imm = float(f.get("emg_need_imm", 2.8))
                fr = int(obs.get("perc_frame", -1))
                if fr != self._emg_frame:
                    self._emg_frame = fr
                    self._emg_cnt = self._emg_cnt + 1 if a_t <= a_soft else 0
                a_req_stop = 0.0
                if a_t <= a_soft and closing_s > 1.0:
                    s_avail = max(gap - f["s0"] + float(lead_v) ** 2 / (2.0 * abs(a_t)), 0.5)
                    a_req_stop = v * v / (2.0 * s_avail)
                a_need = max(a_req_s, a_req_stop)
                if a_need > 0.9 * abs(a_min_out) and (
                        a_need >= need_imm or a_t <= a_strong or self._emg_cnt >= 2):
                    a_min_out = float(self.ctrl["a_min"])
                    # 紧急分支直接给加速度前馈：参考速度经控制器低通会滞后，不能只靠 v_ref 下降
                    a_ff = -float(np.clip(a_need, 0.0, abs(a_min_out)))
                    v_ref = max(0.0, v + a_ff * 0.6)
                    emg_out = True
            else:
                emg = (a_req > 0.8 * abs(a_min_out)) or (self.lead_acc_f < -3.0 and closing > 0.5)
                if emg:
                    a_min_out = float(self.ctrl["a_min"])
                    emg_out = True

        v_curve, kappa_max = self._curve_limit(obs)
        curve_active = bool(v_curve < 1e3 and (v_ref - v_curve) > 0.2)
        curve_fast = bool(curve_active and obs.get("curve_fast", False))
        if curve_fast:
            # 视觉弯前预瞄短于地图时（obs.curve_fast），允许略高于舒适下限的制动
            a_min_out = min(a_min_out, float(self.ctrl.get("a_min_curve", a_min_out)))
        v_ref = min(v_ref, v_curve)

        c2, c1, c0 = self._ycoef(obs)
        w_lc = float(self.lc["w"])
        if w_lc > 0.0 and obs.get("ycoef_target") is not None:
            t2, t1, t0 = obs["ycoef_target"]
            c2 = (1.0 - w_lc) * c2 + w_lc * float(t2)
            c1 = (1.0 - w_lc) * c1 + w_lc * float(t1)
            c0 = (1.0 - w_lc) * c0 + w_lc * float(t0)
        hold_keep = (self.state == "LANE_KEEP" and self.v_set <= 0.1 and v < 0.35)
        return {
            "state": self.state,
            "v_ref": float(max(0.0, v_ref)),
            "v_set": float(self.v_set),
            "v_curve": float(min(v_curve, 1e3)),
            "curve_active": curve_active,
            "curve_fast": curve_fast,
            "kappa_max": kappa_max,
            "ycoef": (float(c2), float(c1), float(c0)),
            "perc": bool(obs.get("perc", False)),
            "path_pts": (obs.get("path_pts") if w_lc <= 1e-6 else None),
            "lc_phase": self.lc["phase"],
            "lc_w": w_lc,
            "lc_result": self.lc["result"],
            "lc_dir": int(self.lc["dir"]),
            "target": None if tgt is None else {
                "kind": kind, "gap": gap, "v": lead_v, "y": float(tgt["y"])
            },
            "gap": gap,
            "gap_des": gap_des,
            "s_rem": s_rem,
            "a_ff": a_ff,
            "a_min": a_min_out,
            "emg": bool(emg_out),
            "hold": bool(holding or hold_keep),
            "hold_t": float(self.hold_t),
            "lead_frames": int(self.seen),
            "absent_t": float(self.absent_t),
        }
