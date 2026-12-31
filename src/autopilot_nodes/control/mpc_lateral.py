# -*- coding: utf-8 -*-
"""轻量受约束线性 MPC 横向控制器（独立候选，不修改 lateral.LATERAL）。

模型：运动学自行车模型 Frenet 线性化误差模型，状态 x=[e_y, e_psi]（e_y 为自车相对路径横向偏移，
左正；e_psi 为自车航向减路径切线航向，左正），控制量 u 为前轮转角 delta（rad）。
连续方程：e_y_dot = v*e_psi，e_psi_dot = (v/L)*delta - v*kappa_ref。
离散采用零阶保持精确积分：
  A = [[1, v*dt], [0, 1]]，B = [[0.5*v^2*dt^2/L], [v*dt/L]]，E = [[-0.5*v^2*dt^2], [-v*dt]]。
预测时域 H 步，前 n_move 步优化独立 delta，其后保持第 n_move-1 步转角。
约束（均转化为决策变量盒约束，保证 lsq_linear 可解且与 LatBase 输出限幅一致）：
  1. 转角幅值：max_wheel_deg 与 steer_table 反查 steer∈[-1,1] 对应的轮角范围取交集；
  2. 转角变化率：由 steer_rate_per_tick 按步数展开为每一步可达 steer 区间，再反查为轮角上下界；
  3. 横向加速度：硬约束 |delta| <= atan(L*a_lat_max/v^2)（a_lat_max 可选，需高于弯道参考横向加速度否则自身限制过弯），
     以及与速率可达盒有交集时才叠加，无交集时优先保速率约束；另支持可选软权重 w_a_lat 惩罚 a_lat^2。
求解器：scipy.optimize.lsq_linear（method='bvls'）解有界最小二乘 QP。单次求解耗时超过 timeout_ms、
lsq_linear 未收敛或返回非有限值时，回退上一指令对应轮角（经 _finish 限速），并在 diag 记录
fallback/timeout，同时累计 n_fallback / n_timeout。不依赖 casadi/cvxpy。
"""
import math
import time

import numpy as np
from scipy.optimize import lsq_linear

try:
    from .lateral import LatBase, SteerTable
except ImportError:  # 允许按文件路径直接加载
    from lateral import LatBase, SteerTable


class MpcLateral(LatBase):
    name = "mpc"

    DEFAULTS = {
        "horizon": 20,          # 预测时域步数 H
        "n_move": 10,           # 优化独立控制量个数 m（其后保持最后一步）
        "q_e": 20.0,            # 横向误差 e_y 权重（m^-2）
        "q_psi": 4.0,           # 航向误差 e_psi 权重（rad^-2）
        "r": 1.0,               # 前轮转角幅值正则权重（rad^-2）
        "rd": 15.0,             # 相邻步转角变化量正则权重（rad^-2）
        "q_term_scale": 2.0,    # 末端预测步状态权重倍数
        "w_a_lat": 0.0,         # 横向加速度平方软惩罚权重（(m/s^2)^-2，可选），0 表示不启用
        "a_lat_max": 2.5,       # 横向加速度硬上限（m/s^2），<=0 或 None 表示不启用硬上限
        "timeout_ms": 8.0,      # 单次 QP 求解墙钟预算（ms），超时回退上一指令
        "solver_tol": 1e-6,     # lsq_linear 收敛容差
        "max_iter": 50,         # lsq_linear BVLS 最大迭代次数
    }

    def __init__(self, cfg, params=None):
        self.sm = SteerTable(cfg)
        p = dict(self.DEFAULTS)
        p.update(dict(params or {}))
        p.pop("type", None)
        self.p = p
        lk = cfg["control"].get("lookahead", {})
        self._lk = (float(lk.get("l0", 4.0)), float(lk.get("kv", 0.55)),
                    float(lk.get("min", 3.5)), float(lk.get("max", 28.0)))
        # LatBase._finish 先将 delta 限到 ±max_wheel_deg，再映射到 steer；此处给出对应 steer 区间
        self._steer_min_lim = max(-1.0, self.sm.steer_from_wheel(-self.sm.max_wheel_deg))
        self._steer_max_lim = min(1.0, self.sm.steer_from_wheel(self.sm.max_wheel_deg))
        self._steer_tbl = np.asarray(self.sm.steer, float)   # 随轮角升序严格递增
        self._wheel_deg_tbl = np.asarray(self.sm.wheel, float)
        self._wheel_rad_tbl = np.radians(self._wheel_deg_tbl)
        self._model_cache = {}
        self.reset()

    def reset(self):
        super().reset()
        self.n_fallback = 0
        self.n_timeout = 0
        self.last_delta_rad = 0.0
        self._model_cache = {}

    def set_initial_steer(self, steer):
        """按稳态轮角/steer 初始化指令与限幅状态（供定曲率场景稳态起步使用）。"""
        self.steer_cmd = float(steer)
        self.last_delta_rad = float(np.interp(
            self.steer_cmd, self._steer_tbl, self._wheel_rad_tbl))

    def _model(self, v, dt):
        p = self.p
        H = max(1, int(p["horizon"]))
        m = max(1, min(int(p["n_move"]), H))
        key = (round(v, 3), round(dt, 6), H, m)
        if key in self._model_cache:
            return self._model_cache[key]
        L = self.sm.wheelbase
        vv = max(0.5, float(v))
        A = np.array([[1.0, vv * dt], [0.0, 1.0]])
        B = np.array([[0.5 * vv * vv * dt * dt / L], [vv * dt / L]])
        E = np.array([[-0.5 * vv * vv * dt * dt], [-vv * dt]])
        I2 = np.eye(2)
        Ap = [I2]
        for _ in range(H):
            Ap.append(Ap[-1] @ A)
        Phi = np.zeros((2 * H, 2))
        Gu = np.zeros((2 * H, H))
        Dk = np.zeros((2 * H, H))
        for k in range(H):
            r0 = 2 * k
            Phi[r0:r0 + 2, :] = Ap[k + 1]
            for j in range(k + 1):
                Gu[r0:r0 + 2, j:j + 1] = Ap[k - j] @ B
                Dk[r0:r0 + 2, j:j + 1] = Ap[k - j] @ E
        P = np.zeros((H, m))
        for j in range(H):
            P[j, min(j, m - 1)] = 1.0
        Gamma = Gu @ P
        D1 = np.zeros((m, m))
        for j in range(m):
            D1[j, j] = 1.0
            if j > 0:
                D1[j, j - 1] = -1.0
        q_vec = np.tile([float(p["q_e"]), float(p["q_psi"])], H)
        q_vec[-2:] *= float(p["q_term_scale"])
        qs = np.sqrt(q_vec)
        rd = float(p["rd"])
        # 软横向加速度惩罚：a_lat ≈ (v^2/L)*delta，故 w_a_lat*a_lat^2 对应 delta 的平方权重增量
        r_eff = max(0.0, float(p["r"])) + max(0.0, float(p["w_a_lat"])) * (vv * vv / L) ** 2
        A_ls = np.ascontiguousarray(np.vstack([
            qs[:, None] * Gamma,
            math.sqrt(r_eff) * P,
            math.sqrt(max(0.0, rd)) * D1,
        ]))
        n_x = 2 * H
        b_ls = np.zeros(A_ls.shape[0])
        mdl = {
            "H": H, "m": m, "Phi": Phi, "Dk": Dk, "qs": qs,
            "A_ls": A_ls, "b_ls": b_ls, "n_x": n_x,
            "rd_b0": math.sqrt(max(0.0, rd)),
            "lb": np.zeros(m), "ub": np.zeros(m),
        }
        self._model_cache[key] = mdl
        return mdl

    def _ref(self, obs, v, dt, H):
        p_l0, p_kv, p_min, p_max = self._lk
        ld = float(np.clip(p_l0 + p_kv * v, p_min, p_max))
        pf = obs.get("path_frame")
        if callable(pf):
            xf0, yl0, yaw0, _ = pf(0.0)
            yaw0 = math.atan2(math.sin(float(yaw0)), math.cos(float(yaw0)))
            e_y = float(xf0) * math.sin(yaw0) - float(yl0) * math.cos(yaw0)
            e_psi = -yaw0
            kaps = [float(pf(v * (k + 0.5) * dt)[3]) for k in range(H)]
            _, y_t, _, _ = pf(ld)
            return e_y, e_psi, np.asarray(kaps, float), ld, float(y_t)
        if "e_path" in obs and "psi_path" in obs:
            e_y = float(obs["e_path"])
            psi_p = float(obs["psi_path"])
            e_psi = -psi_p
            kap0 = float(obs.get("kappa_path", obs.get("kappa_ref", 0.0)))
            if "ycoef" in obs:
                c2, c1, _ = (float(c) for c in obs["ycoef"])
                if abs(c2) > 1e-7:
                    kaps = [2.0 * c2 / (1.0 + (2.0 * c2 * (v * (k + 0.5) * dt) + c1) ** 2) ** 1.5
                            for k in range(H)]
                else:
                    kaps = [kap0] * H
            else:
                kaps = [kap0] * H
            y_t = -e_y + math.tan(psi_p) * ld + 0.5 * kap0 * ld * ld
            return e_y, e_psi, np.asarray(kaps, float), ld, float(y_t)
        c2, c1, c0 = (float(c) for c in obs["ycoef"])
        e_y = -c0
        e_psi = -math.atan(c1)
        if abs(c2) > 1e-7:
            kaps = [2.0 * c2 / (1.0 + (2.0 * c2 * (v * (k + 0.5) * dt) + c1) ** 2) ** 1.5
                    for k in range(H)]
        else:
            kaps = [float(obs.get("kappa_ref", 0.0))] * H
        y_t = c2 * ld * ld + c1 * ld + c0
        return e_y, e_psi, np.asarray(kaps, float), ld, float(y_t)

    def _bounds(self, mdl, v, dt, obs):
        p = self.p
        r_tick = self.sm.steer_rate * max(dt / 0.05, 0.1)
        lb = mdl["lb"]
        ub = mdl["ub"]
        for j in range(lb.shape[0]):
            s_lo = max(self._steer_min_lim, self.steer_cmd - (j + 1) * r_tick, -1.0)
            s_hi = min(self._steer_max_lim, self.steer_cmd + (j + 1) * r_tick, 1.0)
            lb_r = float(np.interp(s_lo, self._steer_tbl, self._wheel_rad_tbl))
            ub_r = float(np.interp(s_hi, self._steer_tbl, self._wheel_rad_tbl))
            cap = p.get("a_lat_max")
            cap = float(cap) if cap else 0.0
            if obs.get("a_lat_cap"):
                cap = min(cap, float(obs["a_lat_cap"])) if cap > 0 else float(obs["a_lat_cap"])
            if cap > 0.0:
                d_lat = math.atan(self.sm.wheelbase * cap / max(v, 1.0) ** 2)
                if ub_r > -d_lat and lb_r < d_lat:
                    lb_r = max(lb_r, -d_lat)
                    ub_r = min(ub_r, d_lat)
            lb[j] = lb_r
            ub[j] = max(ub_r, lb_r + 1e-7)
        return lb, ub

    def step(self, obs, ego, dt):
        v = max(0.0, float(ego["v"]))
        dt = float(dt)
        p = self.p
        H = max(1, int(p["horizon"]))
        e_y, e_psi, kaps, ld, y_t = self._ref(obs, v, dt, H)
        mdl = self._model(max(v, 0.5), dt)
        Phi, Dk = mdl["Phi"], mdl["Dk"]
        x_free = Phi @ np.array([e_y, e_psi], float) + Dk @ kaps
        b_ls = mdl["b_ls"]
        n_x = mdl["n_x"]
        b_ls[:n_x] = -mdl["qs"] * x_free
        b_ls[n_x:n_x + H] = 0.0
        b_ls[n_x + H] = mdl["rd_b0"] * self.last_delta_rad
        b_ls[n_x + H + 1:] = 0.0
        lb, ub = self._bounds(mdl, v, dt, obs)

        timeout_ms = float(p["timeout_ms"])
        t0 = time.perf_counter()
        ok = False
        is_timeout = False
        fail_reason = ""
        d_seq = None
        try:
            res = lsq_linear(mdl["A_ls"], b_ls, bounds=(lb, ub), method="bvls",
                             tol=float(p["solver_tol"]), max_iter=int(p["max_iter"]))
            solve_ms = (time.perf_counter() - t0) * 1e3
            if solve_ms > timeout_ms:
                is_timeout = True
                fail_reason = "timeout"
            elif not res.success:
                fail_reason = "lsq_status_%s" % res.status
            elif res.x is None or not np.all(np.isfinite(res.x)):
                fail_reason = "non_finite"
            else:
                d_seq = res.x
                ok = True
        except Exception as exc:  # 求解器异常显式回退并记录
            solve_ms = (time.perf_counter() - t0) * 1e3
            fail_reason = "exception:%s" % type(exc).__name__

        fallback = not ok
        if fallback:
            self.n_fallback += 1
            if is_timeout:
                self.n_timeout += 1
            d0 = self.last_delta_rad
        else:
            d0 = float(d_seq[0])
            self.last_delta_rad = d0

        out = self._finish(math.degrees(d0))
        # 由最终输出的 steer 反查实际轮角并计算对应 kappa_cmd（与限幅后一致）
        wheel_deg_out = float(np.interp(out["steer"], self._steer_tbl, self._wheel_deg_tbl))
        kappa_cmd = math.tan(math.radians(wheel_deg_out)) / self.sm.wheelbase
        self.diag = {
            "ld": ld,
            "y_t": float(y_t),
            "kappa_cmd": float(kappa_cmd),
            "e_y": float(e_y),
            "e_psi": float(e_psi),
            "delta_req_deg": float(math.degrees(d0)),
            "solve_ms": float(solve_ms),
            "fallback": bool(fallback),
            "timeout": bool(is_timeout),
            "fail_reason": fail_reason,
            "n_fallback": int(self.n_fallback),
            "n_timeout": int(self.n_timeout),
        }
        return out


def make_mpc(cfg, params=None):
    """独立工厂函数；params 可含 type='mpc' 及 MpcLateral.DEFAULTS 中的权重参数。"""
    return MpcLateral(cfg, params)
