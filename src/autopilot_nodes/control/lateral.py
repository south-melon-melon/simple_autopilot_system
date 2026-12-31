# -*- coding: utf-8 -*-
"""横向控制器：Pure Pursuit、Stanley、LQR（路径误差状态反馈）、FF+PID（曲率前馈+偏差 PID）。

横向控制器实现（SteerTable、
LatBase、四个控制器与 make_lateral）。纵向控制器未复制：controller.py 自带速度 PI 纵向律。
改动：scipy 改为在 LQR 求增益时导入，未使用 LQR 时不需要 scipy；去掉对 v_common 的 import。
"""
import math

import numpy as np


class SteerTable:
    def __init__(self, cfg):
        tbl = np.asarray(cfg["control"]["steer_table"], float)
        order = np.argsort(tbl[:, 1])
        self.wheel = tbl[order, 1]
        self.steer = tbl[order, 0]
        self.wheelbase = float(cfg["control"]["wheelbase"])
        self.max_wheel_deg = float(cfg["control"]["max_wheel_deg"])
        self.steer_rate = float(cfg["control"]["steer_rate_per_tick"])

    def steer_from_wheel(self, delta_deg):
        ang = float(np.clip(delta_deg, float(self.wheel[0]), float(self.wheel[-1])))
        return float(np.interp(ang, self.wheel, self.steer))


class LatBase:
    name = "base"

    def __init__(self, cfg, params=None):
        self.sm = SteerTable(cfg)
        self.p = dict(params or {})
        self.reset()

    def reset(self):
        self.steer_cmd = 0.0
        self.delta_deg = 0.0
        self.diag = {}

    def _finish(self, delta_deg):
        delta_deg = float(np.clip(delta_deg, -self.sm.max_wheel_deg, self.sm.max_wheel_deg))
        raw = self.sm.steer_from_wheel(delta_deg)
        r = self.sm.steer_rate
        steer = float(np.clip(raw, self.steer_cmd - r, self.steer_cmd + r))
        self.steer_cmd = steer
        self.delta_deg = delta_deg
        return {"steer": steer, "delta_deg": delta_deg, "diag": self.diag}


class PurePursuit(LatBase):
    name = "pp"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        d = cfg["control"]["lookahead"]
        self.p = {"l0": d["l0"], "kv": d["kv"], "ld_min": d["min"], "ld_max": d["max"]}
        self.p.update(params or {})

    def step(self, obs, ego, dt):
        v = max(0.0, float(ego["v"]))
        p = self.p
        ld = float(np.clip(p["l0"] + p["kv"] * v, p["ld_min"], p["ld_max"]))
        if "path_frame" in obs:
            # 直接取路径上 s+ld 处的真实点（车体系前向 xf、左向 yl），避免长距离泰勒展开误差
            xf, yl, yaw_rel, kap_pt = obs["path_frame"](ld)
            y_t = yl
            d2 = xf * xf + yl * yl
            kappa = 2.0 * yl / max(d2, 1e-6)
        elif "e_path" in obs and "psi_path" in obs:
            # 局部路径状态外推：路径在车体系 y(0)=-e，斜率 tan(psi_p)，曲率 kappa
            e = float(obs["e_path"])
            psi_p = float(obs["psi_path"])
            kap = float(obs.get("kappa_path", 0.0))
            y_t = -e + math.tan(psi_p) * ld + 0.5 * kap * ld * ld
            kappa = 2.0 * y_t / (ld * ld + y_t * y_t + 1e-6)
        else:
            c2, c1, c0 = obs["ycoef"]
            y_t = c2 * ld * ld + c1 * ld + c0
            kappa = 2.0 * y_t / (ld * ld + y_t * y_t + 1e-6)
        cap = obs.get("a_lat_cap", p.get("a_lat_max"))
        if cap:
            kmax = float(cap) / (max(v, 0.5) ** 2)
            kappa = float(np.clip(kappa, -kmax, kmax))
        delta = math.degrees(math.atan(self.sm.wheelbase * kappa))
        self.diag = {"ld": ld, "y_t": float(y_t), "kappa_cmd": float(kappa)}
        return self._finish(delta)


class Stanley(LatBase):
    name = "stanley"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.p = {"k": 2.0, "k_soft": 1.0, "k_psi": 1.0, "ff": 1.0, "front_axle": None}
        self.p.update(params or {})

    def step(self, obs, ego, dt):
        v = max(0.0, float(ego["v"]))
        p = self.p
        L = self.sm.wheelbase
        xf = float(p["front_axle"]) if p.get("front_axle") is not None else 0.5 * L
        if "path_frame" in obs:
            xf_pt, yl, yaw_rel, kap_pt = obs["path_frame"](xf)
            y_f = yl
            psi_e = yaw_rel
        elif "e_path" in obs and "psi_path" in obs:
            e = float(obs["e_path"])
            psi_e = float(obs["psi_path"])
            kap = float(obs.get("kappa_path", 0.0))
            y_f = -e + math.tan(psi_e) * xf + 0.5 * kap * xf * xf
        else:
            c2, c1, c0 = obs["ycoef"]
            y_f = c2 * xf * xf + c1 * xf + c0
            psi_e = math.atan(c1)  # 路径切线相对车头（左正）
        delta = p["k_psi"] * psi_e + math.atan(p["k"] * y_f / (max(v, 0.5) + float(p["k_soft"])))
        delta += float(p["ff"]) * math.atan(L * float(obs.get("kappa_ref", 0.0)))
        self.diag = {"y_f": float(y_f), "psi_e": float(psi_e)}
        return self._finish(math.degrees(delta))


class LQR(LatBase):
    name = "lqr"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.p = {"q_e": 2.0, "q_psi": 2.0, "q_r": 0.2, "r": 1.0, "tau_yaw": 0.18,
                  "ff": 1.0, "use_preview": False}
        self.p.update(params or {})
        self._k_cache = {}

    def reset(self):
        super().reset()
        self._k_cache = {}

    def _gain(self, v):
        from scipy.linalg import solve_continuous_are
        key = round(v, 1)
        if key in self._k_cache:
            return self._k_cache[key]
        p = self.p
        L = self.sm.wheelbase
        tau = float(p["tau_yaw"])
        vv = max(v, 0.5)
        A = np.array([[0.0, vv, 0.0],
                      [0.0, 0.0, 1.0],
                      [0.0, 0.0, -1.0 / tau]])
        B = np.array([[0.0], [0.0], [vv / (L * tau)]])
        Q = np.diag([float(p["q_e"]), float(p["q_psi"]), float(p["q_r"])])
        R = np.array([[float(p["r"])]])
        try:
            P = solve_continuous_are(A, B, Q, R)
            K = (np.linalg.inv(R) @ B.T @ P).ravel()
        except Exception:
            K = np.array([0.08, 0.25, 0.02])
        self._k_cache[key] = K
        return K

    def step(self, obs, ego, dt):
        v = max(0.0, float(ego["v"]))
        p = self.p
        if "e_path" in obs:
            e = float(obs["e_path"])
        else:
            c2, c1, c0 = obs["ycoef"]
            e = -c0  # 车道中心在车体系 y=c0；自车在车道左 e>0
        if "psi_path" in obs:
            psi_e = -float(obs["psi_path"])  # 车头相对路径（左正）
        else:
            c2, c1, c0 = obs["ycoef"]
            psi_e = -math.atan(c1)  # 车头相对路径（左正）
        kap = float(obs.get("kappa_path", 0.0))
        r_e = float(ego.get("yaw_rate", 0.0)) - v * kap
        K = self._gain(max(v, 0.5))
        x = np.array([e, psi_e, r_e])
        kff = float(obs.get("kappa_ref", 0.0)) if p.get("use_preview") else kap
        delta = -float(K @ x) + float(p["ff"]) * math.atan(self.sm.wheelbase * kff)
        self.diag = {"k1": float(K[0]), "k2": float(K[1]), "k3": float(K[2]), "e": float(e)}
        return self._finish(math.degrees(delta))


class FFPID(LatBase):
    name = "ffpid"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        self.p = {"kp": 0.045, "kd": 0.018, "ki": 0.004, "ff": 1.0, "i_clamp": 0.05, "k_ff_atan": False}
        self.p.update(params or {})

    def reset(self):
        super().reset()
        self.integ = 0.0

    def step(self, obs, ego, dt):
        v = max(0.0, float(ego["v"]))
        p = self.p
        if "e_path" in obs:
            e = float(obs["e_path"])
        else:
            c2, c1, c0 = obs["ycoef"]
            e = -c0
        if "psi_path" in obs:
            psi_e = -float(obs["psi_path"])
        else:
            c2, c1, c0 = obs["ycoef"]
            psi_e = -math.atan(c1)
        e_dot = v * math.sin(psi_e)
        self.integ = float(np.clip(self.integ + e * dt, -float(p["i_clamp"]), float(p["i_clamp"])))
        kappa_fb = -(float(p["kp"]) * e + float(p["kd"]) * e_dot + float(p["ki"]) * self.integ)
        kappa_cmd = float(p["ff"]) * float(obs.get("kappa_ref", 0.0)) + kappa_fb
        delta = math.atan(self.sm.wheelbase * kappa_cmd)
        self.diag = {"e": float(e), "kappa_fb": float(kappa_fb), "kappa_cmd": float(kappa_cmd)}
        return self._finish(math.degrees(delta))


class FFPP(LatBase):
    """带不足转向补偿的纯跟踪（PP 几何前瞻 + 曲率前馈式不足转向补偿）。

    前轮曲率经验关系为 atan(L*k) + K_us*v^2*k ≈ delta_front（K_us≈0.0037 rad/(m/s²)），
    纯 PP 在 R62 高速弯因约 11% 不足转向持续外漂 0.5 m 后再集中修正，导致横向加速度超 2.0 m/s²。
    本控制器保持 PP 前瞻几何跟踪不变，仅在中高速段（u_v0 到 u_v1 线性渐入）叠加
    u_deg·v²·κ_u 的前轮角前馈补偿（u_deg 单位 deg/(m/s²)）；u_v0 以下与纯 PP 完全一致。
    """
    name = "ffpp"

    def __init__(self, cfg, params=None):
        super().__init__(cfg, params)
        d = cfg["control"]["lookahead"]
        self.p = {
            "l0": d["l0"], "kv": d["kv"],
            "ld_min": d["min"], "ld_max": d["max"],
            "u_deg": 0.20,        # 不足转向补偿系数 deg/(m/s^2)
            "u_v0": 6.0,          # m/s，补偿介入起始速度
            "u_v1": 9.0,          # m/s，补偿全量介入速度
            "cap_k": 0.0,         # m/s^2，可选软膝曲率帽（<=0 表示不另加曲率帽，不沿用 v>10 硬开关）
            "soft_knee": 0.75,    # 软膝起点比例
        }
        self.p.update(params or {})

    @staticmethod
    def _soft_cap(x, xm, knee=0.75):
        if xm is None or xm <= 0.0:
            return float(x)
        ax = abs(float(x))
        lo = knee * xm
        if ax <= lo:
            return float(x)
        hi = xm - lo
        if hi <= 1e-9:
            return float(xm if x >= 0.0 else -xm)
        out = lo + hi * math.tanh((ax - lo) / hi)
        return float(out if x >= 0.0 else -out)

    def step(self, obs, ego, dt):
        v = max(0.0, float(ego["v"]))
        p = self.p
        L = self.sm.wheelbase
        ld = float(np.clip(float(p.get("l0", 4.0)) + float(p.get("kv", 0.55)) * v,
                           float(p.get("ld_min", 3.5)), float(p.get("ld_max", 25.0))))
        pf = obs.get("path_frame")
        if callable(pf):
            xf, yl, yaw_rel, kap_pt = pf(ld)
            kappa_pp = 2.0 * yl / max(xf * xf + yl * yl, 1e-6)
            # 不足转向补偿的参考曲率取当前位置与前瞻中段曲率均值（前瞻点曲率可能是局部峰值）
            k0 = float(pf(0.5)[3])
            k1 = float(pf(max(1.5, 0.5 * ld))[3])
            kap_u = 0.5 * (k0 + k1)
        else:
            c2, c1, c0 = obs["ycoef"]
            y_t = c2 * ld * ld + c1 * ld + c0
            kappa_pp = 2.0 * y_t / max(ld * ld + y_t * y_t, 1e-6)
            kap_u = float(obs.get("kappa_path", 2.0 * c2))
        cap = float(p.get("cap_k") or 0.0)
        kmax = (cap / max(v * v, 4.0)) if cap > 0.0 else None
        kappa_c = self._soft_cap(kappa_pp, kmax, float(p.get("soft_knee", 0.75)))
        # 不足转向补偿随速度平滑介入（默认 u_v0 以下完全为纯 PP，避免低速停障/路口几何跟踪偏移）
        u_v0 = float(p.get("u_v0", 6.0))
        u_v1 = max(u_v0 + 0.1, float(p.get("u_v1", 9.0)))
        u_w = float(np.clip((v - u_v0) / (u_v1 - u_v0), 0.0, 1.0))
        delta_deg = math.degrees(math.atan(L * kappa_c)) \
            + u_w * float(p.get("u_deg", 0.20)) * v * v * float(kap_u)
        self.diag = {"ld": ld, "kappa_cmd": float(kappa_c), "kap_u": float(kap_u), "yl": float(yl if callable(pf) else y_t)}
        return self._finish(delta_deg)


LATERAL = {"pp": PurePursuit, "stanley": Stanley, "lqr": LQR, "ffpid": FFPID, "ffpp": FFPP}


def make_lateral(name, cfg, params=None):
    if name not in LATERAL:
        raise KeyError("unknown lateral controller: %s" % name)
    return LATERAL[name](cfg, params)
