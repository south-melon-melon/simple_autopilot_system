# -*- coding: utf-8 -*-
"""几何与跟踪公共模块。

坐标系定义（全工程唯一来源，其它模块只引用这里的名字）：

ego（自车坐标系，FLU）
    原点：后轴中心在地面上的投影。车辆静止在平地上时，原点高度为 0。
    轴向：x 向前、y 向左、z 向上，单位为米。
    角度：绕 +z 逆时针为正，heading = 0 时 x 轴指向 +X（东）。
    车身尺寸从该原点量起：前保险杠在 x = +ego_front_overhang，
    后保险杠在 x = -ego_rear_overhang（两段之和等于车长）。

world（世界系）
    X 向东、Y 向北、Z 向上；heading 自 +X 逆时针。姿态 (X, Y, h) 与 ego 同手性，
    因此 ego 点到世界的变换就是绕 h 的刚体变换：
        world = pos + x * (cos h, sin h) + y * (-sin h, cos h)

plan（规划系）
    与 ego 同向同原点（x 前、y 左），只是在当前规划时刻重新取原点：规划系坐标 = ego 坐标，
    规划点相对此刻自车。历史上“规划系 = 车体系换轴”的说法已废弃，二者现在是同一个系。

cf（相机地面系，仅感知内部算法使用）
    只有感知反投影算法内部（locate_box、lane_algo、bev_drivable_from_mask、
    traffic_light_algo）使用：x 向右、y 向前、z 向上，由图像反投影天然得到，
    与相机 x 轴同向。与 ego 相差一个 -90° 旋转：
        ego_x = cf_y,  ego_y = -cf_x
    相机外参 T_vehicle_to_camera 仍是“传感器几何 x 右、y 前、z 上”口径（配置文件
    config/calib/phone_camera.yaml 注释同此）。感知节点在出消息处一次换到 ego（FLU）：
    Object3D/Lane 位置与速度、BevGrid 栅格都按 ego 发布，下游不再出现 cf。

注：仓库内旧名 `x_r`（右）、`y_f`（前）指的就是 cf 的两个轴；新代码请使用
`cf_to_ego` / `ego_to_cf`，不要各自手写换轴公式。
"""
import bisect
import collections
import math

import numpy as np

# BEV 栅格（ego FLU 布局）：x ∈ [0, 70] m（前）、y ∈ [-32, 32] m（左），分辨率 0.25 m，280 × 256 格。
# 纵向 70 m 满足 70 km/h 下按可用制动减速度与执行延迟留有余量的停车视距（约 57 m）；
# 横向 ±32 m 覆盖急弯（最小半径约 28 m）在弯内的横向偏移。
# 展开约定（BevGrid.msg 同）：行索引 ix 沿 x 前方向 0..BEV_NX-1，列索引 iy 沿 y 左方向 0..BEV_NY-1，
# 行优先 i = ix * BEV_NY + iy，格中心 x = x_min + (ix + 0.5) * res，y = y_min + (iy + 0.5) * res。
BEV = dict(x_min=0.0, x_max=70.0, y_min=-32.0, y_max=32.0, res=0.25)
BEV_NX = int(round((BEV["x_max"] - BEV["x_min"]) / BEV["res"]))  # 280，行数（x 前）
BEV_NY = int(round((BEV["y_max"] - BEV["y_min"]) / BEV["res"]))  # 256，列数（y 左）


def rotz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def project_vehicle_to_cam(P, K, T):
    """相机地面系 cf 点 (N,3)（x 右、y 前、z 上）-> 相机像素与相机 z 深度。T 为 4x4 传感器->相机。"""
    P = np.asarray(P, float).reshape(-1, 3)
    Pc = P @ T[:3, :3].T + T[:3, 3]
    z = Pc[:, 2]
    uv = np.full((len(P), 2), np.nan)
    ok = z > 0.05
    uv[ok, 0] = K[0, 0] * Pc[ok, 0] / z[ok] + K[0, 2]
    uv[ok, 1] = K[1, 1] * Pc[ok, 1] / z[ok] + K[1, 2]
    return uv, z, ok


def ground_unproject(u, v, K, T, z_ground=0.0):
    """像素 -> cf 地面系射线与 z=z_ground 平面的交点；无交点返回 None。"""
    R, t = T[:3, :3], T[:3, 3]
    C = -R.T @ t
    dc = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    dv = R.T @ dc
    if dv[2] >= -1e-6:
        return None
    s = (z_ground - C[2]) / dv[2]
    if s <= 0:
        return None
    return C + s * dv


def ego_to_world(pose, x_e, y_e):
    """ego (x 前, y 左) -> world (X, Y)。pose = (X, Y, heading)。"""
    X, Y, h = pose
    c, s = math.cos(h), math.sin(h)
    return X + x_e * c - y_e * s, Y + x_e * s + y_e * c


def world_to_ego(pose, wx, wy):
    """world (X, Y) -> ego (x 前, y 左)。"""
    X, Y, h = pose
    c, s = math.cos(h), math.sin(h)
    dx, dy = wx - X, wy - Y
    return dx * c + dy * s, -dx * s + dy * c


def vel_world_to_ego(pose, vxw, vyw):
    """世界系速度 -> ego 速度分量（vx 前、vy 左）。"""
    _, _, h = pose
    c, s = math.cos(h), math.sin(h)
    return vxw * c + vyw * s, -vxw * s + vyw * c


def vel_ego_to_world(pose, vx_e, vy_e):
    """ego 速度分量 -> 世界系速度。"""
    _, _, h = pose
    c, s = math.cos(h), math.sin(h)
    return vx_e * c - vy_e * s, vx_e * s + vy_e * c


def cf_to_ego(x_cf, y_cf):
    """相机地面系 cf (x 右, y 前) -> ego (x 前, y 左)。"""
    return y_cf, -x_cf


def ego_to_cf(x_e, y_e):
    """ego (x 前, y 左) -> 相机地面系 cf (x 右, y 前)。"""
    return -y_e, x_e


def cf_to_world(pose, x_cf, y_cf):
    return ego_to_world(pose, *cf_to_ego(x_cf, y_cf))


def world_to_cf(pose, wx, wy):
    return ego_to_cf(*world_to_ego(pose, wx, wy))


def vel_cf_to_world(pose, vxr, vyf):
    return vel_ego_to_world(pose, *cf_to_ego(vxr, vyf))


def vel_world_to_cf(pose, vxw, vyw):
    return ego_to_cf(*vel_world_to_ego(pose, vxw, vyw))


# ---- 兼容别名：保留旧函数名，含义与上面同一套系 ----
ego_to_world_cf = cf_to_world
world_to_ego_cf = world_to_cf
vel_world_to_body = vel_world_to_cf
vel_body_to_world = vel_cf_to_world


def wrap_angle(a):
    """角度归一到 (-pi, pi]。"""
    return (a + math.pi) % (2 * math.pi) - math.pi


def obb_overlap(c1, h1, hl1, hw1, c2, h2, hl2, hw2):
    """两个有向矩形（中心、朝向角、沿朝向半长、半宽）是否相交，分离轴法。"""
    axes = []
    for h in (h1, h2):
        ch, sh = math.cos(h), math.sin(h)
        axes.append((ch, sh))
        axes.append((-sh, ch))
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    for ax, ay in axes:
        r1 = hl1 * abs(math.cos(h1) * ax + math.sin(h1) * ay) + \
            hw1 * abs(-math.sin(h1) * ax + math.cos(h1) * ay)
        r2 = hl2 * abs(math.cos(h2) * ax + math.sin(h2) * ay) + \
            hw2 * abs(-math.sin(h2) * ax + math.cos(h2) * ay)
        dist = abs(dx * ax + dy * ay)
        if dist > r1 + r2:
            return False
    return True


def rect_mask(X, Y, cx, cy, yaw, hl, hw):
    """网格点 (X,Y) 是否落在以 (cx,cy) 为中心、朝向 yaw（自 +x 逆时针）、半长 hl、半宽 hw 的矩形内。"""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = X - cx, Y - cy
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    return (np.abs(lx) <= hl) & (np.abs(ly) <= hw)


class EgoHistory:
    """自车位姿历史，按时间戳线性插值。

    感知结果对应图像曝光时刻，规划与控制运行在当前时刻，两者之间用位姿历史换算。
    """

    def __init__(self, max_items=600):
        self.items = collections.deque(maxlen=max_items)

    def add(self, t_ns, x, y, heading):
        self.items.append((int(t_ns), float(x), float(y), float(heading)))

    def __len__(self):
        return len(self.items)

    def latest(self):
        return self.items[-1][1:] if self.items else None

    def pose_at(self, t_ns):
        """返回 (X, Y, heading)；历史为空返回 None；超出范围取端点。"""
        if not self.items:
            return None
        ts = [it[0] for it in self.items]
        i = bisect.bisect_left(ts, int(t_ns))
        if i <= 0:
            return self.items[0][1:]
        if i >= len(ts):
            return self.items[-1][1:]
        t0, x0, y0, h0 = self.items[i - 1]
        t1, x1, y1, h1 = self.items[i]
        if t1 == t0:
            return (x1, y1, h1)
        a = (float(t_ns) - t0) / float(t1 - t0)
        return (x0 + a * (x1 - x0), y0 + a * (y1 - y0), h0 + a * wrap_angle(h1 - h0))


class Tracker:
    """恒速卡尔曼跟踪（世界系 x, y, vx, vy），最近邻关联，按类别匹配，门限可配。

    来源：既有离线试验代码。本工程增加三处改动：
    1. 按距离缩放的门限与量测噪声。单目 3D 定位的纵向误差随距离增大（接触点法 1 px 底边误差在
       30 m 约 0.6 m、100 m 约 6.7 m），固定门限与固定量测噪声在远处都会把同一目标判成新轨迹，因此
           gate = gate + gate_k * dist，meas_std = meas_std + meas_k * dist
       dist 为量测点在车体系下的纵向距离（m），由调用方放在量测 dict 的 dist 键里，缺省按 0 处理。
    2. 按 2D 轨迹 ID 续接。量测 dict 带 track2d_id 时，优先与上次服务该 ID 的轨迹关联，
       距离放宽到 t2_gate_mult 倍门限；2D 层已按图像 IoU 做过关联，世界层不再对每帧重复做几何关联。
    3. 外推输出。本帧没有量测的轨迹在 coast 帧内按预测位输出，extrapolated 置 True。
    """

    def __init__(self, gate=3.0, max_age=8, process_noise=1.5, meas_std=0.8, gate_k=0.0, meas_k=0.0,
                 coast=0, t2_gate_mult=3.0):
        self.gate = gate
        self.gate_k = gate_k
        self.max_age = max_age
        self.q = process_noise
        self.meas_std = meas_std
        self.meas_k = meas_k
        self.coast = int(coast)
        self.t2_gate_mult = float(t2_gate_mult)
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.last_t = None

    def _predict(self, tr, dt):
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        Q = np.eye(4) * self.q * max(dt, 1e-3)
        tr["x"] = F @ tr["x"]
        tr["P"] = F @ tr["P"] @ F.T + Q

    def _update(self, tr, z, dist):
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        s = self.meas_std + self.meas_k * dist
        R = np.eye(2) * s * s
        y = z - H @ tr["x"]
        S = H @ tr["P"] @ H.T + R
        K = tr["P"] @ H.T @ np.linalg.inv(S)
        tr["x"] = tr["x"] + K @ y
        tr["P"] = (np.eye(4) - K @ H) @ tr["P"]

    def update(self, t_sec, preds_world):
        """preds_world: list of dict(cls, x, y, dist=纵向距离, track2d_id=图像系轨迹 ID, ...) 世界坐标。

        返回带 track_id 的当前输出，量测命中的项 extrapolated=False，外推项 extrapolated=True。
        """
        dt = 0.0 if self.last_t is None else max(0.0, t_sec - self.last_t)
        self.last_t = t_sec
        for tr in self.tracks:
            self._predict(tr, dt)
            tr["missed"] += 1
        used_tr = set()
        matched_out = []
        for pw in preds_world:
            dist = float(pw.get("dist", 0.0))
            gate = self.gate + self.gate_k * dist
            tid2 = pw.get("track2d_id")
            best = None
            if tid2 is not None:
                for tr in self.tracks:
                    if tr["id"] in used_tr or tr["cls"] != pw["cls"] or tr.get("t2") != tid2:
                        continue
                    d = math.hypot(tr["x"][0] - pw["x"], tr["x"][1] - pw["y"])
                    if d <= self.t2_gate_mult * gate:
                        best = (d, tr)
                        break
            if best is None:
                for tr in self.tracks:
                    if tr["id"] in used_tr:
                        continue
                    if tr["cls"] != pw["cls"]:
                        continue
                    d = math.hypot(tr["x"][0] - pw["x"], tr["x"][1] - pw["y"])
                    if d <= gate and (best is None or d < best[0]):
                        best = (d, tr)
            provisional = bool(pw.get("provisional", False))
            if best is None:
                tr = dict(id=self.next_id, cls=pw["cls"], x=np.array([pw["x"], pw["y"], 0.0, 0.0]),
                          P=np.eye(4) * 4.0, missed=0, hits=1, born=t_sec, t2=tid2, last_pw=pw,
                          last_meas_t=t_sec, provisional=provisional)
                self.next_id += 1
                self.tracks.append(tr)
                used_tr.add(tr["id"])
                matched_out.append((tr, pw))
            else:
                tr = best[1]
                self._update(tr, np.array([pw["x"], pw["y"]]), dist)
                tr["missed"] = 0
                tr["hits"] += 1
                tr["t2"] = tid2
                tr["last_pw"] = pw
                tr["last_meas_t"] = t_sec
                tr["provisional"] = provisional
                used_tr.add(tr["id"])
                matched_out.append((tr, pw))
        self.tracks = [tr for tr in self.tracks if tr["missed"] <= self.max_age]
        out = []
        for tr, pw in matched_out:
            out.append(dict(track_id=int(tr["id"]), cls=pw["cls"], wx=float(tr["x"][0]), wy=float(tr["x"][1]),
                            vxw=float(tr["x"][2]), vyw=float(tr["x"][3]), hits=int(tr["hits"]),
                            meas_wx=pw["x"], meas_wy=pw["y"], pw=pw, extrapolated=False, missed=0,
                            sigma_x=float(math.sqrt(max(tr["P"][0, 0], 0.0))),
                            sigma_y=float(math.sqrt(max(tr["P"][1, 1], 0.0))),
                            sigma_vx=float(math.sqrt(max(tr["P"][2, 2], 0.0))),
                            sigma_vy=float(math.sqrt(max(tr["P"][3, 3], 0.0))),
                            obs_age_s=max(0.0, t_sec - tr.get("last_meas_t", t_sec)),
                            provisional=bool(tr.get("provisional", False))))
        for tr in self.tracks:
            if tr["id"] in used_tr or tr["missed"] > self.coast or tr.get("last_pw") is None:
                continue
            pw = tr["last_pw"]
            out.append(dict(track_id=int(tr["id"]), cls=tr["cls"], wx=float(tr["x"][0]), wy=float(tr["x"][1]),
                            vxw=float(tr["x"][2]), vyw=float(tr["x"][3]), hits=int(tr["hits"]),
                            meas_wx=pw["x"], meas_wy=pw["y"], pw=pw, extrapolated=True,
                            missed=int(tr["missed"]),
                            sigma_x=float(math.sqrt(max(tr["P"][0, 0], 0.0))),
                            sigma_y=float(math.sqrt(max(tr["P"][1, 1], 0.0))),
                            sigma_vx=float(math.sqrt(max(tr["P"][2, 2], 0.0))),
                            sigma_vy=float(math.sqrt(max(tr["P"][3, 3], 0.0))),
                            obs_age_s=max(0.0, t_sec - tr.get("last_meas_t", t_sec)),
                            provisional=bool(tr.get("provisional", False))))
        return out
