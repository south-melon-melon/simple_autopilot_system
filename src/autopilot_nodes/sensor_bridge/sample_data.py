# -*- coding: utf-8 -*-
"""三种样例车型数据：M18、logi、s31a。

用于在没有手机桥接时驱动本工程节点。sample_node 按数据集原始时序发布
/autopilot/camera/image、/autopilot/camera/camera_info 与 /autopilot/ego/vehicle；
perception_node 与 viz_node 经 config.load_calib 取到与发布图像对应的标定。

外部样例数据模块目录由 AP_SAMPLE_MODULE_DIR 指定，各模块名由环境变量
AP_SAMPLE_MODULE_COMMON、AP_SAMPLE_MODULE_M18、AP_SAMPLE_MODULE_LOGI、AP_SAMPLE_MODULE_S31A 指定。

坐标与位姿换算：世界系 X 东、Y 北，heading 从 +X 逆时针；EgoState 按 ego FLU 口径（x 前、y 左、z 上，v_long 前为正、v_lat 左为正）。
  M18、logi 位姿四元数的 yaw 以车头方向为零，heading = yaw + pi/2，位置取平移的 x、y；
  s31a INS 的 yaw 为北偏东顺时针方位角，heading = pi/2 - yaw，位置取东向 E、北向 N。
  速度与航向角速度由位姿差分得到，s31a 直接用 INS 输出的 v_long、v_lat。
"""
import importlib
import math
import os
import sys

import numpy as np

from autopilot_nodes import bootstrap

_Z_DIR = os.environ.get("AP_SAMPLE_MODULE_DIR") or os.path.join(bootstrap.ROOT, "data", "sample_modules")
VEHICLES = ("M18", "logi", "s31a")
M18_MIN_DISPLACEMENT_M = 10.0   # 自动选 M18 clip 时要求的最小位移，跳过静止片段


def _z_modules():
    if _Z_DIR not in sys.path:
        sys.path.insert(0, _Z_DIR)
    sys.dont_write_bytecode = True
    keys = ("AP_SAMPLE_MODULE_COMMON", "AP_SAMPLE_MODULE_M18",
            "AP_SAMPLE_MODULE_LOGI", "AP_SAMPLE_MODULE_S31A")
    names = [os.environ.get(k, "").strip() for k in keys]
    if not all(names):
        raise RuntimeError("样例数据模块未配置：需设置 " + "、".join(keys))
    importlib.import_module(names[0])
    m18, logi, s31 = (importlib.import_module(n) for n in names[1:])
    return m18, logi, s31


def _scale_K(K, src_w, out_w):
    """与 perception_algo.Prep 的内参缩放一致。"""
    s = float(out_w) / float(src_w)
    K = np.asarray(K, float)
    return np.array([[K[0, 0] * s, 0.0, K[0, 2] * s],
                     [0.0, K[1, 1] * s, K[1, 2] * s],
                     [0.0, 0.0, 1.0]], float)


def _quat_heading(q):
    x, y, z, w = [float(v) for v in q]
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return yaw + math.pi / 2.0


def _wrap(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _kinematics(ts_ns, x, y, heading):
    """由位姿序列差分得到 ego 纵向/横向速度（v_long 前为正、v_lat 左为正）与航向角速度。"""
    n = len(ts_ns)
    if n < 2:
        z = np.zeros(n)
        return z, z, z
    t = np.asarray(ts_ns, float) * 1e-9
    vx = np.gradient(np.asarray(x, float), t)
    vy = np.gradient(np.asarray(y, float), t)
    h = np.asarray(heading, float)
    # 速度投影到 ego FLU：前向 (cos h, sin h)，左向 (-sin h, cos h)
    v_long = vx * np.cos(h) + vy * np.sin(h)
    v_lat = -vx * np.sin(h) + vy * np.cos(h)
    yaw_rate = np.gradient(h, t)
    return v_long, v_lat, yaw_rate


# ---------------------------------------------------------------- 标定与片段选择

def _m18_pick_clip(m18, clip):
    names = m18.clip_names()
    if clip:
        if clip not in names:
            raise ValueError("M18 没有名为 %s 的 clip，可选：%s" % (clip, ", ".join(names)))
        return clip
    for c in names:
        lp = m18.clip_lidar_pose(c)
        if len(lp) < 2:
            continue
        disp = math.hypot(lp[-1]["t"][0] - lp[0]["t"][0], lp[-1]["t"][1] - lp[0]["t"][1])
        if disp >= M18_MIN_DISPLACEMENT_M:
            return c
    return names[0]


def _m18_raw_calib(m18, clip):
    for d in m18.frame_dirs(clip):
        co = m18.load_calib(d, "cam_calib")
        if co is not None:
            src_w = float(co["width"] or 3840)
            return dict(K=co["K"], D=co["D"], T=co["T"], z_ground=0.0, src_w=src_w)
    raise RuntimeError("M18 clip %s 没有相机标定" % clip)


def _logi_info(lg, clip):
    rel = clip or os.environ.get("AP_SAMPLE_LOGI_CLIP", "").strip()
    if not rel:
        raise ValueError("未指定 logi 样例片段：在 sample.clip 或 AP_SAMPLE_LOGI_CLIP 中设置")
    info = lg.find_paths(rel)
    cal_path = os.path.join(info["clip_dir"], "calib", "extrinsics", "cam_calib",
                            "front-camera-fov120.json")
    if not os.path.exists(cal_path):
        raise RuntimeError("物流车 clip 没有相机标定：%s" % cal_path)
    cal = lg.load_calib(cal_path)
    src_w = float(cal["width"] or 3840)
    raw = dict(K=cal["K"], D=np.zeros(len(cal["D"])), T=cal["T"], z_ground=0.0, src_w=src_w)
    return info, raw


def _s31a_pick_clip(s31, clip):
    names = s31.clip_names()
    if clip:
        if clip not in names:
            raise ValueError("s31a 没有名为 %s 的 clip，可选：%s" % (clip, ", ".join(names)))
        return clip
    suffix = os.environ.get("AP_SAMPLE_S31A_SUFFIX", "").strip()
    if suffix:
        for n in names:
            if n.endswith(suffix):
                return n
    return names[0]


def _s31a_raw_calib(s31):
    K0, D = s31.load_intr13()
    T, _ = s31.load_extrinsic()
    K_half = K0 * 0.5
    K_half[2, 2] = 1.0
    return dict(K=K_half, D=D, T=T, z_ground=0.18, src_w=1920.0)


def _resolve(cfg):
    """返回 (vehicle, clip 名, 原始图像空间标定 dict(K, D, T, z_ground, src_w))。"""
    sc = cfg.get("sample", {}) or {}
    vehicle = str(sc.get("vehicle", "M18"))
    clip = str(sc.get("clip", "") or "")
    if vehicle not in VEHICLES:
        raise ValueError("未知样例车型：%s，可选：%s" % (vehicle, ", ".join(VEHICLES)))
    m18, lg, s31 = _z_modules()
    if vehicle == "M18":
        name = _m18_pick_clip(m18, clip)
        return vehicle, name, _m18_raw_calib(m18, name)
    if vehicle == "logi":
        info, raw = _logi_info(lg, clip)
        return vehicle, info["rel"], raw
    name = _s31a_pick_clip(s31, clip)
    return vehicle, name, _s31a_raw_calib(s31)


def calibration(cfg):
    """发布图像（已去畸变、缩放到 eval_width x eval_height）对应的标定，键名同 camera 标定文件。"""
    vehicle, clip, raw = _resolve(cfg)
    out_w = int(cfg["perception"]["eval_width"])
    out_h = int(cfg["perception"]["eval_height"])
    return dict(
        calibrated=True,
        vehicle=vehicle,
        clip=clip,
        width=out_w,
        height=out_h,
        K=_scale_K(raw["K"], raw["src_w"], out_w),
        D=[0.0, 0.0, 0.0, 0.0, 0.0],
        T_vehicle_to_camera=np.asarray(raw["T"], float),
        z_ground=float(raw["z_ground"]),
    )


# ---------------------------------------------------------------- 帧列表与自车位姿

def _m18_frames(m18, clip):
    frames = []
    for d in m18.frame_dirs(clip):
        ii = m18.image_info(d)
        if ii is None or ii["ts_ns"] is None:
            continue
        frames.append(dict(index=len(frames), tag="%s/%s" % (clip, os.path.basename(d)),
                           ts_ns=int(ii["ts_ns"]), path=ii["path"], reduced=False))
    return frames


def _m18_ego(m18, clip):
    lp = m18.clip_lidar_pose(clip)
    if len(lp) < 2:
        raise RuntimeError("M18 clip %s 没有位姿轨迹" % clip)
    ts = np.array([p["ts_ns"] for p in lp], float)
    x = np.array([p["t"][0] for p in lp], float)
    y = np.array([p["t"][1] for p in lp], float)
    hd = np.unwrap(np.array([_quat_heading(p["q"]) for p in lp], float))
    v_long, v_lat, yaw_rate = _kinematics(ts, x, y, hd)
    return dict(t_ns=ts, x=x, y=y, heading=hd, v_long=v_long, v_lat=v_lat, yaw_rate=yaw_rate)


def _logi_frames(lg, info):
    frames = []
    for rec in lg.list_images(info["clip_dir"]):
        if rec["ts_ns"] is None:
            continue
        frames.append(dict(index=len(frames), tag=rec["name"], ts_ns=int(rec["ts_ns"]),
                           path=rec["path"], reduced=False))
    return frames


def _logi_ego(lg, info):
    pose = lg.load_pose(info["pose_file"])
    if pose is None or len(pose["ts_ns"]) < 2:
        raise RuntimeError("物流车 clip 没有位姿文件：%s" % info["pose_file"])
    ts = pose["ts_ns"].astype(float)
    x = pose["t"][:, 0].astype(float)
    y = pose["t"][:, 1].astype(float)
    hd = np.unwrap(np.array([_quat_heading(q) for q in pose["q"]], float))
    v_long, v_lat, yaw_rate = _kinematics(ts, x, y, hd)
    return dict(t_ns=ts, x=x, y=y, heading=hd, v_long=v_long, v_lat=v_lat, yaw_rate=yaw_rate)


def _s31a_frames(s31, clip):
    frames = []
    for rec in s31.list_camera(os.path.join(s31.ROOT, clip)):
        if rec["ts_ns"] is None:
            continue
        frames.append(dict(index=len(frames), tag=rec["name"], ts_ns=int(rec["ts_ns"]),
                           path=rec["path"], reduced=True))
    return frames


def _s31a_ego(s31, clip):
    c = s31.S31aClip(clip, undistort_enabled=False)
    ts = np.asarray(c.t, float) * 1e9
    hd = np.unwrap(math.pi / 2.0 - np.asarray(c.yaw, float))
    yaw_rate = np.gradient(hd, np.asarray(c.t, float))
    return dict(t_ns=ts, x=np.asarray(c.E, float), y=np.asarray(c.N, float), heading=hd,
                v_long=np.asarray(c.v_long, float), v_lat=np.asarray(c.v_lat, float),
                yaw_rate=yaw_rate)


def load_dataset(cfg):
    """读取选定样例片段：帧列表、原始标定与自车位姿轨迹。"""
    vehicle, clip, raw = _resolve(cfg)
    m18, lg, s31 = _z_modules()
    if vehicle == "M18":
        frames, ego = _m18_frames(m18, clip), _m18_ego(m18, clip)
    elif vehicle == "logi":
        info, _ = _logi_info(lg, clip)
        frames, ego = _logi_frames(lg, info), _logi_ego(lg, info)
    else:
        frames, ego = _s31a_frames(s31, clip), _s31a_ego(s31, clip)
    if not frames:
        raise RuntimeError("样例片段没有图像：%s %s" % (vehicle, clip))
    return dict(vehicle=vehicle, clip=clip, calib_raw=raw, frames=frames, ego=ego)


class EgoTrack:
    """样例自车位姿轨迹，按数据集时间戳线性插值。"""

    def __init__(self, ego):
        self.t = np.asarray(ego["t_ns"], float)
        self.x = np.asarray(ego["x"], float)
        self.y = np.asarray(ego["y"], float)
        self.h = np.asarray(ego["heading"], float)
        self.v_long = np.asarray(ego["v_long"], float)
        self.v_lat = np.asarray(ego["v_lat"], float)
        self.yaw_rate = np.asarray(ego["yaw_rate"], float)

    def state_at(self, t_ns):
        t = float(np.clip(float(t_ns), self.t[0], self.t[-1]))
        return dict(
            x=float(np.interp(t, self.t, self.x)),
            y=float(np.interp(t, self.t, self.y)),
            heading=_wrap(np.interp(t, self.t, self.h)),
            v_long=float(np.interp(t, self.t, self.v_long)),
            v_lat=float(np.interp(t, self.t, self.v_lat)),
            yaw_rate=float(np.interp(t, self.t, self.yaw_rate)),
        )
