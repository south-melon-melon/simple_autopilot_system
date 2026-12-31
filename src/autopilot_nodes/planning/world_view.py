# -*- coding: utf-8 -*-
"""规划侧的环境快照视图：由 world 话题消息重建规划器消费的接口，不维护任何历史。

world_model_node 发布的 WorldObjects / WorldLanes / WorldBevGrid 已经是在快照参考时刻
（header.stamp）的规划坐标系（x 前、y 左）下的结果。规划以该参考位姿作为本次决策位姿，
因此这里的视图不做坐标变换，只把消息字段还原成 LocalPlanner 使用的对象列表、车道快照
字典与带 free_along 的栅格对象。与 env_model.BEVState 的扫掠空闲判定保持同一算法。
"""
import numpy as np

from ..common.bev_grid import BEVGrid


class BEVView(BEVGrid):
    """由 WorldBevGrid 消息重建的只读 BEV 视图，接口与 env_model.BEVState 的规划消费部分一致。"""

    def __init__(self, msg, objects, cfg):
        p = dict(cfg.get('plan') or {})
        super().__init__(msg.x_min, msg.y_min, msg.resolution, msg.nx, msg.ny,
                         p.get('ego_half_len', 3.898), p.get('ego_half_width', 1.082),
                         p.get('rear_overhang', 0.893), p.get('ego_blind_front_m', 4.0))
        nx, ny = self.gnx, self.gny

        def _grid(arr):
            raw = np.frombuffer(bytes(arr), dtype=np.uint8)
            if raw.size != nx * ny:
                return np.zeros((nx, ny), dtype=bool)
            return raw.reshape(nx, ny) > 0

        self.free = _grid(msg.free)
        self.occupancy = _grid(msg.occupancy)
        self.occupancy_static = _grid(msg.occupancy_static)
        self.visible = _grid(msg.visible)
        drv = np.frombuffer(bytes(msg.drivable), dtype=np.uint8)
        if drv.size == nx * ny:
            self.drivable = (drv.reshape(nx, ny).astype(np.float32)) / 255.0
        else:
            self.drivable = np.zeros((nx, ny), dtype=np.float32)
        self.objects = list(objects or [])
        self.static_memory = []
        self.t_now = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        self.pose_now = (float(msg.ref_x), float(msg.ref_y), float(msg.ref_heading))
        self.obs_age_s = float(msg.obs_age_s)


def objects_from_msg(msg):
    """把 WorldObjects 消息还原成 LocalPlanner 消费的目标 dict 列表（字段与 EnvModel.predict 对齐）。"""
    out = []
    for o in msg.objects:
        out.append(dict(
            id=int(o.track_id), cls=str(o.class_name), class_id=int(o.class_id),
            wx=float(o.wx), wy=float(o.wy), vwx=float(o.vwx), vwy=float(o.vwy),
            L=float(o.length), W=float(o.width), H=float(o.height),
            sigma_x=float(o.sigma_x), sigma_y=float(o.sigma_y),
            confirm=int(o.confirm_state), risk=bool(o.risk),
            motion_state=int(o.motion_state), age_s=float(o.age_s),
            confidence=float(o.confidence), occluded=int(o.occluded),
            unknown_motion=bool(o.unknown_motion),
            yaw_w=float(o.yaw_w), yaw_known=bool(o.yaw_known),
            dist_to_ego=None))
    return out


def lane_snap_from_msg(msg):
    """把 WorldLanes 消息还原成 LocalPlanner 消费的车道快照 dict；无快照返回 None。"""
    if not bool(msg.has_snapshot) or len(msg.xs) < 2:
        return None
    xs = np.asarray(msg.xs, float)
    y = np.asarray(msg.y, float)
    kappa = np.asarray(msg.kappa, float)
    if xs.size != y.size or xs.size != kappa.size:
        return None
    ycoef = [float(v) for v in msg.ycoef] if len(msg.ycoef) == 3 else None
    return dict(
        xs=xs, y=y, ycoef=ycoef, kappa=kappa, vis=float(msg.vis),
        width=float(msg.width), single_side=bool(msg.single_side),
        conflict=bool(msg.conflict), boundary_ids=[int(v) for v in msg.boundary_ids],
        degraded=bool(msg.degraded), x_hi=float(msg.x_hi), x_lo=float(msg.x_lo))
