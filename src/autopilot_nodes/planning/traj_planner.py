# -*- coding: utf-8 -*-
"""局部多候选轨迹规划：路径候选、整车扫掠碰撞、动态预测、弯速规划与拒绝理由。

所有路径与轨迹在当前时刻车体系规划系（x 前、y 左）内生成，起点取当前实际位姿与航向，
不假设已回到上一条理想轨迹。候选包括车道保持、车道内偏移、绕行返回、停车、换道与
路口连接（后两者需要明确意图与许可，否则给出拒绝理由）。硬约束先于代价比较：
  - 路径扫掠区必须有未过期的空闲证据，未知格不算空闲；
  - 车身轮廓按到达时刻放置并与预测目标检查，不能只检查中心点；
  - 车道边界未知或净宽不足时拒绝跨界候选；
  - 速度曲线按曲率与曲率误差上界限速，弯顶/停车点逆向减速，再顺向检查加速与加加速度。
"""
import math

import numpy as np

from ..localization.ego_odometry import world_to_plan, plan_to_world
from ..common.geometry import obb_overlap
from .trajectory_continuity import (TrajectoryHistory, braking_profile, continuous_path,
                                    curvature_speed_limit, path_curvature, reachable_speed,
                                    sample_motion)


def quintic(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class LaneChangeProgress:
    """换道横向进度计量（锚线法）：换道开始时锁存原车道中心线在工程世界系的锚点，
    之后每拍用自车相对锚线的横向位移除以目标带宽给进度。

    - 锚线在第一次被选为执行时建立：原点取平面世界位置，方向取原车道航向（不含自车
      原点偏移），之后只是把固定世界几何转到当前规划系，不随车道模型切到目标车道而漂移。
    - 进度 = (当前横向位移 - 起始横向位移) / (dir·width)，并施加无回退约束。
    - 用自车实际位移而不是规划轨迹末点：5 s 时域末端几乎总到达目标幅值（v=2~8 m/s 时
      末端 y 都为 3.5 m），轨迹末点无法区分进行中与完成；偏置起步（自车偏离中心 0.6 m）
      时末端/幅值会 >1，也会提前判完成。
    - 完成判据是残差带 |剩余| ≤ band·width（不是进度刻度次数）：慢速或按时域截断时进度
      自然爬升、到时域内到达 0.95 后 steady；带宽取实测 lane_snap.width，按目标侧重复适用。
    """

    def __init__(self):
        self.ax = None
        self.ay = None
        self.hd = None
        self.dir = 0
        self.width = 0.0
        self.lat0 = 0.0
        self.progress = 0.0
        self.done = False
        self.just_completed = False
        self.completed_anchor = None

    def reset(self):
        self.__init__()

    def _local(self, pose, wx, wy):
        dx = float(wx) - float(pose[0])
        dy = float(wy) - float(pose[1])
        c = math.cos(float(self.hd))
        s = math.sin(float(self.hd))
        return dx * c + dy * s, -dx * s + dy * c

    def _world(self, pose, x, y):
        c = math.cos(float(pose[2]))
        s = math.sin(float(pose[2]))
        return float(pose[0]) + x * c - y * s, float(pose[1]) + x * s + y * c

    def update(self, pose_now, lane_snap, direction, width=None, done_band=0.05):
        """每拍调用：返回 (progress 0~1, done)。pose_now=(x,y,heading) 工程世界系。"""
        direction = int(direction)
        if direction != 0:
            direction = 1 if direction > 0 else -1
        if self.ax is None:
            if pose_now is None or lane_snap is None:
                return 0.0, False
            xs = np.asarray(lane_snap.get('xs', []), float)
            ys = np.asarray(lane_snap.get('y', []), float)
            h = float(pose_now[2])
            if xs.size >= 2 and ys.size == xs.size:
                y0 = float(np.interp(0.0, xs, ys))
                i0 = int(np.searchsorted(xs, 0.0))
                i1 = min(i0 + 1, xs.size - 1)
                x1 = float(xs[i1])
                b = max(2.0, min(x1, 15.0))
                yb = float(np.interp(b, xs, ys))
                # 原车道中心线在自车前方 b 处的切向角度（相对自车航向）
                hd = h + math.atan2(yb - y0, b)
            else:
                y0 = 0.0
                hd = h
            # 锚点原点取原车道中心线上自车最近的横向对应点（y=y0），
            # 使起始横向位移恒为 0（自车偏离中心有多少都会先量出来再抵消）
            self.ax, self.ay = self._world(pose_now, 0.0, y0)
            self.hd = hd
            self.dir = direction
            self.width = float(width if width is not None else (lane_snap or {}).get('width', 3.5) or 3.5)
            # 起始横向位移按自车当前位置锁存，偏置起步（自车偏离原车道中心）先抵消再计量
            self.lat0 = (float(pose_now[0]) - self.ax) * (-math.sin(hd)) + \
                (float(pose_now[1]) - self.ay) * math.cos(hd)
            self.progress = 0.0
            self.done = False
            self.just_completed = False
            self.completed_anchor = None
            return 0.0, False
        if pose_now is None:
            return self.progress, self.done
        lat_abs = (float(pose_now[0]) - self.ax) * (-math.sin(float(self.hd))) + \
            (float(pose_now[1]) - self.ay) * math.cos(float(self.hd))
        span = float(self.dir) * max(float(self.width), 0.5)
        # 自车横向位移相对锚线起点的绝对量（不假设一定沿目标方向）：偏置起步时自车
        # 在锚线原点后（反向）起步也先按目标方向归类，负值不应被错误保留为 0。
        prog = (lat_abs - self.lat0) / span
        prog = float(np.clip(prog, 0.0, 1.0))
        if prog < self.progress and not self.done:
            # 无回退：噪声/定位抖动不让进度倒退
            prog = self.progress
        self.progress = prog
        self.just_completed = False
        remain = 1.0 - prog
        if (not self.done) and remain <= max(float(done_band), 1e-6):
            self.done = True
            self.just_completed = True
            self.completed_anchor = self._world(pose_now, 0.0, 0.0)
        return prog, self.done

    def mark_completed(self, pose_now):
        """外部判定（如段切换）完成时同步锚线状态，避免下一拍从头开始。"""
        self.done = True
        self.just_completed = False
        self.completed_anchor = (float(pose_now[0]), float(pose_now[1])) if pose_now is not None else None
        self.progress = 1.0


class LocalPlanner:
    def __init__(self, cfg):
        p = dict(cfg.get('plan') or {})
        self.cfg = cfg
        self.p = p
        self.loc = dict(p.get('local') or {})
        self.refc = dict(p.get('ref_continuity') or {})
        self.offc = dict(p.get('offset') or {})
        self.follow = dict(p.get('follow') or {})
        self.stopc = dict(p.get('stop') or {})
        self.lcc = dict(p.get('lane_change') or {})
        self.jc = dict(p.get('junction') or {})
        self.ctrl_long = dict(cfg.get('control', {}).get('long', {}))
        self.ego_half_len = float(p.get('ego_half_len', 3.898))
        self.ego_half_w = float(p.get('ego_half_width', 1.082))
        self.rear_overhang = float(p.get('rear_overhang', 0.893))
        self.v_set_default = float(p.get('v_set', 8.0))
        self.vehicle_classes = (0, 1, 2)
        self.reset()

    def reset(self):
        self.prev_behavior = 'LANE_KEEP'
        self.prev_bypass_side = 0
        self._cr_fixed = None
        self._lc_prep = None
        self._lc_started = False
        self._junction_started = False
        # 路口连接段驶过判定状态：执行期间累计的沿路径位移与出口并入标志
        self._junction_passed = False
        self._junction_exited = False
        self._junction_s_accum = 0.0
        self._junction_prev_pose = None
        self._junction_phase = 'APPROACH'
        self.bypass_side_since = None
        self.last_plan = None
        self.trajectory_history = TrajectoryHistory()
        self._ref_guard = None
        self.ref_guard_hits = 0
        self.n_plan = 0

    # ------------------------------------------------------------ 参考路径
    def _reference_path(self, lane_snap, bev):
        """返回参考路径 dict(s,x,y,heading,kappa,degraded,lane_ok) 或 None。"""
        if lane_snap is not None and len(lane_snap.get('xs', [])) >= 4:
            xs = np.asarray(lane_snap['xs'], float)
            ys = np.asarray(lane_snap['y'], float)
            ks = np.asarray(lane_snap['kappa'], float)
            vis = float(lane_snap.get('vis', xs[-1]))
            m = xs <= vis + 1e-6
            xs, ys, ks = xs[m], ys[m], ks[m]
            if xs.size >= 3 and xs[-1] >= 4.0:
                x_grid = np.arange(0.0, float(xs[-1]) + 1e-6, 0.5)
                y_grid = np.interp(x_grid, xs, ys)
                k_grid = np.interp(x_grid, xs, ks)
                # 参考路径从当前车辆位置 (0,0) 出发，平滑收敛到观测车道中心：
                # 车道中心相对自车的初始横向偏移在过渡段内按五次多项式消除，
                # 避免偏置恢复时路径与车体当前位置不连续（导致扫掠检查在起点判未知）。
                c0 = float(y_grid[0])
                if abs(c0) > 0.02:
                    trans = max(float(self.offc.get('x_transition', 15.0)), 6.0)
                    w = np.clip(x_grid / trans, 0.0, 1.0)
                    d = 1.0 - (w * w * w * (10.0 + w * (-15.0 + 6.0 * w)))
                    y_grid = y_grid - c0 * d
                path = self._resample_by_arc(x_grid, y_grid, k_grid)
                degraded = bool(lane_snap.get('degraded', False))
                path['degraded'] = degraded
                path['lane_ok'] = not degraded
                path['edges'] = None if degraded else self._lane_edges(lane_snap, path)
                return path
        # 无车道线：仅沿当前直行方向扩展，长度由空闲证据决定
        xs = np.arange(0.0, 32.0 + 1e-6, 0.5)
        ys = np.zeros_like(xs)
        ks = np.zeros_like(xs)
        path = dict(s=xs, x=xs, y=ys, heading=np.zeros_like(xs), kappa=ks,
                    length=float(xs[-1]), degraded=True, lane_ok=False, edges=None)
        return path

    def _refresh_ref_geometry(self, ref, y_new):
        """参考路径横向修正后重算弧长、航向与平滑曲率，保持其它字段不变。"""
        x = np.asarray(ref['x'], float).reshape(-1)
        y = np.asarray(y_new, float).reshape(-1)
        if len(x) < 2:
            return ref
        seg = np.hypot(np.diff(x), np.diff(y))
        s = np.r_[0.0, np.cumsum(seg)]
        if s[-1] < 1e-6:
            return ref
        w5 = np.ones(5, dtype=float) / 5.0

        def _sm(a):
            if len(a) < 5:
                return np.asarray(a, float)
            return np.convolve(np.pad(a, (2, 2), mode='edge'), w5, mode='valid')

        dx = np.gradient(_sm(x), s)
        dy = np.gradient(_sm(y), s)
        hd = np.nan_to_num(np.unwrap(np.arctan2(dy, dx)), nan=0.0)
        hd_s = _sm(hd)
        dk = np.gradient(hd_s, s)
        win = 5 if dk.size >= 5 else (int(dk.size) if int(dk.size) % 2 == 1 else max(1, int(dk.size) - 1))
        if win >= 3:
            w = np.ones(win, dtype=float)
            kr = np.convolve(dk, w, mode='same') / np.convolve(np.ones_like(dk), w, mode='same')
        else:
            kr = dk
        kr = np.nan_to_num(kr, nan=0.0, posinf=0.0, neginf=0.0)
        out = dict(ref)
        out.update(s=s, x=x.copy(), y=y, heading=hd, kappa=kr, length=float(s[-1]))
        return out

    def _guard_reference(self, ref, pose_now, t_now_ns, maneuver_active=False):
        """限制相邻规划周期参考路径的横向变化率，避免上游车道几何突变直接进入控制目标。

        同时保留上一周期参考的世界系坐标；同一规划时间戳重复调用返回同一结果。
        换道、跨线、路口等显式机动不施加该限制，并重置历史参考为新几何。
        """
        if (not bool(self.refc.get('enabled', True)) or ref is None
                or len(ref.get('x', [])) < 4 or pose_now is None):
            return ref, False
        stamp = int(t_now_ns) if t_now_ns is not None else 0
        g = self._ref_guard
        if g is not None and int(g.get('stamp', -1)) == stamp and g.get('out') is not None:
            cached = dict(g['out'])
            if cached.get('edges') is None and ref.get('edges') is not None:
                cached['edges'] = ref.get('edges')
            return cached, bool(g.get('hit', False))
        if maneuver_active:
            self._remember_reference(ref, pose_now, stamp, False)
            return ref, False
        hit = False
        out = ref
        max_gap = float(self.refc.get('max_gap_s', 0.5))
        rate = float(self.refc.get('max_lateral_rate_mps', 0.5))
        if g is not None and g.get('wx') is not None and rate > 0.0:
            dt = (stamp - int(g.get('stamp', stamp))) * 1e-9
            if 0.0 < dt <= max_gap:
                px, py = world_to_plan(pose_now, g['wx'], g['wy'])
                x = np.asarray(ref['x'], float)
                y = np.asarray(ref['y'], float)
                if (len(px) >= 4 and np.all(np.diff(px) > 1e-5)
                        and np.all(np.diff(x) > 1e-5)):
                    mask = (x >= float(px[0]) - 1e-6) & (x <= float(px[-1]) + 1e-6)
                    if int(mask.sum()) >= 4:
                        y_prev = np.interp(x[mask], px, py)
                        delta = y[mask] - y_prev
                        limit = max(0.0, rate * dt)
                        if float(np.max(np.abs(delta))) > limit + 1e-9:
                            y_adj = y.copy()
                            y_adj[mask] = y_prev + np.clip(delta, -limit, limit)
                            out = self._refresh_ref_geometry(ref, y_adj)
                            hit = True
                            self.ref_guard_hits += 1
        self._remember_reference(out, pose_now, stamp, hit)
        return out, hit

    def _remember_reference(self, ref, pose_now, stamp, hit):
        if pose_now is None or ref is None or len(ref.get('x', [])) < 4:
            return
        try:
            wx, wy = plan_to_world(pose_now, np.asarray(ref['x'], float),
                                   np.asarray(ref['y'], float))
        except Exception:
            return
        self._ref_guard = dict(stamp=int(stamp), wx=wx, wy=wy, hit=bool(hit),
                               out=dict(ref) if hit else None)

    def _extend_cruise_ref(self, ref, l_ext_m):
        """沿末端平均切向与末端中位曲率短外延参考几何，仅用于测量真实 free_along 边界，不作行驶路径本身。"""
        s0 = np.asarray(ref['s'], float)
        x0 = np.asarray(ref['x'], float)
        y0 = np.asarray(ref['y'], float)
        if len(s0) < 4 or float(s0[-1]) < 3.0:
            return ref
        L_target = max(float(s0[-1]), float(l_ext_m))
        if L_target <= float(s0[-1]) + 1e-6:
            return ref
        ss = np.arange(0.0, L_target + 1e-6, 0.5)
        # 末端 4 m 弦方向作为切向，减少单点梯度噪声
        i_end = len(s0) - 1
        i_ref_h = int(np.searchsorted(s0, max(0.0, float(s0[-1]) - 4.0)))
        hd_end = math.atan2(float(y0[i_end]) - float(y0[i_ref_h]), max(float(x0[i_end]) - float(x0[i_ref_h]), 1e-3))
        h_arr = np.interp(ss, s0, np.unwrap(np.asarray(ref['heading'], float)))
        h_arr[ss > float(s0[-1])] = hd_end
        ks0 = np.asarray(ref['kappa'], float)
        k_end = float(np.median(ks0[i_ref_h:])) if ks0.size > 0 else 0.0
        k_end = float(np.clip(k_end, -0.03, 0.03)) if k_end == k_end else 0.0
        ks = np.interp(ss, s0, ks0)
        xs = np.interp(ss, s0, x0)
        ys = np.interp(ss, s0, y0)
        x_c, y_c, h_c = float(x0[-1]), float(y0[-1]), hd_end
        prev_s = float(s0[-1])
        for i in np.where(ss > float(s0[-1]) + 1e-9)[0]:
            ds = float(ss[i]) - prev_s
            h_mid = h_c + 0.5 * k_end * ds
            x_c = x_c + ds * math.cos(h_mid)
            y_c = y_c + ds * math.sin(h_mid)
            h_c = h_c + k_end * ds
            xs[i], ys[i], ks[i], h_arr[i] = x_c, y_c, k_end, h_c
            prev_s = float(ss[i])
        return dict(s=ss, x=xs, y=ys, heading=h_arr, kappa=ks, length=float(ss[-1]))

    @staticmethod
    def _resample_by_arc(x, y, kappa):
        seg = np.hypot(np.diff(x), np.diff(y))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] < 1e-6:
            return dict(s=np.zeros(1), x=x[:1], y=y[:1], heading=np.zeros(1),
                        kappa=np.zeros(1), length=0.0)
        step = 0.5
        sr = np.arange(0.0, s[-1] + 1e-6, step)
        xr = np.interp(sr, s, x)
        yr = np.interp(sr, s, y)
        kr = np.interp(sr, s, kappa)
        dx = np.gradient(xr, sr) if len(sr) > 1 else np.array([1.0])
        dy = np.gradient(yr, sr) if len(sr) > 1 else np.array([0.0])
        hd = np.unwrap(np.arctan2(dy, dx))
        return dict(s=sr, x=xr, y=yr, heading=hd, kappa=kr, length=float(sr[-1]))

    def _lane_edges(self, lane_snap, path):
        """参考路径对应的车道左右边线（以路径中心为基准的横向偏移）。"""
        xs = np.asarray(lane_snap['xs'], float)
        wk = float(lane_snap.get('width', 3.5))
        single = bool(lane_snap.get('single_side', False))
        return dict(width=wk, single=single, xs=xs)

    def _shift_path(self, ref, off_fn):
        s = ref['s']
        off = np.asarray([off_fn(float(si)) for si in s], float)
        hd = ref['heading']
        nx = -np.sin(hd)
        ny = np.cos(hd)
        x = ref['x'] + nx * off
        y = ref['y'] + ny * off
        return dict(s=s, x=x, y=y, heading=hd.copy(), kappa=ref['kappa'].copy(),
                    length=ref['length'], degraded=ref['degraded'], lane_ok=ref['lane_ok'],
                    edges=ref.get('edges'), offset=off)

    def _reparam_xy(self, x, y, meta=None):
        """折线 (x, y)（规划系 x 前、y 左）按累计弦长重采样到 0.5 m 网格并重算航向与曲率。

        偏移或衔接生成的新折线若沿用原参考的 heading/kappa 会与真实几何不一致，
        这里由重采样坐标中心差分求航向，再对 d(heading)/ds 做约 5 点滑动平均抑制折线噪声。
        """
        xa = np.asarray(x, dtype=float).reshape(-1)
        ya = np.asarray(y, dtype=float).reshape(-1)
        pts = []
        for xi, yi in zip(xa, ya):
            if not (math.isfinite(float(xi)) and math.isfinite(float(yi))):
                continue
            if pts and math.hypot(float(xi) - pts[-1][0], float(yi) - pts[-1][1]) < 1e-6:
                continue
            pts.append((float(xi), float(yi)))
        if not pts:
            pts = [(0.0, 0.0), (0.5, 0.0)]
        if math.hypot(pts[0][0], pts[0][1]) > 1e-6:
            # 首端不在规划原点时前置原点，保持其余点坐标不变且不产生零长度段
            pts.insert(0, (0.0, 0.0))
        if len(pts) < 2:
            pts.append((pts[0][0] + 0.5, pts[0][1]))
        arr = np.asarray(pts, dtype=float)
        x0, y0 = arr[:, 0], arr[:, 1]
        seg = np.hypot(np.diff(x0), np.diff(y0))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        lane_ok = bool(meta.get('lane_ok', False)) if meta else False
        if s[-1] < 1e-6:
            sr = np.array([0.0, 0.5])
            zr = np.zeros(2)
            return dict(s=sr, x=np.array([0.0, 0.5]), y=zr.copy(), heading=zr.copy(), kappa=zr.copy(),
                        length=0.5, degraded=False, lane_ok=lane_ok, edges=None, offset=zr)
        sr = np.arange(0.0, float(s[-1]) + 1e-6, 0.5)
        if sr.size < 2:
            sr = np.array([0.0, 0.5])
        xr = np.interp(sr, s, x0)
        yr = np.interp(sr, s, y0)
        # 路径点坐标保持精确不变；仅在求航向/曲率导数时对序列做边缘填充滑动平均，
        # 消除折线分段线性顶点处的曲率尖峰引起的速度曲线骤降。
        w5 = np.ones(5, dtype=float) / 5.0

        def _sm(a):
            if len(a) < 5:
                return np.asarray(a, float)
            return np.convolve(np.pad(a, (2, 2), mode='edge'), w5, mode='valid')

        dx = np.gradient(_sm(xr), sr)
        dy = np.gradient(_sm(yr), sr)
        hd = np.nan_to_num(np.unwrap(np.arctan2(dy, dx)), nan=0.0)
        hd_s = _sm(hd)
        dk = np.gradient(hd_s, sr)
        win = 5 if dk.size >= 5 else (int(dk.size) if int(dk.size) % 2 == 1 else max(1, int(dk.size) - 1))
        if win >= 3:
            w = np.ones(win, dtype=float)
            # 按窗口内有效样本数归一，等效端点截断平均，避免零填充拉低端点曲率
            kr = np.convolve(dk, w, mode='same') / np.convolve(np.ones_like(dk), w, mode='same')
        else:
            kr = dk
        kr = np.nan_to_num(kr, nan=0.0, posinf=0.0, neginf=0.0)
        return dict(s=sr, x=xr, y=yr, heading=hd, kappa=kr, length=float(sr[-1]),
                    degraded=False, lane_ok=lane_ok, edges=None, offset=np.zeros_like(sr))

    @staticmethod
    def _extend_ref_xy(ref, min_len):
        """参考路径弧长不足 min_len 时，沿末端航向直线外推（规划系 x 前、y 左）。"""
        s0 = np.asarray(ref['s'], dtype=float)
        x0 = np.asarray(ref['x'], dtype=float)
        y0 = np.asarray(ref['y'], dtype=float)
        hd0 = np.asarray(ref['heading'], dtype=float)
        if float(s0[-1]) >= float(min_len) - 1e-6:
            return s0, x0, y0, hd0
        ds_ext = np.arange(0.5, float(min_len) - float(s0[-1]) + 0.5 + 1e-6, 0.5)
        if ds_ext[-1] + float(s0[-1]) < float(min_len):
            ds_ext = np.concatenate([ds_ext, [float(min_len) - float(s0[-1])]])
        h_end = float(hd0[-1])
        s_e = np.concatenate([s0, s0[-1] + ds_ext])
        x_e = np.concatenate([x0, x0[-1] + ds_ext * math.cos(h_end)])
        y_e = np.concatenate([y0, y0[-1] + ds_ext * math.sin(h_end)])
        hd_e = np.concatenate([hd0, np.full(ds_ext.size, h_end)])
        return s_e, x_e, y_e, hd_e

    def _junction_path(self, ref, exit_pts, j_req):
        """生成自车 (0,0) 沿初始切向 (1,0) 平滑接入出口中心线的规划系路径。

        exit_pts 为规划系 [[x, y], ...]，点序必须从路口入口侧指向出口远端。
        先对出口折线连接点 J 的切向做三次 Hermite 衔接，再接 J 之后的出口折线，
        不足目标长度时沿末端切向延长，使速度剖面的末端减速点远离路口内部。
        """
        pts = np.asarray(exit_pts, dtype=float).reshape(-1, 2)
        pts = pts[np.isfinite(pts).all(axis=1)]
        # 剔除明显位于自车后方的点；剩余不足 2 点时保留原折线以防误删特殊出口几何
        fwd = pts[pts[:, 0] >= -5.0]
        if fwd.shape[0] >= 2:
            pts = fwd
        keep = [0]
        for i in range(1, pts.shape[0]):
            if math.hypot(pts[i, 0] - pts[keep[-1], 0], pts[i, 1] - pts[keep[-1], 1]) >= 1e-6:
                keep.append(i)
        pts = pts[keep]
        s_ep = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))])
        # 自车在当前规划系原点 (0,0)：先求原点在出口折线上的最近投影弧长，
        # 只在投影点前方短距离 d_blend 内做局部 Hermite 过渡，之后严格沿出口折线行驶。
        # 若从距路口 40~50 m 的远处直接 Hermite 到弯内连接点，长柄三次曲线会产生横向甩尾与伪曲率峰值。
        s_ego_proj = 0.0
        best_d2 = float('inf')
        for i in range(pts.shape[0] - 1):
            ax0, ay0 = float(pts[i, 0]), float(pts[i, 1])
            bx0, by0 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
            vx, vy = bx0 - ax0, by0 - ay0
            l2 = vx * vx + vy * vy
            u = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, (-ax0 * vx - ay0 * vy) / l2))
            cxp, cyp = ax0 + u * vx, ay0 + u * vy
            d2 = cxp * cxp + cyp * cyp
            if d2 < best_d2:
                best_d2 = d2
                s_ego_proj = float(s_ep[i] + u * (s_ep[i + 1] - s_ep[i]))
        d_blend = float(j_req.get('blend_len_m', 12.0))
        if j_req.get('join_s') is not None:
            s_j = float(np.clip(float(j_req['join_s']), s_ego_proj + 4.0, float(s_ep[-1])))
        else:
            s_j = float(min(s_ego_proj + d_blend, float(s_ep[-1])))
        jx = float(np.interp(s_j, s_ep, pts[:, 0]))
        jy = float(np.interp(s_j, s_ep, pts[:, 1]))
        # 连接点切向取前后各 2 m 的弦向并归一化，减小折线单段方向抖动
        s_b = max(0.0, s_j - 2.0)
        s_a = min(float(s_ep[-1]), s_j + 2.0)
        bx = float(np.interp(s_b, s_ep, pts[:, 0]))
        by = float(np.interp(s_b, s_ep, pts[:, 1]))
        ax = float(np.interp(s_a, s_ep, pts[:, 0]))
        ay = float(np.interp(s_a, s_ep, pts[:, 1]))
        tx, ty = ax - bx, ay - by
        nt = math.hypot(tx, ty)
        if nt < 1e-6:
            tx, ty = jx, jy
            nt = max(math.hypot(jx, jy), 1e-6)
        tx, ty = tx / nt, ty / nt

        # 三次 Hermite：P0=(0,0)、P1=J，切柄长度取弦长的 0.7 倍且不超过 9 m，避免长柄产生环路
        chord = math.hypot(jx, jy)
        l_mag = min(0.7 * max(chord, 2.0), 9.0)

        def hermite(u_arr):
            h00 = 2.0 * u_arr ** 3 - 3.0 * u_arr ** 2 + 1.0
            h10 = u_arr ** 3 - 2.0 * u_arr ** 2 + u_arr
            h01 = -2.0 * u_arr ** 3 + 3.0 * u_arr ** 2
            h11 = u_arr ** 3 - u_arr ** 2
            return h00 * 0.0 + h10 * l_mag + h01 * jx + h11 * l_mag * tx, \
                h00 * 0.0 + h10 * 0.0 + h01 * jy + h11 * l_mag * ty

        xe, ye = hermite(np.linspace(0.0, 1.0, 101))
        len_est = float(np.sum(np.hypot(np.diff(xe), np.diff(ye))))
        n_h = max(4, int(math.ceil(max(len_est, math.hypot(jx, jy)) / 0.25)))
        xh, yh = hermite(np.linspace(0.0, 1.0, n_h + 1))
        join_arc = float(np.sum(np.hypot(np.diff(xh), np.diff(yh))))

        after = s_ep > s_j + 1e-9
        x_cat = np.concatenate([xh[:-1], [jx], pts[after, 0]])
        y_cat = np.concatenate([yh[:-1], [jy], pts[after, 1]])
        s_cat = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_cat), np.diff(y_cat)))])
        target_len = max(50.0, join_arc + 40.0)

        k = int(np.searchsorted(s_cat, target_len, side='right'))
        k = max(1, min(k, int(s_cat.size)))
        x_out = [float(v) for v in x_cat[:k]]
        y_out = [float(v) for v in y_cat[:k]]
        s_now = float(s_cat[k - 1])
        if s_now < target_len - 1e-6:
            rem = target_len - s_now
            if k < int(s_cat.size):
                dx_n = float(x_cat[k] - x_out[-1])
                dy_n = float(y_cat[k] - y_out[-1])
            elif x_cat.size >= 2:
                dx_n = float(x_cat[-1] - x_cat[-2])
                dy_n = float(y_cat[-1] - y_cat[-2])
            else:
                dx_n, dy_n = 1.0, 0.0
            nd = max(math.hypot(dx_n, dy_n), 1e-6)
            x_out.append(x_out[-1] + rem * dx_n / nd)
            y_out.append(y_out[-1] + rem * dy_n / nd)
        path_j = self._reparam_xy(np.asarray(x_out, float), np.asarray(y_out, float),
                                  meta={'lane_ok': False})
        path_j['edges'] = None
        return path_j

    def _clearance_ok(self, ref, path):
        """车道内路径是否满足边界净宽。边界未知时只允许零偏移车道保持。"""
        if not ref.get('lane_ok'):
            return True, None
        e = ref.get('edges') or {}
        if e.get('single', True):
            if float(np.max(np.abs(path.get('offset', 0.0)))) > 1e-6:
                return False, 'single_side_boundary'
            return True, None
        half = 0.5 * float(e['width'])
        max_off = float(np.max(np.abs(path.get('offset', 0.0))))
        margin_lat = float(self.loc.get('ego_margin_lat', 0.20))
        if max_off + self.ego_half_w + margin_lat > half:
            return False, 'insufficient_width'
        return True, None

    # ------------------------------------------------------------ 障碍与停车距离
    def _object_box(self, o, t=0.0):
        """返回目标在当前规划系下的有向矩形参数 (cx, cy, yaw, hl, hw)。"""
        if int(o.get('confirm', 1)) == 0:
            h = max(0.8, 0.5 * math.hypot(o['L'], o['W'])) + 0.15
            return o['xf'], o['yl'], 0.0, h, h
        infl = min(0.15 * max(o['sigma_x'], o['sigma_y']), 0.25) + 0.05
        yaw = float(o.get('yaw_plan', 0.0))
        hl = 0.5 * o['L'] + infl
        hw = 0.5 * o['W'] + infl
        if not o.get('yaw_known', False):
            u = 0.10
            hw = max(hw, 0.5 * (o['L'] * math.sin(u) + o['W'] * math.cos(u)) + infl)
        moving = (o.get('motion_state', 0) == 2 and int(o.get('confirm', 1)) == 1)
        c, s = math.cos(self._pose_h), math.sin(self._pose_h)
        if moving:
            vxf = o['vwx'] * c + o['vwy'] * s
            vyl = -o['vwx'] * s + o['vwy'] * c
        else:
            vxf = vyl = 0.0
        if o.get('unknown_motion', False) and int(o.get('confirm', 1)) == 1:
            ta = min(max(t, 0.0), 1.0)
            extra = 0.15 * float((self.p.get('env') or {}).get('max_lat_acc_unknown', 1.5)) * ta * ta
            hl += extra
            hw += extra
        return o['xf'] + vxf * t, o['yl'] + vyl * t, yaw, hl, hw

    def _ego_box(self, px, py, hd):
        margin_lon = float(self.loc.get('ego_margin_lon', 0.25))
        margin_lat = float(self.loc.get('ego_margin_lat', 0.20))
        front = self.ego_half_len + margin_lon
        rear = self.rear_overhang + margin_lon
        d = 0.5 * (front - rear)
        cx = px + math.cos(hd) * d
        cy = py + math.sin(hd) * d
        return cx, cy, hd, 0.5 * (front + rear), self.ego_half_w + margin_lat

    def _objects_plan(self, bev, pose_now):
        """当前规划系下的目标（当前时刻预测），带规划系朝向。"""
        out = []
        self._pose_h = float(pose_now[2])
        for o in bev.objects:
            conf = float(o.get('confidence', 0.0))
            if int(o.get('confirm', 1)) == 0:
                if not o.get('risk', False):
                    continue
            else:
                # 长时间未见且置信度衰减到低值的轨迹不作为碰撞与停车依据；
                # 已确认运动目标允许按环境模型 coast_moving_s 短时外推跟车（避免遮挡期丢失前车而加速），
                # 静态/运动未知目标仍按原低置信度门限剔除。
                is_coast_mov = (int(o.get('motion_state', 0)) == 2 and int(o.get('confirm', 1)) == 1)
                if conf < 0.15 and float(o.get('age_s', 0.0)) > 0.25 and not is_coast_mov:
                    continue
            xf, yl = world_to_plan(pose_now, o['wx'], o['wy'])
            d = dict(o)
            d['xf'], d['yl'] = float(xf), float(yl)
            d['yaw_plan'] = float(o.get('yaw_w', 0.0)) - self._pose_h
            d['radius'] = 0.5 * math.hypot(o['L'], o['W'])
            out.append(d)
        return out

    def _object_blocks(self, objs, path, pose_now):
        """沿路径检查静态/风险目标造成的停车距离：返回 (s_stop, blocking_obj)。"""
        s = path['s']
        x, y, hd = path['x'], path['y'], path['heading']
        self._pose_h = float(pose_now[2])
        s_stop = None
        blk = None
        for o in objs:
            if o.get('confirm', 1) == 0 and not o.get('risk', False):
                continue
            if o.get('confirm', 1) == 0 and float(o.get('confidence', 1.0)) < 0.35:
                continue
            # 已确认运动目标按跟车/动态预测处理，不作为静态停车点
            if o.get('motion_state', 0) == 2 and o.get('confirm', 1) == 1:
                continue
            ocx, ocy, oyaw, ohl, ohw = self._object_box(o, 0.0)
            ext = math.hypot(ohl, ohw) + math.hypot(self.ego_half_len + self.rear_overhang, self.ego_half_w) + 2.0
            d2 = (x - ocx) ** 2 + (y - ocy) ** 2
            i_near = int(np.argmin(d2))
            if math.sqrt(d2[i_near]) > ext:
                continue
            lo = max(0, i_near - int(10.0 / 0.5))
            hi = min(len(s), i_near + int(16.0 / 0.5) + 1)
            for i in range(lo, hi):
                ecx, ecy, ehd, ehl, ehw = self._ego_box(x[i], y[i], hd[i])
                if obb_overlap((ecx, ecy), ehd, ehl, ehw, (ocx, ocy), oyaw, ohl, ohw):
                    s_c = max(0.0, float(s[i]) - self._stop_extra())
                    if s_stop is None or s_c < s_stop:
                        s_stop = s_c
                        blk = o
                    break
        return s_stop, blk

    def _stop_extra(self):
        return float(self.stopc.get('final_gap', 4.0))

    def _unknown_radial(self):
        env = dict(self.p.get('env') or {})
        return float(env.get('unknown_radial_speed', 1.5))

    # ------------------------------------------------------------ 速度曲线
    def _speed_profile(self, path, s_end, v_cap, v_cur, a_lat_max, a_dec, a_acc, jerk, k_err,
                       lead_cap=None):
        """在路径前 s_end 段构造速度曲线，末端速度 0。返回 dict。"""
        s = path['s']
        x, y, hd, kappa = path['x'], path['y'], path['heading'], path['kappa']
        if s_end <= 1e-6:
            return dict(s=np.zeros(1), x=x[:1], y=y[:1], heading=hd[:1], kappa=kappa[:1],
                        v=np.zeros(1), a=np.zeros(1), t=np.zeros(1), s_end=0.0,
                        feasible=False)
        s_end = min(float(s_end), float(s[-1]))
        if s_end < s[-1] - 1e-6:
            k_ok = int(np.searchsorted(s, s_end, side='left'))
            k_ok = max(1, min(len(s) - 1, k_ok))
            # 插入精确截断点
            sr = np.concatenate([s[:k_ok], [s_end]])
            xr = np.concatenate([x[:k_ok], [float(np.interp(s_end, s, x))]])
            yr = np.concatenate([y[:k_ok], [float(np.interp(s_end, s, y))]])
            hr = np.concatenate([hd[:k_ok], [float(np.interp(s_end, s, hd))]])
            kr = np.concatenate([kappa[:k_ok], [float(np.interp(s_end, s, kappa))]])
        else:
            sr, xr, yr, hr, kr = s.copy(), x, y, hd, kappa
        v_lim = np.full(len(sr), float(v_cap))
        if np.any(np.abs(kr) > 1e-6):
            v_curve = np.sqrt(a_lat_max / np.maximum(np.abs(kr) + k_err, 1e-4))
            v_lim = np.minimum(v_lim, v_curve)
        if lead_cap is not None:
            v_lim = np.minimum(v_lim, max(0.0, float(lead_cap)))
        ds = np.diff(sr)
        # 两类逆向约束分开：
        # 1) 曲率/前车速度上限的逆向传播使用较保守的弯前减速度，保证进入急弯前提前减速；
        # 2) 路径末端停车约束使用可选减速度 a_dec（舒适或按可用制动能力加大）。
        a_curve = float((self.p.get('curve') or {}).get('a_dec', 1.0))
        v = v_lim.copy()
        for i in range(len(sr) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(max(0.0, v[i + 1] ** 2 + 2.0 * a_curve * ds[i])))
        v_stop = np.zeros(len(sr))
        for i in range(len(sr) - 2, -1, -1):
            v_stop[i] = math.sqrt(max(0.0, v_stop[i + 1] ** 2 + 2.0 * a_dec * ds[i]))
        v = np.minimum(v, v_stop)
        # 记录不考虑“从当前车速加速”限制时的起点目标速度：供纵向控制器作为参考目标，
        # 避免参考速度随当前车速下沉形成负反馈，也保留弯前/停车逆向减速约束。
        v_tgt = float(v[0])
        # 顺向加速与加加速度
        v[0] = min(v[0], max(0.0, float(v_cur)))
        for i in range(len(sr) - 1):
            v_acc = math.sqrt(max(0.0, v[i] ** 2 + 2.0 * a_acc * ds[i]))
            v[i + 1] = min(v[i + 1], v_acc)
            # 加加速度限制：时间近似
            dt = ds[i] / max(0.5 * (v[i] + v[i + 1]), 0.5)
            v[i + 1] = min(v[i + 1], v[i] + jerk * dt)
        # 保持上方未受顺向加速/当前车速限制的起点目标速度 v_tgt：v_stop 已含末端停车逆向约束，
        # 不再用顺向可达峰值 max(v) 二次下压，避免车速偏低时参考速度随之下沉形成恢复负反馈。
        # 时间参数化
        t = np.zeros(len(sr))
        a = np.zeros(len(sr))
        for i in range(len(sr) - 1):
            vsum = v[i] + v[i + 1]
            dt = 2.0 * ds[i] / max(vsum, 0.05)
            t[i + 1] = t[i] + dt
            a[i] = (v[i + 1] ** 2 - v[i] ** 2) / (2.0 * max(ds[i], 1e-3))
        if len(sr) >= 2:
            a[-1] = a[-2]
        return dict(s=sr, x=xr, y=yr, heading=hr, kappa=kr, v=v, a=a, t=t,
                    s_end=float(s_end), feasible=True, v_tgt=v_tgt)

    # ------------------------------------------------------------ 候选检查
    def _check_candidate(self, name, path, s_end, v_cap, v_cur, objs, bev, pose_now,
                         traj_cfg, a_dec_override=None, motion=None):
        if motion is not None:
            return self._reachable_candidate(name, path, s_end, v_cap, v_cur, traj_cfg, motion)
        reasons = []
        # 停车可行性以可用制动减速度判定；舒适规划减速度不足时在轨迹内按实际需求加大减速度
        a_avail = float(self.ctrl_long.get('a_avail', 4.0))
        lag = self._lag_t()
        # 轨迹允许从当前速度加速到候选速度上限 v_cap；停车/减速曲线需按两者中的较高速度
        # 预留可达减速度，否则巡航接近路径末端时会因当前速度对应的需求减速度增大而提前降速。
        v_need = max(max(0.0, float(v_cur)), max(0.0, float(v_cap)))
        need = 0.0
        if s_end > v_need * lag + 0.05 and v_need > 0.05:
            need = (v_need * v_need) / (2.0 * max(s_end - v_need * lag, 0.1))
        elif v_need > 0.05:
            need = 1.0e3
        a_use = float(np.clip(max(traj_cfg['a_dec'], need * 1.02), traj_cfg['a_dec'], a_avail))
        if a_dec_override is not None:
            a_use = float(a_dec_override)
        traj = self._speed_profile(path, s_end, v_cap, v_cur, traj_cfg['a_lat_max'],
                                   a_use, traj_cfg['a_acc'], traj_cfg['jerk'],
                                   traj_cfg['k_err'])
        if not traj['feasible']:
            reasons.append('no_path_length')
        s_req = max(0.0, v_cur) * lag + (max(0.0, v_cur) ** 2) / (2.0 * a_avail)
        if s_end + 0.05 < s_req:
            reasons.append('insufficient_stop_distance')
        return traj, reasons

    def _reachable_candidate(self, name, path, s_end, v_cap, v_cur, cfg, motion, *, fast_only=False):
        if v_cur == 0.0 and v_cap == 0.0:
            # A stationary vehicle has a time horizon but no spatial extent.
            # Still check the full horizon against moving obstacles.
            zero = np.zeros(2)
            return dict(x=zero, y=zero, s=zero, heading=zero, kappa=zero, v=zero, a=zero,
                        t=np.array([0.0, float(self.loc.get('horizon_s', 5.0))]),
                        feasible=True, s_end=0.0, response='normal'), []
        source_s = path['s']
        end = min(float(s_end), float(source_s[-1]))
        # Avoid a tiny final interval and retain the exact stop boundary.
        knots = np.r_[source_s[source_s < end - 0.1], end]
        if end <= 1e-6 or len(knots) < 2:
            return {'feasible': False}, ['no_path_length']
        x, y = (np.interp(knots, source_s, path[key]) for key in ('x', 'y'))
        s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        kappa = path_curvature(x, y)
        turn_limit = float(self.loc.get('geometric_kappa_max', math.inf))
        previous = None
        history = motion['history']
        if name == 'lane_keep' and history is not None:
            previous = (np.interp(x, history['x'], history['v']), x <= history['x'][-1] - 3.0)
        brake = float(self.ctrl_long.get('a_avail', 4.0))
        limit = float(cfg['a_lat_max'])
        comfortable = min(brake, max(cfg['a_dec'], -motion['accel']))
        profile, response = None, 'normal'
        reason = 'turn_radius'
        if v_cap > 0.0 and np.max(np.abs(kappa)) <= turn_limit:
            profile, reason = reachable_speed(s, kappa, v_cur, motion['accel'], v_cap, limit,
                                              comfortable, cfg['a_acc'], cfg['jerk'],
                                              self._lag_t(), cfg['k_err'], previous)
        # A stop request defines the stopping point through the braking
        # profile. The end of the observed corridor is only an upper bound.
        if profile is None and v_cur > 0.0:
            attempts = [('fast', brake, None)]
            if v_cap == 0.0 and not fast_only:
                attempts.insert(0, ('normal', comfortable, cfg['jerk']))
            for response, decel, jerk in attempts:
                profile = braking_profile(v_cur, motion['accel'], self._lag_t(), decel, jerk,
                                          float(self.loc.get('dt_s', 0.1)), s)
                if profile is None:
                    reason = 'insufficient_stop_distance'
                    continue
                stop_s = profile.pop('s')
                stop_x, stop_y = np.interp(stop_s, s, x), np.interp(stop_s, s, y)
                stop_kappa = path_curvature(stop_x, stop_y)
                if np.max(np.abs(stop_kappa)) > turn_limit:
                    reason = 'turn_radius'
                elif np.any(profile['v'] ** 2 > curvature_speed_limit(stop_kappa, limit, cfg['k_err']) + 1e-7):
                    reason = 'stop_lateral_accel'
                else:
                    s, x, y, kappa = stop_s, stop_x, stop_y, stop_kappa
                    break
                profile = None
        if profile is None:
            return {'feasible': False}, [reason]
        n = len(profile['v'])
        heading = np.unwrap(np.arctan2(np.gradient(y, s), np.gradient(x, s)))
        return dict(profile, s=s[:n], x=x[:n], y=y[:n], heading=heading[:n], kappa=kappa[:n],
                    s_end=float(s[n-1]), feasible=True, response=response), []

    def _update_junction_progress(self, pose_now, j_req):
        """跟踪路口连接段：自车沿出口连接段行进，投影到出口折线的弧长 >= 35 m（已并入出口
        车道中段，远离路口中心）即判连接段驶过；该判定与 lane_snap 出口跟踪残差配合，由
        plan_node 判定 junction 请求 COMPLETED 并清意图，避免 ACTIVE 一直挂到下一个路口。"""
        if pose_now is None:
            return
        ep = j_req.get('exit_polyline')
        if ep is None:
            ep = j_req.get('exit_polyline_world')
        if ep is None:
            self._junction_exited = False
            self._junction_passed = False
            return
        try:
            arr = np.asarray(ep, dtype=float).reshape(-1, 2)
            arr = arr[np.isfinite(arr).all(axis=1)]
        except (TypeError, ValueError):
            self._junction_exited = False
            self._junction_passed = False
            return
        if arr.shape[0] < 2:
            self._junction_exited = False
            self._junction_passed = False
            return
        if j_req.get('exit_polyline') is None and j_req.get('exit_polyline_world') is not None:
            # 世界系折线按当前位姿转到规划系（此处兼容已转换到规划系的输入）
            arr = np.asarray([world_to_plan(pose_now, float(p[0]), float(p[1])) for p in arr], dtype=float)
        seg = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if float(s[-1]) < 40.0:
            self._junction_exited = False
            self._junction_passed = False
            return
        # 自车原点（规划系 (0,0)）在出口折线上的最近点弧长；>=35 m 表示车已越过连接段进入出口中段
        d2 = arr[:, 0] ** 2 + arr[:, 1] ** 2
        i_near = int(np.argmin(d2))
        s_proj = float(s[i_near])
        self._junction_exited = bool(s_proj >= 35.0)
        self._junction_passed = bool(self._junction_exited)

    def _lag_t(self):
        return float(self.stopc.get('lag_t', 0.5))

    def _precompute_obj_tracks(self, objs, horizon_s):
        n = int(math.floor(horizon_s / 0.1)) + 1
        ts = np.arange(n) * 0.1
        a_lat = float((self.p.get('env') or {}).get('max_lat_acc_unknown', 1.5))
        tracks = []
        for o in objs:
            if int(o.get('confirm', 1)) == 0 and not o.get('risk', False):
                continue
            cx0, cy0, yaw, hl, hw = self._object_box(o, 0.0)
            moving = (o.get('motion_state', 0) == 2 and int(o.get('confirm', 1)) == 1)
            c, s = math.cos(self._pose_h), math.sin(self._pose_h)
            if moving:
                vxf = o['vwx'] * c + o['vwy'] * s
                vyl = -o['vwx'] * s + o['vwy'] * c
            else:
                vxf = vyl = 0.0
            cxs = cx0 + vxf * ts
            cys = cy0 + vyl * ts
            if o.get('unknown_motion', False) and int(o.get('confirm', 1)) == 1:
                ta = np.clip(ts, 0.0, 1.0)
                extra = 0.15 * a_lat * ta * ta
                hls = hl + extra
                hws = hw + extra
            else:
                hls = np.full(n, hl)
                hws = np.full(n, hw)
            tracks.append(dict(id=int(o.get('id', 0)), cx=cxs, cy=cys, yaw=yaw,
                               cy_=math.cos(yaw), sy_=math.sin(yaw),
                               hl=hls, hw=hws, v=float(o.get('vwx', 0.0)),
                               st=int(o.get('motion_state', 0)),
                               conf=float(o.get('confidence', 0.0)),
                               x0=float(o['xf']), y0=float(o['yl'])))
        return tracks

    def _sweep_collision_plan(self, traj, objs_plan, pose_now, ts_horizon, traj_cfg):
        """在规划系内检查所有时刻的整车扫掠碰撞（有向矩形对矩形，使用预计算目标轨迹）。"""
        if not traj['feasible'] or len(traj['t']) == 0:
            return None
        t = traj['t']
        motion = 'response' in traj
        if t[-1] <= 1e-6 and not motion:
            return None
        ts = np.arange(0.0, (ts_horizon if motion else min(ts_horizon, float(t[-1]))) + 1e-6, 0.1)
        n = len(ts)
        ss = sample_motion(traj, ts)[0] if motion else np.interp(ts, t, traj['s'])
        xs = np.interp(ss, traj['s'], traj['x'])
        ys = np.interp(ss, traj['s'], traj['y'])
        hs = np.interp(ss, traj['s'], traj['heading'])
        boxes = [self._ego_box(xs[k], ys[k], hs[k]) for k in range(n)]
        ec = [math.cos(b[2]) for b in boxes]
        es = [math.sin(b[2]) for b in boxes]
        tracks = getattr(self, '_obj_tracks', None)
        if tracks is None:
            tracks = self._precompute_obj_tracks(objs_plan, ts_horizon)
        for tr in tracks:
            o = next((oo for oo in objs_plan if int(oo.get('id', 0)) == tr['id']), None)
            if o is None:
                continue
            c2 = tr['cy_']
            s2 = tr['sy_']
            ochl = tr['hl']
            ochw = tr['hw']
            ocx = tr['cx']
            ocy = tr['cy']
            for k in range(n):
                if k >= len(ocx):
                    break
                if _obb_cs(boxes[k][0], boxes[k][1], ec[k], es[k], boxes[k][3], boxes[k][4],
                           ocx[k], ocy[k], c2, s2, ochl[k], ochw[k]):
                    return 'obj%d@%.1fs(x%.1f,y%.1f,v%.1f,st%d,c%.2f)' % (
                        tr['id'], float(ts[k]), tr['x0'], tr['y0'], tr['v'], tr['st'], tr['conf'])
        return None

    # ------------------------------------------------------------ 主入口
    def _select_candidate(self, candidates, junction, cross):
        """按通行许可、代价和绕行方向滞回选择候选。"""
        self._last_candidates = candidates
        feasible = [c for c in candidates if c['feasible']]
        if isinstance(junction, dict) and junction:
            self.prev_bypass_side = 0
            turns = [c for c in feasible if c['name'].startswith('junction_')]
            if turns:
                return min(turns, key=lambda c: c['cost']), feasible
            # 路口请求受阻时，只允许停车。
            stops = [c for c in feasible if c['name'] == 'stop']
            return (stops[0] if stops else None), stops

        if isinstance(cross, dict) and cross and not any(
                c['name'] in ('bypass_cross', 'bypass_lane') for c in feasible):
            feasible = [c for c in feasible if c['name'] in ('lane_keep', 'stop')]
        if not feasible:
            return None, feasible

        feasible.sort(key=lambda c: c['cost'])
        chosen = feasible[0]
        if self.prev_bypass_side and chosen['name'].startswith('bypass_'):
            tag = 'bypass_L_' if self.prev_bypass_side > 0 else 'bypass_R_'
            previous = next((c for c in feasible if c['name'].startswith(tag)), None)
            if previous is not None and tag not in chosen['name'] and previous['cost'] - chosen['cost'] < 0.6:
                chosen = previous
        self.prev_bypass_side = 0
        if chosen['name'].startswith('bypass_'):
            self.prev_bypass_side = 1 if 'bypass_L_' in chosen['name'] else -1
        return chosen, feasible

    def plan(self, t_now_ns, pose_now, v_ego, yaw_rate, lane_snap, bev, intent, safety,
             risk_v_cap, mode_reasons, perception_period_s, *, ego_accel=None):
        intent = dict(intent or {})
        _lc_i = intent.get('lane_change')
        _j_i = intent.get('junction')
        _cr_i = intent.get('cross') or intent.get('bypass')
        maneuver_intent_active = bool((isinstance(_lc_i, dict) and _lc_i) or (isinstance(_j_i, dict) and _j_i)
                                      or (isinstance(_cr_i, dict) and _cr_i))
        # 近未知边界防蠕行/防起步加强策略仅在显式机动或显式 policy 开启时生效，默认巡航/停障保持基线口径不变
        strict_unk = bool(maneuver_intent_active or (intent.get('policy') or {}).get('strict_unknown_hold', False))
        self.n_plan += 1
        v_cur = max(0.0, float(v_ego))
        v_set = float(self.get_v_set())
        mode = int(safety.get('mode', 2))
        motion = None
        if ego_accel is not None and not maneuver_intent_active:
            history = self.trajectory_history.aligned(t_now_ns, pose_now)
            if history is not None and (history['mode'] != mode or mode != 0 or risk_v_cap is not None):
                history = None
            motion = dict(accel=float(ego_accel), history=history)
        allow_new = bool(safety.get('allow_new_behavior', mode == 0)) and mode == 0
        v_cap_mode = v_set * (1.0 if mode == 0 else (0.5 if mode == 1 else 0.0))
        if mode == 1:
            # 受限模式禁止起步和提高目标速度：目标速度不得超过当前车速
            v_cap_mode = min(v_cap_mode, v_cur)
        degraded_lane = bool(lane_snap and lane_snap.get('degraded', False))
        if not lane_snap or degraded_lane:
            v_cap_mode = min(v_cap_mode, float(self._lane_lost_v()))
        if risk_v_cap is not None:
            v_cap_mode = min(v_cap_mode, float(risk_v_cap))
        degraded_v = float(self._lane_lost_v())
        ref = self._reference_path(lane_snap, bev)
        if ref is None:
            ref = self._reference_path(None, bev)
        if motion is not None:
            current_y = ref['y']
            ref = dict(self._motion_path(ref, ref['x'],
                                        continuous_path(ref['x'], current_y, v_cur, yaw_rate, None)),
                       offset=np.zeros_like(ref['x']))
        ref, ref_guard_hit = self._guard_reference(ref, pose_now, t_now_ns,
                                                    maneuver_intent_active)

        # 空闲空间允许长度：沿路径逐位姿做整车有向矩形扫掠，扫掠区全部有未过期空闲证据才允许
        margin_lat = float(self.loc.get('ego_margin_lat', 0.20))
        margin_lon = float(self.loc.get('ego_margin_lon', 0.25))
        fa_unk_max = (int(self.loc.get('corridor_free_unk_cells_max', 0))
                      if not strict_unk and motion is None else 0)
        s_scan, block_kind = bev.free_along(
            ref['x'], ref['y'], self.ego_half_w, margin_lat,
            half_len=self.ego_half_len, margin_lon=margin_lon,
            rear_overhang=self.rear_overhang, unk_cells_max=fa_unk_max)
        conv = 0.0
        s_free_ref = max(0.0, s_scan - conv)
        s_path_end = ref['length']

        objs = self._objects_plan(bev, pose_now)
        self._obj_tracks = self._precompute_obj_tracks(objs, float(self.loc.get('horizon_s', 5.0)))
        # 参考路径上的静态/障碍停车距离
        s_obj, blk_obj = self._object_blocks(objs, ref, pose_now)
        # free_along 返回的 s_free_ref 是首次车身接触非空闲格时的放置原点弧长。
        # 有可见静态阻塞对象时停车点由 s_obj（已扣 final_gap）决定；无可见对象兜底时额外保留 final_gap 净距，
        # 避免车辆朝未知/残留占据边界继续蠕行至车身贴边。
        s_free_lim = float(s_free_ref)
        if motion is not None and block_kind != 'end':
            s_free_lim = max(0.0, s_free_lim - 0.5)
        if strict_unk and block_kind in ('occupied', 'unknown') and blk_obj is None:
            s_free_lim = max(0.0, float(s_free_ref) - float(self.stopc.get('final_gap', 4.0)))
        s_stop_ref = min(s_free_lim, s_obj if s_obj is not None else s_path_end)
        s_stop_ref = min(s_stop_ref, s_path_end)

        # 前车（在车道走廊内的运动目标）用于跟车速度上限
        lead = None
        for o in objs:
            if o.get('confirm', 1) == 0 and not o.get('risk', False):
                continue
            if o['xf'] <= 0.0:
                continue
            rel_y = o['yl'] - float(np.interp(min(o['xf'], ref['length']), ref['s'], ref['y']))
            if abs(rel_y) > float(self.follow.get('corridor_y', 1.75)):
                continue
            if o.get('motion_state', 0) == 2 and o.get('confirm', 1) == 1:
                if float(o['xf']) > float(self.follow.get('max_gap', 80.0)):
                    continue
                if lead is None or o['xf'] < lead['xf']:
                    lead = o

        traj_cfg = dict(a_lat_max=float(self.loc.get('a_lat_max', 1.74)),
                        a_dec=float(self.loc.get('a_dec', 1.5)),
                        a_acc=float(self.loc.get('a_acc_max', 1.8)),
                        jerk=float(self.loc.get('jerk_max', 2.5)),
                        k_err=float(self.loc.get('kappa_err_max', 0.004)))
        horizon_s = float(self.loc.get('horizon_s', 5.0))
        candidates = []
        stop_relax = bool(motion is None and not strict_unk and mode in (0, 1) and lane_snap is not None
                          and not lane_snap.get('degraded', False) and blk_obj is None
                          and block_kind in ('unknown', 'end') and float(s_free_ref) >= 6.0)

        def add_cand(name, path, s_end, v_cap, cost_base, permission='ALLOW', skip_clear=False,
                     a_dec_override=None):
            traj, reasons = self._check_candidate(name, path, s_end, v_cap, v_cur, objs, bev,
                                                  pose_now, traj_cfg,
                                                  a_dec_override=a_dec_override, motion=motion)
            # stop 为安全退路：其曲线已按可用最大减速度 a_avail 生成，剩余距离不足时仍须可执行全力制动，
            # 不能因 insufficient_stop_distance 把退路判为不可行而触发 no_stop_trajectory 误失效。
            # 非严格且存在有效车道与近场空闲证据时同样豁免距离/净宽误拒；无车道或无空闲证据时不豁免（保留 O5 撤销）。
            if motion is None and name == 'stop' and (strict_unk or stop_relax):
                reasons = [r for r in reasons if r != 'insufficient_stop_distance']
                if stop_relax:
                    reasons = [r for r in reasons if r != 'insufficient_width']
            if traj['feasible']:
                hit = self._sweep_collision_plan(traj, objs, pose_now, horizon_s, traj_cfg)
                if (hit is not None and motion is not None and name == 'stop'
                        and v_cur > 0.0 and traj['response'] == 'normal'):
                    # A crossing object can enter the comfortable stopping
                    # path. Recheck a shorter stop against the same tracks.
                    traj, reasons = self._reachable_candidate(name, path, s_end, 0.0, v_cur,
                                                               traj_cfg, motion, fast_only=True)
                    hit = self._sweep_collision_plan(traj, objs, pose_now, horizon_s, traj_cfg) \
                        if traj['feasible'] else None
                if hit is not None:
                    reasons.append('collision:%s' % hit)
            if not skip_clear:
                ok, why = self._clearance_ok(ref, path)
                if not ok:
                    reasons.append(why)
            feasible = traj['feasible'] and not reasons
            # 代价：偏离、进度损失、行为附加
            v_mean = float(np.mean(traj['v'])) if traj['feasible'] and len(traj['v']) else 0.0
            cost = cost_base + (1.0 - v_mean / max(v_set, 1e-3)) * 2.0
            candidates.append(dict(name=name, feasible=bool(feasible), reasons=reasons,
                                   cost=float(cost), traj=traj, path=path, permission=permission,
                                   s_end=float(traj.get('s_end', s_end)) if motion is not None else float(s_end)))
            return candidates[-1]

        # 1) 车道保持/直行
        v_ref_cap = v_cap_mode
        if ref['degraded']:
            v_ref_cap = min(v_ref_cap, degraded_v)
        lead_cap = None
        if lead is not None:
            gap = lead['xf'] - lead['radius'] - self.ego_half_len
            gap_des = float(self.follow.get('s0', 2.5)) + float(self.follow.get('T', 1.5)) * v_cur
            v_lead = float(lead.get('vwx', 0.0)) * math.cos(pose_now[2]) + float(lead.get('vwy', 0.0)) * math.sin(pose_now[2])
            lead_cap = max(0.0, v_lead + float(self.follow.get('kp_gap', 0.4)) * (gap - gap_des))
            v_ref_cap = min(v_ref_cap, lead_cap)
        if motion is not None:
            requested_hold = bool(intent.get('hold', False))
            if requested_hold:
                v_ref_cap = 0.0
                motion['history'] = None
            elif v_cur == 0.0 and block_kind != 'end' and s_free_ref < 2.5:
                v_ref_cap = 0.0
                motion['history'] = None
            history = motion['history']
            if history is not None and v_ref_cap < history['target'] - 0.5:
                motion['history'] = None
            if mode == 2:
                v_ref_cap = 0.0
            elif v_cur > 0.15 and self.trajectory_history.recovery_frames:
                v_ref_cap = min(v_ref_cap, v_cur)
        # 车道走廊内存在已确认运动前车（间距在 max_gap 内）即按跟车输出；前车更快时
        # 速度上限仍由本车设定速度决定，两者拉开超过 max_gap 后恢复车道保持。
        lead_binding = (lead is not None and lead_cap is not None)
        # 停车候选截断
        s_stop_all = max(0.0, s_stop_ref)
        # 由于 free_along 检查的是最终路径扫掠区，停车候选直接使用参考路径前 s_stop_all 段
        # 但若参考路径上的空闲不足，需要截断路径本身用于轨迹生成
        lk_base = add_cand('lane_keep', ref, min(s_stop_all, s_path_end), v_ref_cap, 0.0)
        if motion is not None and (requested_hold or (v_cur == 0.0 and v_ref_cap == 0.0)):
            lk_base['feasible'] = False
            lk_base['reasons'].append('external_hold' if requested_hold else 'zero_speed_limit')
        used_history = False
        if motion is not None and motion['history'] is not None:
            history = motion['history']
            # Use history for lateral continuity when the current lane is
            # supported and the old geometry fits inside its clearance.
            if (ref['lane_ok'] and not lane_snap.get('single_side') and not lane_snap.get('conflict')
                    and blk_obj is None):
                y = continuous_path(ref['x'], current_y, v_cur, yaw_rate, history)
                offset = y - ref['y']
                stable = dict(self._motion_path(ref, ref['x'], y), offset=offset)
                scan, block = bev.free_along(stable['x'], stable['y'], self.ego_half_w, margin_lat,
                                             half_len=self.ego_half_len, margin_lon=margin_lon,
                                             rear_overhang=self.rear_overhang)
                stable_end = min(s_stop_all, scan if block == 'end' else max(0.0, scan - 0.5))
                candidate = add_cand('lane_keep', stable, stable_end, v_ref_cap, 0.0)
                candidates.pop()
                if (candidate['feasible'] and candidate['traj']['response'] == 'normal'
                        and (not lk_base['feasible'] or lk_base['traj']['response'] == 'normal')):
                    lk_base = candidates[0] = candidate
                    used_history = True
        # 标线可靠而路面分割远端偶发缺口（3.4 表第 1 行）：仅当基线 lane_keep 不可行时进行救援，
        # 在非严格、非降级双边界车道保持下沿末端切向短外延参考测真实 free_along 边界并计算可停速度上限 v_vis。
        # 救援候选路径仍用原 ref；未知格不标空闲，原本可行的 lane_keep 与其他候选完全不变。
        need_lk_relax = not lk_base['feasible']
        cruise_cap_active = False
        if (motion is None and need_lk_relax and self.loc.get('cruise_vis_speed_cap', True) and not strict_unk and mode == 0
                and lane_snap is not None and not degraded_lane and not lane_snap.get('single_side', False)
                and not ref.get('degraded', False) and blk_obj is None and block_kind in ('unknown', 'end')):
            ref_m = self._extend_cruise_ref(ref, float(self.loc.get('cruise_ref_ext_m', 55.0)))
            s_scan_c, blk_c = bev.free_along(
                ref_m['x'], ref_m['y'], self.ego_half_w, margin_lat,
                half_len=self.ego_half_len, margin_lon=margin_lon, rear_overhang=self.rear_overhang)
            if blk_c in ('unknown', 'end'):
                s_free_c = max(0.0, float(s_scan_c))
                a_cap = float(self.loc.get('cruise_vis_a', self.ctrl_long.get('a_avail', 4.0)))
                lag_c = float(self.loc.get('cruise_vis_lag_s', self._lag_t()))
                if a_cap > 0.1:
                    v_vis = a_cap * (math.sqrt(lag_c * lag_c + 2.0 * s_free_c / a_cap) - lag_c)
                else:
                    v_vis = 0.0
                lk_new = add_cand('lane_keep', ref, min(s_stop_all, s_path_end),
                                  min(v_ref_cap, max(0.0, v_vis)), 0.0)
                candidates.pop()  # 先移除追加项，再决定是否替换槽位 0，保持候选列表长度与顺序不变
                # 可见性限速只补救停车距离不足，不改变车道净宽约束。
                lk_new['reasons'] = [r for r in lk_new['reasons']
                                     if r != 'insufficient_stop_distance']
                lk_new['feasible'] = bool(lk_new['traj'].get('feasible') and not lk_new['reasons'])
                v_mean_new = float(np.mean(lk_new['traj']['v'])) if lk_new['feasible'] and len(lk_new['traj']['v']) else 0.0
                lk_new['cost'] = float((1.0 - v_mean_new / max(v_set, 1e-3)) * 2.0)
                if lk_new['feasible']:
                    candidates[0] = lk_new
                    cruise_cap_active = True
        # 2) 车道内偏移与绕行返回（仅在双边界已知且净宽允许时；受限模式禁止新偏移与绕行）
        if lane_snap is not None and not lane_snap.get('single_side', False) and not lane_snap.get('degraded', False):
            widths = list(self.offc.get('half_widths', [0.5, 1.0]))
            if not allow_new:
                for side in (1, -1):
                    for amp in widths:
                        candidates.append(dict(
                            name='offset_%s_%.1f' % ('L' if side > 0 else 'R', amp),
                            feasible=False, reasons=['mode_limited'], cost=99.0, traj=None,
                            path=ref, permission='LIMITED', s_end=0.0))
                    if blk_obj is not None:
                        for amp in widths:
                            candidates.append(dict(
                                name='bypass_%s_%.1f' % ('L' if side > 0 else 'R', amp),
                                feasible=False, reasons=['mode_limited'], cost=99.0, traj=None,
                                path=ref, permission='LIMITED', s_end=0.0))
            else:
                x_start = float(self.offc.get('x_start', 6.0))
                x_trans = float(self.offc.get('x_transition', 15.0))
                return_gap = float(self.offc.get('return_after_gap', 8.0))
                for side in (1, -1):
                    for amp in widths:
                        o_amp = side * float(amp)
                        # 偏移并保持：用于避让或绕行
                        def off_fn(sv, a=o_amp, xs0=x_start, xt=x_trans):
                            return a * quintic((sv - xs0) / max(xt, 1e-3))
                        p = self._shift_path(ref, off_fn)
                        s_f, _ = bev.free_along(
                            p['x'], p['y'], self.ego_half_w, margin_lat,
                            half_len=self.ego_half_len, margin_lon=margin_lon,
                            rear_overhang=self.rear_overhang)
                        s_ok = max(0.0, min(s_f - conv, s_path_end))
                        add_cand('offset_%s_%.1f' % ('L' if side > 0 else 'R', amp), p, s_ok,
                                 v_ref_cap, 1.5 + 0.3 * amp)
                    # 绕行返回：在有障碍阻塞参考路径时尝试不同偏移档位
                    if blk_obj is not None:
                        blk_s = blk_obj['xf'] - self.ego_half_len
                        s0 = max(float(self.offc.get('x_start', 6.0)), blk_s - x_trans - 4.0)
                        s_ret = blk_obj['xf'] + blk_obj['radius'] + return_gap
                        for amp in widths:
                            oa = side * float(amp)

                            def off_ret(sv, a=oa, s0v=s0, sv_ret=s_ret, xt=x_trans):
                                up = quintic((sv - s0v) / max(xt, 1e-3))
                                dn = quintic((sv - sv_ret) / max(xt, 1e-3))
                                return a * (up - dn)
                            p = self._shift_path(ref, off_ret)
                            s_f, _ = bev.free_along(
                                p['x'], p['y'], self.ego_half_w, margin_lat,
                                half_len=self.ego_half_len, margin_lon=margin_lon,
                                rear_overhang=self.rear_overhang)
                            s_ok = max(0.0, min(s_f - conv, s_path_end))
                            add_cand('bypass_%s_%.1f' % ('L' if side > 0 else 'R', amp), p, s_ok,
                                     v_ref_cap, 2.0 + 0.4 * abs(oa))
        # 3) 换道候选：仅在明确请求时生成，单前视无侧后观测或受限模式一律拒绝
        lc_req = intent.get('lane_change')
        if not (isinstance(lc_req, dict) and lc_req):
            self._lc_prep = None
            self._lc_started = False
        if isinstance(lc_req, dict) and lc_req:
            direction = int(lc_req.get('dir', 0))
            rear_ok = bool(lc_req.get('rear_obs_available', False))
            width_t = float(lc_req.get('target_width')
                            or (lane_snap.get('width') if lane_snap else 3.5) or 3.5)
            amp = direction * width_t
            # 锚定原始车道中心线 lane_snap['y']（规划系 y 左正，相对当前自车位置）构造目标车道中心曲线：
            # target_curve(x) = y_lane(x) + amp。若直接叠加在已消除初始偏移的 ref 上，或随自车每帧从零重算，
            # 路径端点会随自车横移漂移，纯跟踪在移动参考系下出现稳态滞后。
            S_tot = max(75.0, float(ref.get('length', 0.0)))
            xs_b = np.arange(0.0, S_tot + 1e-6, 0.5)
            if lane_snap is not None and len(lane_snap.get('xs', [])) >= 4:
                y_lane = np.interp(xs_b, np.asarray(lane_snap['xs'], float),
                                   np.asarray(lane_snap['y'], float))
            else:
                y_lane = np.zeros_like(xs_b)
            target_curve = y_lane + amp
            # 剩余过渡长度：终点固定在目标车道中心，过渡弧长适中使预瞄点落在五次曲线有效弯曲段
            L = float(lc_req.get('lc_len_m') or float(np.clip(2.8 * max(v_cur, 2.0), 22.0, 40.0)))
            y_path = target_curve - float(target_curve[0]) * np.array(
                [1.0 - quintic(float(xv) / max(L, 1e-3)) for xv in xs_b])
            path_lc = self._reparam_xy(xs_b, y_path, meta={'lane_ok': ref.get('lane_ok', False)})
            s_raw_lc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs_b), np.diff(y_path)))])
            path_lc['offset'] = np.interp(path_lc['s'], s_raw_lc, y_path - y_lane)
            s_f, _ = bev.free_along(
                path_lc['x'], path_lc['y'], self.ego_half_w, margin_lat,
                half_len=self.ego_half_len, margin_lon=margin_lon,
                rear_overhang=self.rear_overhang)
            s_f = float(s_f)
            s_end = max(0.0, min(s_f, float(path_lc['length'])))
            c = add_cand('lane_change_%s' % ('L' if direction > 0 else 'R'), path_lc, s_end,
                         v_ref_cap, -1.0, permission='ALLOW', skip_clear=True)
            # 偏移达到 95% 幅值的弧长作为换道完成点，完成前走廊不足则禁止半途跨线刹停
            done_mask = np.abs(path_lc['offset']) >= 0.95 * abs(amp)
            if abs(amp) > 1e-6 and np.any(done_mask):
                s_lc_done = float(path_lc['s'][int(np.argmax(done_mask))])
            else:
                s_lc_done = float(min(L, path_lc['length']))

            def refuse_lc(reason):
                c['feasible'] = False
                if reason not in c['reasons']:
                    c['reasons'].append(reason)
                c['permission'] = 'REFUSE'

            if not allow_new:
                refuse_lc('mode_limited')
            if not rear_ok:
                refuse_lc('no_rear_observation')
            if lane_snap is None or lane_snap.get('single_side') or lane_snap.get('degraded'):
                refuse_lc('target_lane_unknown')
            gaps = lc_req.get('adj_gaps')
            if isinstance(gaps, dict):
                fg, rg = gaps.get('front'), gaps.get('rear')
                if fg is not None and float(fg) < float(self.lcc.get('safe_front_gap', 10.0)):
                    refuse_lc('target_front_gap_small')
                if rg is not None and float(rg) < float(self.lcc.get('safe_rear_gap', 8.0)):
                    refuse_lc('target_rear_gap_small')
            if s_f < s_lc_done + 2.0:
                refuse_lc('target_corridor_blocked')
            # 换道准备超时：间距/侧后条件在 prepare_max_s 内持续不满足则拒绝本次换道请求并锁存，
            # 防止车辆等待条件临时改善后在同一请求后期又自动换道。
            if not getattr(self, '_lc_started', False):
                if getattr(self, '_lc_prep', None) is None:
                    self._lc_prep = dict(t0=int(t_now_ns), failed=False)
                pm_s = float(self.lcc.get('prepare_max_s', 3.0))
                if (int(t_now_ns) - self._lc_prep['t0']) * 1e-9 > pm_s:
                    self._lc_prep['failed'] = True
                if self._lc_prep['failed']:
                    refuse_lc('prepare_timeout')
        elif lc_req:
            direction = int(lc_req.get('dir', 0))
            rear_ok = bool(lc_req.get('rear_obs_available', False))
            if not allow_new:
                candidates.append(dict(
                    name='lane_change_%s' % ('L' if direction > 0 else 'R'), feasible=False,
                    reasons=['mode_limited'], cost=99.0, traj=None, path=ref,
                    permission='REFUSE', s_end=0.0))
            else:
                amp = direction * (float(lane_snap.get('width', 3.5)) if lane_snap else 3.5)
                L = float(np.clip(float(self.lcc.get('lc_dist_base', 4.0)) * max(v_cur, 1.0),
                                  float(self.lcc.get('lc_dist_min', 20.0)),
                                  float(self.lcc.get('lc_dist_max', 75.0))))

                def off_lc(sv, a=amp, Lv=L):
                    return a * quintic(sv / max(Lv, 1e-3))
                p = self._shift_path(ref, off_lc)
                s_f, _ = bev.free_along(
                    p['x'], p['y'], self.ego_half_w, margin_lat,
                    half_len=self.ego_half_len, margin_lon=margin_lon,
                    rear_overhang=self.rear_overhang)
                s_ok = max(0.0, min(s_f - conv, s_path_end))
                c = add_cand('lane_change_%s' % ('L' if direction > 0 else 'R'), p, s_ok, v_ref_cap,
                             0.5, permission='ALLOW' if rear_ok else 'REFUSE', skip_clear=True)
                if not rear_ok:
                    c['feasible'] = False
                    c['reasons'].append('no_rear_observation')
                    c['permission'] = 'REFUSE'
                elif not bool(lane_snap and not lane_snap.get('single_side', False)
                              and not lane_snap.get('degraded', False)):
                    c['feasible'] = False
                    c['reasons'].append('target_lane_unknown')
                    c['permission'] = 'REFUSE'
        # 4) 路口转弯候选：需显式意图、出口、许可与正常模式，默认全部拒绝
        j_req = intent.get('junction')
        if not (isinstance(j_req, dict) and j_req):
            self._junction_started = False
            self._junction_passed = False
            self._junction_exited = False
            self._junction_s_accum = 0.0
            self._junction_prev_pose = None
            self._junction_phase = 'APPROACH'
        if self._junction_started and isinstance(j_req, dict) and j_req:
            self._update_junction_progress(pose_now, j_req)
        if isinstance(j_req, dict) and j_req:
            direction = str(j_req.get('dir', 'straight'))
            reasons = []
            # mode 1 禁止新进入路口；但已开始执行且许可仍有效的路口连接段不因入口标线冲突中途急刹退出（mode 2 仍禁止）
            allow_j = bool(allow_new) or (
                int(mode) == 1 and getattr(self, '_junction_started', False)
                and j_req.get('permit') is True and j_req.get('exit_available') is True)
            if not bool(self.jc.get('enabled', False)):
                reasons.append('junction_disabled')
            if j_req.get('permit') is not True:
                reasons.append('no_permission_evidence')
            if j_req.get('exit_available') is not True:
                reasons.append('no_junction_exit')
            if not allow_j:
                reasons.append('mode_limited')
            # 出口折线优先取规划系坐标；世界系坐标经当前位姿转到规划系（x 前、y 左）
            # 输入契约：exit_polyline 点序必须从路口入口侧指向出口远端
            exit_pts = None
            ep_raw = j_req.get('exit_polyline')
            wp_raw = j_req.get('exit_polyline_world')
            if ep_raw is not None:
                try:
                    ep = np.asarray(ep_raw, dtype=float)
                    if ep.ndim == 2 and ep.shape[1] >= 2 and ep.shape[0] >= 2:
                        ep = ep[:, :2]
                        exit_pts = ep[np.isfinite(ep).all(axis=1)]
                except (TypeError, ValueError):
                    exit_pts = None
            elif wp_raw is not None:
                conv_pts = []
                for p_w in wp_raw:
                    if len(p_w) >= 2 and math.isfinite(float(p_w[0])) and math.isfinite(float(p_w[1])):
                        px, py = world_to_plan(pose_now, float(p_w[0]), float(p_w[1]))
                        conv_pts.append((px, py))
                if len(conv_pts) >= 2:
                    exit_pts = np.asarray(conv_pts, dtype=float)
            if exit_pts is None or exit_pts.shape[0] < 2:
                reasons.append('no_junction_exit_path')
            if reasons:
                candidates.append(dict(
                    name='junction_%s' % direction, feasible=False, reasons=reasons,
                    cost=99.0, traj=None, path=ref,
                    permission='REFUSE', s_end=0.0))
            else:
                path_j = self._junction_path(ref, exit_pts, j_req)
                s_fj, bk_j = bev.free_along(
                    path_j['x'], path_j['y'], self.ego_half_w, margin_lat,
                    half_len=self.ego_half_len, margin_lon=margin_lon,
                    rear_overhang=self.rear_overhang)
                s_fj = float(s_fj)
                s_end = max(0.0, min(s_fj, float(path_j['length'])))
                k_peak = float(np.max(np.abs(path_j['kappa']))) if path_j['kappa'].size else 0.0
                v_curve_min = math.sqrt(traj_cfg['a_lat_max'] / max(k_peak, 1e-4))
                v_cap_j = min(v_ref_cap, v_curve_min)
                c = add_cand('junction_%s' % direction, path_j, s_end, v_cap_j, -1.0,
                             permission='ALLOW', skip_clear=True)
                # 仅物理占据走廊或近处无法通行判为出口受阻；远端因栅格未知截断交由限速/停障平滑减速
                if bk_j == 'occupied' or s_fj < 10.0:
                    c['feasible'] = False
                    if 'exit_path_blocked' not in c['reasons']:
                        c['reasons'].append('exit_path_blocked')
                    c['permission'] = 'REFUSE'
        elif j_req:
            direction = str(j_req.get('dir', 'straight'))
            allowed = (bool(self.jc.get('enabled', False)) and bool(j_req.get('permit', False))
                       and bool(j_req.get('exit_available', False)) and allow_new)
            reasons = []
            if not bool(self.jc.get('enabled', False)):
                reasons.append('junction_disabled')
            if not bool(j_req.get('permit', False)):
                reasons.append('no_permission_evidence')
            if not bool(j_req.get('exit_available', False)):
                reasons.append('no_junction_exit')
            if not allow_new:
                reasons.append('mode_limited')
            # 参考直行路径，仅用于记录几何草案与拒绝理由
            candidates.append(dict(name='junction_%s' % direction, feasible=False,
                                   reasons=reasons, cost=99.0, traj=None, path=ref,
                                   permission='ALLOW' if allowed else 'REFUSE', s_end=0.0))

        # 4b) 显式借道/绕行/跨界候选：仅由显式 cross/bypass intent 触发
        cr_req = intent.get('cross') or intent.get('bypass')
        if not (isinstance(cr_req, dict) and cr_req):
            self._cr_fixed = None
        if isinstance(cr_req, dict) and cr_req:
            # 在机动开始瞬间建立世界系固定锚线（原车道中心位置与方向），横向偏移曲线在锚线系一次算定后固定；
            # 后续每帧只把固定世界曲线转到当前规划系，不随 lane_snap 拟合抖动或自车位置漂移改变形状。
            if getattr(self, '_cr_fixed', None) is None:
                d_sign = 1.0 if float(cr_req.get('dir', 1)) >= 0.0 else -1.0
                if cr_req.get('amp') is not None:
                    amp_cr = d_sign * abs(float(cr_req['amp']))
                else:
                    amp_cr = d_sign * (0.35 if cr_req.get('cross_line', True) is False else 2.6)
                x_trans = max(4.0, float(cr_req.get('x_trans', 14.0)))
                return_gap = float(self.offc.get('return_after_gap', 8.0))
                if lane_snap is not None and len(lane_snap.get('xs', [])) >= 4:
                    y_c0 = float(np.interp(0.0, np.asarray(lane_snap['xs'], float), np.asarray(lane_snap['y'], float)))
                    yc = lane_snap.get('ycoef') or [0.0, 0.0, 0.0]
                    slope = float(2.0 * yc[0] * 6.0 + yc[1])
                    hd_lane = float(pose_now[2]) + math.atan(slope)
                else:
                    y_c0 = 0.0
                    hd_lane = float(pose_now[2])
                ax, ay = plan_to_world(pose_now, 0.0, y_c0)
                ca, sa = math.cos(hd_lane), math.sin(hd_lane)
                u_ego0 = (float(pose_now[0]) - ax) * ca + (float(pose_now[1]) - ay) * sa
                if blk_obj is not None and 'wx' in blk_obj and 'wy' in blk_obj:
                    u_obs_c = (float(blk_obj['wx']) - ax) * ca + (float(blk_obj['wy']) - ay) * sa
                    hl_obs = 0.5 * float(blk_obj.get('L', 4.5)) + 0.2
                elif s_obj is not None:
                    u_obs_c = u_ego0 + float(s_obj) + self.ego_half_len + 1.0
                    hl_obs = 0.8
                else:
                    u_obs_c = u_ego0 + 32.0
                    hl_obs = 2.4
                u_gap_front = max(5.0, (u_obs_c - hl_obs - self.ego_half_len) - u_ego0)
                if cr_req.get('s_begin') is not None and cr_req.get('x_trans') is not None:
                    # 显式指定几何参数（离线测试）：爬坡长度取 x_trans
                    s_begin = u_ego0 + float(cr_req['s_begin'])
                    x_up = x_trans
                else:
                    # 默认缓和平滑过渡：提前起步（锚线上 u_ego0+3 m），爬坡长度约 2.8*v（20~28 m），
                    # 避免 12 m 内横移 3 m 的大曲率短坡引起纯跟踪切弯与横向超调。
                    s_begin_rel = float(cr_req.get('s_begin', 3.0))
                    x_up_comf = float(np.clip(2.8 * max(v_cur, 4.0), 20.0, 28.0))
                    max_up_room = max(8.0, u_gap_front - s_begin_rel - 4.0)
                    x_up = min(x_up_comf, max_up_room)
                    s_begin = u_ego0 + s_begin_rel
                if cr_req.get('s_ret') is not None:
                    s_ret = u_ego0 + float(cr_req['s_ret'])
                elif blk_obj is not None:
                    s_ret = u_obs_c + hl_obs + min(return_gap, 5.0)
                else:
                    s_ret = s_begin + 26.0
                s_ret = max(s_ret, s_begin + x_up + 3.0)
                x_dn = min(x_trans, 12.0)
                u_end = min(u_ego0 + 62.0, max(s_ret + x_dn + 12.0, u_ego0 + 48.0))
                cross_line_flag = cr_req.get('cross_line') is True
                self._cr_fixed = dict(ax=float(ax), ay=float(ay), yaw=float(hd_lane),
                                      amp=float(amp_cr), s_begin=float(s_begin), x_up=float(x_up),
                                      s_ret=float(s_ret), x_dn=float(x_dn), u_end=float(u_end),
                                      cross_line_flag=bool(cross_line_flag))
            cf = self._cr_fixed
            ax, ay, hd_lane = cf['ax'], cf['ay'], cf['yaw']
            ca, sa = math.cos(hd_lane), math.sin(hd_lane)
            u_ego_now = (float(pose_now[0]) - ax) * ca + (float(pose_now[1]) - ay) * sa
            # 从自车当前锚线坐标 (u_ego, v_ego) 精确起步，在 L_b=14 m 内按五次权重平滑并入固定目标曲线 v_off(u)。
            # 不可在 u_ego+2 m 处截断后由原点硬连短弦，否则横向偏差 0.3 m 会产生十几度的人为初始切角。
            u_lo = max(0.0, u_ego_now)
            u_hi = max(u_lo + 6.0, float(cf['u_end']))
            u_arr = np.arange(u_lo, u_hi + 1e-6, 0.5)
            u1 = np.clip((u_arr - cf['s_begin']) / max(cf['x_up'], 1e-3), 0.0, 1.0)
            u2 = np.clip((u_arr - cf['s_ret']) / max(cf['x_dn'], 1e-3), 0.0, 1.0)
            q1 = u1 ** 3 * (10.0 + u1 * (-15.0 + 6.0 * u1))
            q2 = u2 ** 3 * (10.0 + u2 * (-15.0 + 6.0 * u2))
            v_off = cf['amp'] * (q1 - q2)
            v_ego_now = -(float(pose_now[0]) - ax) * sa + (float(pose_now[1]) - ay) * ca
            dv0 = float(v_ego_now - v_off[0])
            L_b = min(14.0, max(4.0, u_hi - u_lo))
            w_b = np.array([1.0 - quintic(float(uu - u_lo) / L_b) for uu in u_arr])
            v_path_a = v_off + dv0 * w_b
            pts_x, pts_y, pts_off = [], [], []
            for uu, vv in zip(u_arr, v_path_a):
                wx_a = ax + float(uu) * ca - float(vv) * sa
                wy_a = ay + float(uu) * sa + float(vv) * ca
                px_p, py_p = world_to_plan(pose_now, wx_a, wy_a)
                pts_x.append(float(px_p))
                pts_y.append(float(py_p))
                pts_off.append(float(vv))
            path_cr = self._reparam_xy(np.asarray(pts_x, float), np.asarray(pts_y, float),
                                       meta={'lane_ok': ref.get('lane_ok', False)})
            # 相对车道中心的横向偏移按累计弧长插值到重采样路径上
            xs_f = np.concatenate([[0.0], np.asarray(pts_x, float)])
            ys_f = np.concatenate([[0.0], np.asarray(pts_y, float)])
            s_f_arr = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs_f), np.diff(ys_f)))])[1:]
            path_cr['offset'] = np.interp(path_cr['s'], s_f_arr, np.asarray(v_path_a, float))

            lane_w = float(lane_snap.get('width', 3.5)) if lane_snap else 3.5
            if not math.isfinite(lane_w) or lane_w < 1.0:
                lane_w = 3.5
            max_off = abs(float(cf['amp']))
            is_cross = (max_off + self.ego_half_w + margin_lat > 0.5 * lane_w) or bool(cf['cross_line_flag'])
            cname = 'bypass_cross' if is_cross else 'bypass_lane'
            s_f, bk_cr = bev.free_along(
                path_cr['x'], path_cr['y'], self.ego_half_w, margin_lat,
                half_len=self.ego_half_len, margin_lon=margin_lon,
                rear_overhang=self.rear_overhang)
            s_f = float(s_f)
            self._cross_dbg = dict(s_f=round(s_f, 2), bk=bk_cr, u_ego=round(float(u_ego_now), 1),
                                   s_begin=round(cf['s_begin'], 1), s_ret=round(cf['s_ret'], 1),
                                   y_at=[round(float(np.interp(q, path_cr['s'], path_cr['y'])), 2)
                                         for q in (3.0, 8.0, 15.0, 25.0, 40.0)])
            s_end = max(0.0, min(s_f, float(path_cr['length'])))
            # 跨线候选由 permit 门控代替车道净宽检查；车道内候选仍执行净宽约束
            c = add_cand(cname, path_cr, s_end, v_ref_cap, -1.2, permission='ALLOW',
                         skip_clear=bool(is_cross))
            # 回正完成弧长取锚线上返回段终点 u = s_ret + x_dn 对应的路径弧长
            u_ret_done = min(float(cf['s_ret'] + cf['x_dn']), float(u_arr[-1]))
            s_returned = float(np.interp(u_ret_done, u_arr, s_f_arr))

            def refuse_cr(reason):
                c['feasible'] = False
                if reason not in c['reasons']:
                    c['reasons'].append(reason)
                c['permission'] = 'REFUSE'

            if is_cross and not bool(cr_req.get('permit', False)):
                refuse_cr('no_cross_permit')
            if not allow_new:
                refuse_cr('mode_limited')
            # 空闲边界若在回正完成前截断绕行段，禁止绕到一半被截停
            if s_f < s_returned - 0.5:
                refuse_cr('cross_path_blocked')
        # 5) 停车候选：按可用制动能力尽快停车（不驶向动态目标），作为安全退路
        a_avail = float(self.ctrl_long.get('a_avail', 4.0))
        s_stop_avail = max(0.0, v_cur) * self._lag_t() + (v_cur * v_cur) / (2.0 * a_avail) + 0.2
        s_end_stop = s_stop_all if motion is not None else max(0.1, min(s_stop_all, max(0.1, s_stop_avail)))
        stop = add_cand('stop', ref, s_end_stop, 0.0 if motion is not None else min(v_ref_cap, max(v_cur, 0.0) + 1.0), 50.0,
                        a_dec_override=a_avail, skip_clear=True)
        if (motion is not None and 'stop_lateral_accel' in stop['reasons'] and v_cur >= 2.0
                and ref['lane_ok'] and not lane_snap['single_side'] and not lane_snap['conflict']):
            # If the lane center requires an immediate steering change, try
            # holding measured curvature during braking within the same lane.
            curvature = yaw_rate / v_cur
            angle = curvature * ref['s']
            x = ref['s'] * np.sinc(angle / np.pi)
            y = 0.5 * curvature * ref['s'] ** 2 * np.sinc(angle / (2 * np.pi)) ** 2
            arc = self._motion_path(ref, x, y)
            scan, block = bev.free_along(x, y, self.ego_half_w, margin_lat, half_len=self.ego_half_len,
                                         margin_lon=margin_lon, rear_overhang=self.rear_overhang)
            arc_end = min(s_stop_all, scan if block == 'end' else max(0.0, scan - 0.5))
            alternative = add_cand('stop', arc, arc_end, 0.0, 50.0, skip_clear=True)
            if alternative['feasible']:
                traj = alternative['traj']
                center = np.interp(traj['x'], lane_snap['xs'], lane_snap['y'])
                offset = np.abs(traj['y'] - center)
                if (traj['x'][-1] > lane_snap['vis'] or np.any(np.diff(traj['x']) <= 0.0)
                        or np.max(offset) + self.ego_half_w + margin_lat > 0.5 * lane_snap['width']):
                    alternative['feasible'] = False
                    alternative['reasons'].append('braking_arc_outside_lane')
                else:
                    alternative['traj']['response'] = 'fast'
                    alternative['traj']['braking_arc'] = True

        chosen, feasible = self._select_candidate(candidates, j_req, cr_req)
        junction_permitted = chosen is not None and chosen['name'].startswith('junction_')
        exit_key = j_req.get('exit_key') if junction_permitted else None

        chosen_traj = chosen['traj'] if chosen is not None else None
        behavior = 'STOP'
        # 未知近界保持：车辆已低速/停住且前方未证空闲边界在 6 m 内时，不得向未知空间自行加速起步。
        # 障碍占据边界仍沿用原 2.5 m 门限，避免改变正常停障间距。
        unknown_hold = bool(strict_unk and block_kind == 'unknown' and s_free_ref < 6.0 and v_cur < 1.2)
        stop_near = bool((block_kind in ('occupied', 'unknown')
                          and s_free_ref < 2.5
                          and v_cur < float(self.stopc.get('hold_speed', 0.15))) or unknown_hold)
        if chosen is not None:
            nm = chosen['name']
            if nm.startswith('offset_'):
                behavior = 'OFFSET'
            elif nm.startswith('bypass_'):
                behavior = 'BYPASS'
            elif nm.startswith('lane_change_'):
                behavior = 'LANE_CHANGE'
                self._lc_started = True
            elif nm.startswith('junction_'):
                behavior = 'JUNCTION'
                self._junction_started = True
            elif nm == 'stop' or chosen['traj'].get('response') == 'fast':
                behavior = 'STOP'
            else:
                # 车道参考路径：实际静态障碍挡路，或未知/占据边界已缩短到可用停车距离以内时
                # 按停车处理；远处未知边界只由速度曲线约束提前减速，不提前切换到停障制动律。
                # 可见视距末端（block_kind='end'）属于正常巡航，不判为停车。
                s_avail_stop = (v_cur * self._lag_t()
                                + v_cur * v_cur / (2.0 * max(float(self.ctrl_long.get('a_avail', 4.0)), 0.1)))
                limited_by_block = (blk_obj is not None) or stop_near or (
                    block_kind in ('occupied', 'unknown') and (
                        s_free_ref < s_avail_stop + 1.0 or (strict_unk and s_stop_ref < s_path_end - 2.0)))
                if cruise_cap_active and chosen['name'] == 'lane_keep':
                    # 可见性速度上限 v_vis 已按真实空闲边界保证可停，避免重复切入 STOP 急停律
                    limited_by_block = bool(stop_near)
                if lead is not None and not (blk_obj is not None and
                                             blk_obj['xf'] < lead['xf']):
                    behavior = 'FOLLOW' if (limited_by_block or lead_binding) else 'LANE_KEEP'
                elif limited_by_block:
                    behavior = 'STOP'
                else:
                    behavior = 'LANE_KEEP'
        if chosen is None:
            permission = 'FAILED' if mode == 2 else 'REFUSE'
        elif mode == 2:
            permission = 'FAILED'
        elif mode == 1:
            permission = 'LIMITED'
        else:
            permission = chosen.get('permission', 'ALLOW')
        stop_feasible = any(c['name'] == 'stop' and c['feasible'] for c in candidates)
        reject_reasons = []
        for c in candidates:
            if not c['feasible']:
                reject_reasons.append('%s:%s' % (c['name'], ','.join(c['reasons']) or 'infeasible'))
        if not feasible:
            reject_reasons.append('no_feasible_candidate')

        # 限速来源记录：用于控制与试验核对 v_ref 受哪一项约束
        v_reasons = []
        if mode == 1:
            v_reasons.append('mode_limited')
        if ref['degraded']:
            v_reasons.append('lane_lost')
        if risk_v_cap is not None:
            v_reasons.append('risk_cap')
        if lead is not None and lead_cap is not None:
            v_reasons.append('lead')
        if behavior == 'STOP':
            v_reasons.append('stop')
        elif behavior == 'FOLLOW':
            v_reasons.append('follow')
        # 构造输出轨迹与参考速度
        out = self._export(chosen, chosen_traj, ref, behavior, permission, mode, safety,
                           reject_reasons, lead, blk_obj, v_cur, v_set, mode_reasons,
                           stop_feasible, lane_snap, objs, t_now_ns, v_reasons,
                           stop_near=stop_near)
        # 近处未知边界防加速：未证空闲边界在前方 12 m 内且候选非停车时，参考速度不得超过当前车速，
        # 防止短路径速度剖面把 v_tgt 抬到 3~4 m/s 而向未知区主动加速蠕行。
        if strict_unk and behavior != 'STOP' and block_kind == 'unknown' and s_free_ref < 12.0:
            out['v_ref'] = min(float(out['v_ref']), float(v_cur))
            out['v_ref_reason'] = (out.get('v_ref_reason') or '') + ',unknown_no_accel'
        out['diag'] = dict(s_scan=round(float(s_scan), 2), block_kind=block_kind,
                           s_free_ref=round(float(s_free_ref), 2),
                           s_obj=(None if s_obj is None else round(float(s_obj), 2)),
                           s_stop_ref=round(float(s_stop_ref), 2),
                           s_path_end=round(float(s_path_end), 2), conv=round(float(conv), 2),
                           n_objs=len(objs), n_cand=len(candidates),
                           n_feasible=sum(1 for c in candidates if c['feasible']))
        out['junction_permitted'] = bool(junction_permitted)
        out['exit_key'] = exit_key
        # 路口请求是否已生成/评估过 junction 候选（供 plan_node 区分"候选未出现在 reject_reasons"
        # 与"候选评估后被拒"）：有请求但候选生成前就被 mode 层拦下时仍为 False。
        out['junction_attempted'] = bool(isinstance(j_req, dict) and j_req
                                         and any(c['name'].startswith('junction_') for c in candidates))
        out['junction_done'] = bool(junction_permitted and self._junction_passed)
        out['junction_exited'] = bool(self._junction_exited)
        out['cross_permitted'] = bool(chosen is not None and chosen['name'] == 'bypass_cross')
        out['ref_continuity'] = dict(guarded=bool(ref_guard_hit), hits=int(self.ref_guard_hits))
        if motion is not None:
            out['hold'] = requested_hold and v_cur == 0.0 and permission in ('ALLOW', 'LIMITED')
            out['hold_requested'] = requested_hold
            if out['hold']:
                out['v_ref'] = 0.0
                out['has_a_ff'] = False
            out['continuity'] = dict(history=bool(used_history and chosen is lk_base),
                                     braking_arc=bool(chosen_traj and chosen_traj.get('braking_arc')),
                                     response=chosen_traj['response'] if chosen_traj is not None else 'unavailable',
                                     recovery_frames=self.trajectory_history.recovery_frames,
                                     target_speed_mps=float(v_ref_cap))
            if mode == 2:
                out['v_ref'] = 0.0
        self.last_plan = out
        return out

    @staticmethod
    def _motion_path(ref, x, y):
        s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        heading = np.unwrap(np.arctan2(np.gradient(y, s), np.gradient(x, s)))
        return dict(ref, s=s, x=x, y=y, heading=heading, kappa=path_curvature(x, y), length=float(s[-1]))

    def get_v_set(self):
        return self._v_set_override if hasattr(self, '_v_set_override') else self.v_set_default

    def set_v_set(self, v):
        self._v_set_override = float(v)

    def _lane_lost_v(self):
        p = dict(self.p)
        lane = dict(p.get('lane') or {})
        return float(lane.get('lost_v_max', 5.0))

    def _export(self, chosen, traj, ref, behavior, permission, mode, safety, reject_reasons,
                lead, blk_obj, v_cur, v_set, mode_reasons, stop_feasible, lane_snap, objs,
                t_now_ns, v_reasons=None, stop_near=False):
        if traj is None or not traj['feasible']:
            traj = dict(s=np.zeros(1), x=np.zeros(1), y=np.zeros(1), heading=np.zeros(1),
                        kappa=np.zeros(1), v=np.zeros(1), a=np.zeros(1), t=np.zeros(1),
                        s_end=0.0, feasible=False)
        # 时间采样
        ts = np.arange(0.0, max(float(self.loc.get('horizon_s', 5.0)), 0.1) + 1e-6,
                       float(self.loc.get('dt_s', 0.1)))
        tt = traj['t']
        if 'response' in traj:
            # Preserve the exact geometry knots used by the curvature
            # constraint. Time resampling of a polyline can amplify corners.
            count = min(len(tt), max(2, np.searchsorted(tt, ts[-1], side='right')))
            if chosen['name'] == 'stop' or traj['response'] == 'fast':
                count = len(tt)
            pts_t = tt[:count]
            ss = traj['s'][:count]
        elif len(tt) >= 2 and tt[-1] > 1e-6:
            pts_t = ts[ts <= tt[-1]]
            if pts_t.size == 0:
                pts_t = np.array([0.0])
            ss = np.interp(pts_t, tt, traj['s'])
        else:
            pts_t = np.array([0.0])
            ss = np.zeros(1)
        xs = np.interp(ss, traj['s'], traj['x'])
        ys = np.interp(ss, traj['s'], traj['y'])
        hs = np.interp(ss, traj['s'], traj['heading'])
        ks = np.interp(ss, traj['s'], traj['kappa'])
        if 'response' in traj:
            ks = path_curvature(xs, ys)
        vs = np.interp(ss, traj['s'], traj['v'])
        aa = np.interp(ss, traj['s'], traj['a'])
        # 轨迹速度在 t=0 等于当前车速；纵向控制器需要短时预瞄参考才能产生加速/提前减速，
        # 否则参考恒等于当前车速，车辆只能减速不能加速恢复到设定速度
        vp = min(float(self.loc.get('vref_preview_s', 0.5)), float(pts_t[-1]))
        v_ref = float(np.interp(vp, pts_t, vs)) if len(vs) else 0.0
        if 'response' in traj:
            v_ref = float(sample_motion(traj, np.array([vp]))[1][0])
        if behavior != 'STOP' and traj.get('v_tgt') is not None:
            # 巡航/跟车/弯道：采用满足曲率与前方约束的起点目标速度，使低于目标时能正常加速
            v_ref = float(traj['v_tgt'])
        a_ref = float(aa[0]) if len(aa) else 0.0
        if chosen is not None and chosen['name'] == 'stop' and mode == 2:
            v_ref = 0.0
        # 停车/保持状态判断
        hold = False
        s_rem = None
        gap = None
        gap_des = None
        a_ff = None
        a_min = float(self.ctrl_long.get('a_comfort_min', -2.4))
        emg = False
        state = 'LANE_KEEP'
        if behavior == 'FOLLOW':
            state = 'FOLLOW'
        elif behavior == 'STOP':
            state = 'STOP'
        auto_hold = 'response' not in traj
        if auto_hold and behavior != 'STOP' and v_ref <= 0.05 and v_cur < float(self.stopc.get('hold_speed', 0.15)):
            # 设定速度为 0 的停车窗（速度剖面 stop_go）或参考速度归零：进入保持，避免油门模型
            # 在零速仍有平衡油门造成蠕动
            hold = True
            v_ref = 0.0
        if behavior == 'STOP':
            stop_s = float(chosen['s_end']) if chosen is not None else 0.0
            s_rem = stop_s
            if auto_hold and s_rem <= 0.05 and v_cur < float(self.stopc.get('hold_speed', 0.15)):
                hold = True
            elif auto_hold and v_cur < float(self.stopc.get('hold_speed', 0.15)) and s_rem <= float(self.stopc.get('hold_margin', 0.9)):
                hold = True
            if stop_near and auto_hold:
                # 已停住且前方不足 2.5 m 即是未知/占据边界：保持停车，不向边界蠕动
                hold = True
                v_ref = 0.0
            if not hold:
                s_eff = max(s_rem - v_cur * self._lag_t(), 0.0)
                a_ff = -(v_cur * v_cur) / (2.0 * max(s_eff, 0.05))
                a_ff = float(np.clip(a_ff, float(self.ctrl_long.get('a_min', -5.0)), 0.0))
                a_min = float(self.ctrl_long.get('a_min', -5.0))
            if s_rem is not None and blk_obj is not None:
                gap = float(blk_obj['xf'] - blk_obj['radius'] - self.ego_half_len)
                gap_des = float(self.stopc.get('final_gap', 4.0))
        elif behavior == 'FOLLOW' and lead is not None:
            gap = float(lead['xf'] - lead['radius'] - self.ego_half_len)
            gap_des = float(self.follow.get('s0', 2.5)) + float(self.follow.get('T', 1.5)) * v_cur
        if safety.get('mode', 0) == 2:
            emg = True
            a_min = float(self.ctrl_long.get('a_min', -5.0))
            if hold:
                v_ref = 0.0
                a_ff = -(v_cur * v_cur) / (2.0 * max(0.5, 0.05))
        if 'response' in traj and not hold:
            a_ff = a_ref
            if traj['response'] == 'fast':
                a_min = float(self.ctrl_long.get('a_min', -5.0))
        # 参考车道拟合
        ycoef = [0.0, 0.0, 0.0]
        kappa_max = 0.0
        v_curve = 1e3
        if lane_snap is not None and lane_snap.get('ycoef'):
            ycoef = [float(v) for v in lane_snap['ycoef']]
        if 'response' in traj:
            kappa_max = float(np.max(np.abs(traj['kappa'])))
            v_curve = math.sqrt(float(self.loc.get('a_lat_max', 1.74)) / max(kappa_max, 1e-4))
        elif lane_snap is not None and lane_snap.get('ycoef'):
            k = np.abs(np.asarray(lane_snap.get('kappa', []), float))
            if k.size:
                kappa_max = float(np.max(k))
                v_curve = float(np.min(np.sqrt(float(self.loc.get('a_lat_max', 1.74)) / np.maximum(k, 1e-4))))
        curve_active = bool(v_curve < 1e3 and (v_ref - v_curve) > 0.2)
        if v_curve < 1e3 and v_ref > v_curve + 0.05 and (v_reasons is not None):
            v_reasons.append('curve')
        lat_target = 0.0
        if chosen is not None and chosen.get('path') is not None and chosen['path'].get('offset') is not None:
            pth = chosen['path']
            lat_target = float(np.interp(min(10.0, float(pth['s'][-1])), pth['s'], pth['offset']))
        target_kind = ''
        if lead is not None:
            target_kind = 'moving'
        if blk_obj is not None:
            target_kind = 'static'
        return dict(
            state=state, behavior=behavior, permission=permission, mode=int(mode),
            mode_reasons=','.join(mode_reasons or []), reject_reasons=';'.join(reject_reasons),
            v_ref=v_ref, v_set=v_set, v_curve=min(v_curve, 1e3), curve_active=curve_active,
            curve_fast=bool(behavior == 'JUNCTION'), kappa_max=kappa_max, ycoef=ycoef, perc=True,
            gap=(float('nan') if gap is None else gap),
            gap_des=(float('nan') if gap_des is None else gap_des),
            s_rem=(float('nan') if s_rem is None else s_rem),
            has_a_ff=(a_ff is not None), a_ff=(0.0 if a_ff is None else float(a_ff)),
            a_min=a_min, emg=emg, hold=hold, lat_target=lat_target,
            target_kind=target_kind,
            traj=dict(t=pts_t, x=xs, y=ys, heading=hs, kappa=ks, v=vs, a=aa),
            candidates=[dict(name=c['name'], feasible=c['feasible'], cost=c['cost'],
                             reasons=c['reasons'], permission=c.get('permission', 'ALLOW'))
                        for c in self._last_candidates] if hasattr(self, '_last_candidates') else [],
            stop_feasible=bool(stop_feasible),
            lane_ok=bool(lane_snap is not None),
            lane_conflict=bool(lane_snap and lane_snap.get('conflict', False)),
            lane_single=bool(lane_snap and lane_snap.get('single_side', False)),
            lane_degraded=bool(lane_snap and lane_snap.get('degraded', False)),
            traj_t_end=float(pts_t[-1]) if len(pts_t) else 0.0,
            v_ref_reason=','.join(v_reasons or []),
        )


def _obb_cs(c1x, c1y, c1c, c1s, hl1, hw1, c2x, c2y, c2c, c2s, hl2, hw2):
    """两个有向矩形相交检测（预先算好朝向余弦与正弦，减少三角函数调用）。"""
    dx, dy = c2x - c1x, c2y - c1y
    # 轴 1：x 方向 (c1c, c1s)
    r1 = hl1
    r2 = hl2 * abs(c2c * c1c + c2s * c1s) + hw2 * abs(-c2s * c1c + c2c * c1s)
    if abs(dx * c1c + dy * c1s) > r1 + r2:
        return False
    # 轴 1：y 方向 (-c1s, c1c)
    r2 = hl2 * abs(c2c * -c1s + c2s * c1c) + hw2 * abs(-c2s * -c1s + c2c * c1c)
    if abs(-dx * c1s + dy * c1c) > hw1 + r2:
        return False
    # 轴 2：x 方向 (c2c, c2s)
    r1 = hl1 * abs(c1c * c2c + c1s * c2s) + hw1 * abs(-c1s * c2c + c1c * c2s)
    if abs(dx * c2c + dy * c2s) > r1 + hl2:
        return False
    # 轴 2：y 方向 (-c2s, c2c)
    r1 = hl1 * abs(c1c * -c2s + c1s * c2c) + hw1 * abs(-c1s * -c2s + c1c * c2c)
    if abs(-dx * c2s + dy * c2c) > r1 + hw2:
        return False
    return True


def xf0_plan(o, pose_now):
    return world_to_plan(pose_now, o['wx'], o['wy'])


def vacuous_v(traj):
    return (not traj.get('feasible')) or len(traj.get('v', [])) == 0
