# -*- coding: utf-8 -*-
"""时序车道边界模型：持久边界 ID、运动补偿关联、多假设与中心线提取。

边界几何保存在局部固定系（世界系），关联与更新在观测时刻自车坐标系 ego（FLU：x 前、y 左）内进行；
规划系与 ego 同轴同向、原点取规划时刻自车，因此这里的“plan”坐标就是 ego 坐标。输入 Lane 消息
与 lanes_for_msg/confirmed_segments 输出也都是 ego FLU（x 沿道路前向、y 向左为正）。
只在历史与新观测有重叠支撑的范围内融合；新边界需连续独立观测确认，单帧偏移约一个
车道宽时保留两个假设，不取平均；中心线只在可见范围内定义，不把外推长度当成有效视距。
"""
import math

import numpy as np



class LaneModel:
    def __init__(self, cfg, *, fusion_alpha=None):
        c = dict(((cfg.get('plan') or {}).get('lane_model') or {}))
        self.assoc_lat = float(c.get('assoc_lat_m', 1.2))
        self.assoc_tan = float(c.get('assoc_tan', 0.35))
        self.overlap_min = float(c.get('overlap_min_m', 3.0))
        self.new_confirm = int(c.get('new_confirm', 2))
        self.max_age_s = float(c.get('max_age_s', 2.0))
        self.width_min = float(c.get('width_min', 2.5))
        self.width_max = float(c.get('width_max', 5.0))
        self.width_default = float(c.get('width_default', 3.5))
        self.fit_horizon = float(c.get('fit_horizon', 50.0))
        self.jump_lane = float(c.get('jump_lane_m', 2.2))
        # 边界未被新观测确认时，可见距离按该速率随失联时间缩短，避免把过期观测当作仍可见；
        # 默认 2.5 m/s 与 max_age_s=2.0 s 配合，使 2.4 s 短时双侧丢线不提前跌破停车所需参考长度
        self.vis_shrink_mps = float(c.get('vis_shrink_mps', 2.5))
        self.late_window_s = float(c.get('late_window_s', 0.3))
        # 观测异常保护与自适应融合：单帧整体偏移超过门限时不立即改写已确认车道几何，
        # 连续同向偏移达到确认帧数后才按较低权重逐步接受；正常观测按残差和置信度调整融合权重。
        self.obs_guard = bool(c.get('obs_guard', True))
        self.obs_reject_m = float(c.get('obs_reject_m', 0.45))
        self.obs_confirm_frames = max(1, int(c.get('obs_confirm_frames', 3)))
        self.adaptive_fusion = bool(c.get('adaptive_fusion', True))
        self.fusion_alpha_min = float(c.get('fusion_alpha_min', 0.20))
        self.geometry_spline = bool(c.get('geometry_spline', True))
        self.spline_max_ctrl = max(4, int(c.get('spline_max_ctrl', 24)))
        self.spline_spacing_m = max(3.0, float(c.get('spline_spacing_m', 6.0)))
        self.spline_reg = max(0.0, float(c.get('spline_reg', 0.35)))
        self.fusion_alpha = fusion_alpha
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.last_t = None
        self.last_ids = None
        self.last_selection_t = None
        self.id_switches = 0
        self.center_jumps = 0
        self.reject_new_frames = 0
        self.obs_rejects = 0
        self.innovations = []
        self.n_update = 0
        self.width_est = self.width_default
        self._center_world = None
        self._center_world_plan = None
        self._center_t = None
        self._last_c0 = None
        self._last_spline = False

    # ------------------------------------------------------------ 观测坐标转换
    @staticmethod
    def _obs_to_plan(lane):
        """单帧 ego FLU 折线 (x 前, y 左) -> 规划系（与 ego 同轴），按 x 升序并去重。"""
        x = np.asarray(lane.get('x', []), float)
        y = np.asarray(lane.get('y', []), float)
        if len(x) < 4:
            return None
        xf = x
        yl = y
        order = np.argsort(xf)
        xf, yl = xf[order], yl[order]
        keep = np.concatenate([[True], np.diff(xf) > 1e-3])
        xf, yl = xf[keep], yl[keep]
        if len(xf) < 4 or xf[-1] - xf[0] < 3.0:
            return None
        return xf, yl

    @staticmethod
    def _plan_to_world_pts(pose, xf, yl):
        X, Y, h = pose
        c, s = math.cos(h), math.sin(h)
        return np.stack([X + xf * c - yl * s, Y + xf * s + yl * c], axis=1)

    @staticmethod
    def _world_to_plan_pts(pose, pts):
        X, Y, h = pose
        c, s = math.cos(h), math.sin(h)
        dx = pts[:, 0] - X
        dy = pts[:, 1] - Y
        return np.stack([dx * c + dy * s, -dx * s + dy * c], axis=1)

    @staticmethod
    def _interp_at(pts, xs, extrap=False):
        y = np.interp(xs, pts[:, 0], pts[:, 1])
        if not extrap:
            bad = (xs < pts[0, 0]) | (xs > pts[-1, 0])
            y = np.where(bad, np.nan, y)
        return y

    # ------------------------------------------------------------ 更新
    def update(self, lanes, pose_obs, t_ns, frame_index=None):
        """lanes: 单帧车道线列表（ego FLU 折线：x 前、y 左）；pose_obs: 该帧曝光时刻位姿；t_ns: 曝光时刻。

        同一帧或重复时间戳直接忽略；短时迟到（后退不超过 late_window_s）忽略而不破坏状态；
        时间大幅倒退视为片段切换并复位。
        """
        if pose_obs is None:
            return
        t_i = int(t_ns)
        if self.last_t is not None:
            if t_i == self.last_t:
                return
            if t_i < self.last_t:
                if (self.last_t - t_i) * 1e-9 <= self.late_window_s:
                    return
                self.reset()
        dt = 0.0 if self.last_t is None else max(0.0, (t_i - self.last_t) * 1e-9)
        self.last_t = t_i
        self.n_update += 1
        obs = []
        for l in lanes or ():
            op = self._obs_to_plan(l)
            if op is None:
                continue
            xf, yl = op
            obs.append(dict(xf=xf, yl=yl, score=float(l.get('score', 0.0))))
        # 时间推进
        for tr in self.tracks:
            tr['missed_s'] += dt
            if tr['missed_s'] > 0:
                tr['quality'] = max(0.0, tr['quality'] * (1.0 - min(0.5, dt / 1.0)))
        used_tr = set()
        used_ob = set()
        pairs = []
        for oi, o in enumerate(obs):
            for tr in self.tracks:
                m = self._match_score(tr, pose_obs, o)
                if m is not None:
                    pairs.append((m[0], oi, tr['id']))
        pairs.sort(key=lambda p: p[0])
        for score, oi, tid in pairs:
            if oi in used_ob:
                continue
            tr = next(t for t in self.tracks if t['id'] == tid)
            if tid in used_tr:
                continue
            used_ob.add(oi)
            used_tr.add(tid)
            self._fuse(tr, obs[oi], pose_obs, t_ns, score)
        # 未匹配观测：先按近中截面残差续接既有边界（避免远端截面不稳定的同一线产生重复轨迹），
        # 仍无匹配则新建暂定假设
        for oi, o in enumerate(obs):
            if oi in used_ob:
                continue
            near_tr = None
            near_best = None
            for tr in self.tracks:
                if tr['id'] in used_tr:
                    continue
                nm = self._match_near(tr, pose_obs, o)
                if nm is not None and (near_best is None or nm < near_best):
                    near_best = nm
                    near_tr = tr
            if near_tr is not None:
                self._fuse(near_tr, o, pose_obs, t_ns, near_best or 0.0)
                used_tr.add(near_tr['id'])
                used_ob.add(oi)
                continue
            pts = self._plan_to_world_pts(pose_obs, o['xf'], o['yl'])
            self.tracks.append(dict(
                id=self.next_id, pts=pts, obs_x_max=float(o['xf'][-1]), quality=0.5,
                last_t=int(t_ns), first_t=int(t_ns), hits=1,
                confirmed=(self.new_confirm <= 1), missed_s=0.0, obs_count=1,
                first_observed_x=float(o['xf'][0]), reject_sign=0, reject_frames=0,
                jump_active=False))
            if self.fusion_alpha is not None:
                self.tracks[-1]['point_stamps'] = np.full(len(pts), t_i, dtype=np.int64)
            self.next_id += 1
        # 清除过期边界
        keep = []
        for tr in self.tracks:
            lim = self.max_age_s if tr['confirmed'] else min(self.max_age_s, 0.4)
            if tr['missed_s'] <= lim:
                keep.append(tr)
        self.tracks = keep
        if any((not tr['confirmed']) for tr in self.tracks):
            self.reject_new_frames += 1

    def _match_score(self, tr, pose_obs, o):
        pp = self._world_to_plan_pts(pose_obs, tr['pts'])
        order = np.argsort(pp[:, 0])
        pp = pp[order]
        lo = max(3.0, float(pp[0, 0]), float(o['xf'][0]))
        hi = min(self.fit_horizon, float(pp[-1, 0]), float(o['xf'][-1]))
        if hi - lo < self.overlap_min:
            return None
        xs = np.arange(lo, hi + 1e-6, 0.5)
        if xs.size < 4:
            return None
        yp = np.interp(xs, pp[:, 0], pp[:, 1])
        yo = np.interp(xs, o['xf'], o['yl'])
        diff = yo - yp
        # 原始折线远端噪声大，先做短窗平滑再比较切向，避免噪声斜率否决整条关联
        yp_s = _smooth(yp, 9)
        yo_s = _smooth(yo, 9)
        tan_p = np.gradient(yp_s, xs)
        tan_o = np.gradient(yo_s, xs)
        tan_mid = 0.5 * (tan_p + tan_o)
        lat = diff / np.sqrt(1.0 + tan_mid * tan_mid)
        # 按纵向距离加权：近处几何更可靠，远端不稳定不应否决整条边界关联
        w = 1.0 / (1.0 + (xs / 15.0) ** 2)
        w_sum = max(float(np.sum(w)), 1e-6)
        lat_rms = float(np.sqrt(np.sum(w * lat * lat) / w_sum))
        gate = self.assoc_lat + 0.15 * tr['missed_s']
        if lat_rms > gate:
            return None
        tan_diff = float(np.sqrt(np.sum(w * (tan_o - tan_p) ** 2) / w_sum))
        if tan_diff > self.assoc_tan:
            return None
        # 记录共同截面创新
        for xc in (5.0, 10.0, 20.0, 30.0):
            if lo <= xc <= hi:
                val = float(np.interp(xc, xs, lat))
                self.innovations.append((int(tr['id']), float(xc), val, int(self.last_t or 0)))
        return (lat_rms + 2.0 * tan_diff, tr['id'])

    def _match_near(self, tr, pose_obs, o):
        """近中截面残差续接：仅比较 20 m 以内重叠段横向差，用于远端形状不稳定时的同一线关联。"""
        pp = self._world_to_plan_pts(pose_obs, tr['pts'])
        order = np.argsort(pp[:, 0])
        pp = pp[order]
        lo = max(3.0, float(pp[0, 0]), float(o['xf'][0]))
        hi = min(20.0, float(pp[-1, 0]), float(o['xf'][-1]))
        if hi - lo < 2.0:
            return None
        xs = np.arange(lo, hi + 1e-6, 0.5)
        if xs.size < 3:
            return None
        yp = np.interp(xs, pp[:, 0], pp[:, 1])
        yo = np.interp(xs, o['xf'], o['yl'])
        diff = yo - yp
        rms = float(np.sqrt(np.mean(diff * diff)))
        if rms > 1.0:
            return None
        return rms

    def _fuse(self, tr, o, pose_obs, t_ns, score):
        pp = self._world_to_plan_pts(pose_obs, tr['pts'])
        order = np.argsort(pp[:, 0])
        pp = pp[order]
        # 保持 0.5 m 步长的统一网格：仅在重叠段融合；新观测远端直接采用；旧观测超出新观测
        # 可见范围的部分只保留几何、不作为可见
        g_lo = min(float(pp[0, 0]), float(o['xf'][0]))
        g_hi = max(float(pp[-1, 0]), float(o['xf'][-1]))
        xs = np.arange(g_lo, g_hi + 1e-6, 0.5)
        y_old = np.interp(xs, pp[:, 0], pp[:, 1], left=np.nan, right=np.nan)
        y_new = np.interp(xs, o['xf'], o['yl'], left=np.nan, right=np.nan)
        both = np.isfinite(y_old) & np.isfinite(y_new)
        # 重叠段残差：按近处权重计算新观测相对运动补偿后历史的整体偏移量。
        res_rms = 0.0
        res_mean = 0.0
        if bool(both.any()):
            xb = xs[both]
            db = y_new[both] - y_old[both]
            wb = 1.0 / (1.0 + (xb / 15.0) ** 2)
            wsum = max(float(np.sum(wb)), 1e-9)
            res_rms = float(np.sqrt(np.sum(wb * db * db) / wsum))
            res_mean = float(np.sum(wb * db) / wsum)
        # 异常整体偏移：已确认轨迹先保留原几何并等待后续帧确认；持续同向偏移达到确认帧数后
        # 转入 jump_active 低速收敛，避免每帧被拒导致真实道路变化永远无法跟入。
        if (self.obs_guard and self.fusion_alpha is None and tr['confirmed']
                and bool(both.any()) and res_rms > self.obs_reject_m):
            sign = 1 if res_mean >= 0.0 else -1
            if (tr.get('jump_active') and sign == int(tr.get('reject_sign', 0) or 0)):
                allow_jump = True
            else:
                tr['jump_active'] = False
                if sign == int(tr.get('reject_sign', 0) or 0):
                    tr['reject_frames'] = int(tr.get('reject_frames', 0)) + 1
                else:
                    tr['reject_sign'] = sign
                    tr['reject_frames'] = 1
                allow_jump = tr['reject_frames'] >= self.obs_confirm_frames
                if allow_jump:
                    tr['jump_active'] = True
            if not allow_jump:
                self.obs_rejects += 1
                return False
        else:
            if tr.get('jump_active') and res_rms <= self.obs_reject_m:
                tr['jump_active'] = False
            tr['reject_sign'] = 0
            tr['reject_frames'] = 0
        alpha = self.fusion_alpha
        if alpha is None:
            base = 0.65 if tr['hits'] >= 2 else 0.85
            if self.adaptive_fusion:
                ratio = min(1.0, res_rms / max(self.assoc_lat, 1e-3))
                factor = max(0.25, 1.0 - 0.75 * ratio * ratio)
                q = float(o.get('score', 0.0) or 0.0)
                if q > 0.0:
                    factor *= 0.6 + 0.4 * min(1.0, max(0.0, q))
                alpha = max(self.fusion_alpha_min, min(0.90, base * factor))
            else:
                alpha = base
        else:
            right = np.clip(np.searchsorted(pp[:, 0], xs), 1, len(pp) - 1)
            left = right - 1
            nearest = np.where(xs - pp[left, 0] <= pp[right, 0] - xs, left, right)
            previous_stamps = tr['point_stamps'][order][nearest]
            age_ns = int(t_ns) - previous_stamps
            # Avoid filling holes between surviving sections by interpolation.
            near_sample = np.abs(xs - pp[nearest, 0]) <= 0.35
            old_current = (age_ns <= round(self.max_age_s * 1e9)) & near_sample
            y_old = np.where(old_current, y_old, np.nan)
            both &= old_current
        y_base = np.where(np.isfinite(y_new), y_new, y_old)
        y = np.where(both, alpha * y_new + (1.0 - alpha) * y_old, y_base)
        ok = np.isfinite(y)
        if int(ok.sum()) < 4:
            return False
        pts = self._plan_to_world_pts(pose_obs, xs[ok], y[ok])
        tr['pts'] = pts
        if self.fusion_alpha is not None:
            tr['point_stamps'] = np.where(np.isfinite(y_new), int(t_ns), previous_stamps)[ok]
        tr['obs_x_max'] = min(self.fit_horizon, float(o['xf'][-1]))
        tr['last_t'] = int(t_ns)
        tr['hits'] += 1
        tr['obs_count'] += 1
        tr['missed_s'] = 0.0
        tr['quality'] = float(min(1.0, tr['quality'] + 0.25 * (1.0 - tr['quality'])))
        if not tr['confirmed'] and tr['hits'] >= self.new_confirm:
            tr['confirmed'] = True
        return True

    # ------------------------------------------------------------ 当前时刻快照
    def _active_in_plan(self, pose_now, t_now_ns):
        out = []
        for tr in self.tracks:
            pp = self._world_to_plan_pts(pose_now, tr['pts'])
            order = np.argsort(pp[:, 0])
            pp = pp[order]
            # 可信段上界取融合轨迹远端在当前 ego 系（x 前 y 左）的投影（不被单帧远端锚点跳动通过 obs_x_max 直接下压）；
            # 龄期收缩使用温和的 vis_shrink_mps（默认 2.5 m/s），避免 12 m/s 叠加自车前行造成丢线 2 s 内收敛到 6 m。
            vis = float(max(0.0, min(self.fit_horizon, float(pp[-1, 0])) - self.vis_shrink_mps * float(tr.get('missed_s', 0.0))))
            out.append(dict(track=tr, pts=pp, vis=vis))
        return out

    def _degraded_snapshot(self, pose_now, t_now_ns):
        """边界长时间未更新或缺失时，用上次中心线按当前位姿传播，可见距离随时间龄期缩短。"""
        if self._center_world is None or len(self._center_world) < 4:
            return None
        age = 0.0
        if t_now_ns is not None and self._center_t is not None:
            age = max(0.0, (int(t_now_ns) - self._center_t) * 1e-9)
        if age > self.max_age_s:
            return None
        pp = self._world_to_plan_pts(pose_now, self._center_world)
        order = np.argsort(pp[:, 0])
        pp = pp[order]
        x_lo = max(1.5, float(pp[0, 0]))
        x_hi = min(self.fit_horizon, float(pp[-1, 0]) - self.vis_shrink_mps * age)
        if x_hi - x_lo < 4.0:
            return None
        xs = np.arange(x_lo, x_hi + 1e-6, 0.5)
        if xs.size < 4:
            return None
        yc = np.interp(xs, pp[:, 0], pp[:, 1])
        yc_s = _smooth(yc, 5)
        kappa = _curvature_arc(xs, yc_s, win=2.5)
        ycoef = None
        if xs.size >= 6:
            w = 1.0 / (1.0 + xs / 15.0)
            try:
                ycoef = [float(v) for v in np.polyfit(xs, yc_s, 2, w=w)]
            except Exception:
                ycoef = None
        return dict(
            xs=xs, y=y_safe(yc_s), ycoef=ycoef, kappa=kappa, vis=float(xs[-1]),
            width=float(self.width_est), single_side=True, conflict=False,
            boundary_ids=[], x_hi=float(xs[-1]), x_lo=float(xs[0]), degraded=True)

    def _predict_center_y(self, pose_now, x_ref):
        """上一帧中心线按自车运动传播到当前规划系，在 x_ref 处的横向位置。"""
        self._center_world_plan = None
        if self._center_world is None or len(self._center_world) < 4:
            return None
        pp = self._world_to_plan_pts(pose_now, self._center_world)
        order = np.argsort(pp[:, 0])
        pp = pp[order]
        self._center_world_plan = pp
        if x_ref < pp[0, 0] - 1.0 or x_ref > pp[-1, 0]:
            return None
        return float(np.interp(x_ref, pp[:, 0], pp[:, 1]))

    def snapshot(self, pose_now, t_now_ns=None):
        """当前 ego 系（规划系同轴：x 前、y 左）下的边界与中心线。当前边界不可用时退化到上次中心线传播。"""
        snap = self._snapshot_active(pose_now, t_now_ns)
        if snap is not None:
            return snap
        return self._degraded_snapshot(pose_now, t_now_ns)

    def _center_geometry(self, xs, yc):
        """对中心线做平滑、三次 B 样条拟合和曲率计算。

        默认用三次 B 样条得到二阶连续的几何并解析求曲率；拟合失败或明显偏离观测时退回
        原 5 点滑动平均与弧长三点外接圆曲率。返回 (y, kappa, fitted)。
        """
        yc_s = _smooth(yc, 5)
        kappa = _curvature_arc(xs, yc_s, win=2.5)
        if (not self.geometry_spline or len(xs) < 8 or float(xs[-1] - xs[0]) < 6.0):
            return yc_s, kappa, False
        try:
            y_fit, k_fit = _cubic_bspline_geometry(
                xs, np.asarray(yc, float), max_ctrl=self.spline_max_ctrl,
                spacing=self.spline_spacing_m, reg=self.spline_reg)
        except Exception:
            return yc_s, kappa, False
        if (not np.isfinite(y_fit).all() or not np.isfinite(k_fit).all()
                or float(np.max(np.abs(y_fit - yc_s))) > 0.6):
            return yc_s, kappa, False
        return y_fit, k_fit, True

    def _snapshot_active(self, pose_now, t_now_ns=None):
        """当前 ego 系（规划系同轴：x 前、y 左）下的边界与中心线。无可用边界返回 None。

        不以左右排序分类边界：任意两条在共同可见段宽度一致的边界构成候选车道，
        选择中心线最接近运动补偿预测中心（首帧取最接近自车）的一对；无成对边界时按
        预测中心所在侧做单侧补齐。这样在弯道、车道内偏驶或车骑线时不会因近处 y 变号
        丢边或切换车道。
        """
        if not self.tracks:
            return None
        act = self._active_in_plan(pose_now, t_now_ns)
        conf = [a for a in act if a['track']['confirmed']]
        pool = conf if conf else act
        cands = []
        for a in pool:
            pp, vis = a['pts'], a['vis']
            if vis < 4.0:
                continue
            m = pp[:, 0] <= vis + 1e-6
            pp = pp[m]
            if len(pp) < 4:
                continue
            x_ref = min(max(4.0, float(pp[0, 0])), float(pp[-1, 0]))
            y_ref = float(np.interp(x_ref, pp[:, 0], pp[:, 1]))
            cands.append(dict(a=a, pts=pp, vis=vis, x_ref=x_ref, y_ref=y_ref))
        if not cands:
            return None
        x_ref_pred = float(np.median([c['x_ref'] for c in cands]))
        y_pred = self._predict_center_y(pose_now, x_ref_pred)
        # 1) 枚举所有宽度一致的边界对；只保留包住参考中心（预测中心或自车横向 0）的对，
        #    避免只有同侧多条边界时把相邻车道误当成自车所在车道
        pairs = []
        target_ref = y_pred if y_pred is not None else 0.0
        margin = 1.2 if y_pred is not None else 0.8
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                ci, cj = cands[i], cands[j]
                w = self._pair_width(ci, cj)
                if w is None or not (self.width_min <= w <= self.width_max):
                    continue
                xr = max(ci['x_ref'], cj['x_ref'])
                if xr > min(ci['vis'], cj['vis']):
                    xr = min(ci['vis'], cj['vis'])
                yi_ref = float(np.interp(xr, ci['pts'][:, 0], ci['pts'][:, 1]))
                yj_ref = float(np.interp(xr, cj['pts'][:, 0], cj['pts'][:, 1]))
                if min(yi_ref, yj_ref) > target_ref + margin or max(yi_ref, yj_ref) < target_ref - margin:
                    continue
                yc_ref = 0.5 * (yi_ref + yj_ref)
                # 已有运动补偿预测中心时不允许在相邻车道之间跳变（车道身份保持）
                if y_pred is not None and abs(yc_ref - y_pred) > 1.8:
                    continue
                cost = abs(yc_ref - target_ref) + 0.1 * abs(w - self.width_est)
                pairs.append(dict(i=i, j=j, w=float(w), yc_ref=yc_ref, cost=cost))
        pair = None
        conflict = False
        if pairs:
            pairs.sort(key=lambda p: p['cost'])
            best = pairs[0]
            # 两个竞争假设中心相差较大且代价接近时标记冲突
            for other in pairs[1:]:
                if (abs(other['yc_ref'] - best['yc_ref']) > 2.0
                        and other['cost'] - best['cost'] < 1.0):
                    conflict = True
                    break
            ci, cj = cands[best['i']], cands[best['j']]
            # 以共同可见的近处截面横向位置确定左右，构造中心线
            xr = max(ci['x_ref'], cj['x_ref'])
            if xr > min(ci['vis'], cj['vis']):
                xr = min(ci['vis'], cj['vis'])
            yi = float(np.interp(xr, ci['pts'][:, 0], ci['pts'][:, 1]))
            yj = float(np.interp(xr, cj['pts'][:, 0], cj['pts'][:, 1]))
            if yi >= yj:
                L, R = ci, cj
            else:
                L, R = cj, ci
            x_hi = min(self.fit_horizon, L['vis'], R['vis'])
            xs = np.arange(1.5, x_hi + 1e-6, 0.5)
            if xs.size >= 4:
                yl = np.interp(xs, L['pts'][:, 0], L['pts'][:, 1])
                yr = np.interp(xs, R['pts'][:, 0], R['pts'][:, 1])
                yc = 0.5 * (yl + yr)
                chosen = [L['a'], R['a']]
                width = best['w']
                vis = float(x_hi)
                pair = dict(L=L, R=R)
            else:
                pair = None
        if pair is None:
            # 2) 单侧补齐：按预测中心（或自车）确定边界所在侧，保持与历史中心一致
            target = y_pred if y_pred is not None else 0.0
            side = min(cands, key=lambda c: min(abs(c['y_ref'] - target - 0.5 * self.width_est),
                                                abs(c['y_ref'] - target + 0.5 * self.width_est)))
            xs = np.arange(1.5, min(self.fit_horizon, side['vis']) + 1e-6, 0.5)
            if xs.size < 4:
                return None
            yb = np.interp(xs, side['pts'][:, 0], side['pts'][:, 1])
            sign = 1.0 if (side['y_ref'] - target) > 0.0 else -1.0
            yc = yb - sign * 0.5 * self.width_est
            ppc = self._center_world_plan
            consistent_hist = False
            if y_pred is not None and ppc is not None and len(ppc) >= 2:
                xc_chk = min(10.0, float(xs[-1]), float(ppc[-1, 0]))
                if xc_chk >= max(float(xs[0]), float(ppc[0, 0])) - 1e-6:
                    yp_c = float(np.interp(xc_chk, ppc[:, 0], ppc[:, 1]))
                    yc_c = float(np.interp(xc_chk, xs, yc))
                    consistent_hist = abs(yc_c - yp_c) <= 1.2
            # 多车道存在多条平行边界时，若单侧补齐中心与历史预测中心一致（残差<=1.2 m）不构成车道候选冲突；
            # 冷启动无历史参考的多候选歧义或与预测中心矛盾时仍保留冲突标记进入受限模式
            if not consistent_hist:
                conflict = conflict or len(cands) >= 2
            if (y_pred is not None and abs(float(yc[0]) - y_pred) > 2.0
                    and self._center_world_plan is not None):
                # 剩余单边界与预测中心矛盾较大：不能借其跳到另一车道，改为保持预测中心
                ppc = self._center_world_plan
                x_hi = min(self.fit_horizon, float(ppc[-1, 0]))
                xs = np.arange(1.5, x_hi + 1e-6, 0.5)
                if xs.size < 4:
                    return None
                yc = np.interp(xs, ppc[:, 0], ppc[:, 1])
                vis = float(x_hi)
            else:
                vis = float(side['vis'])
            chosen = [side['a']]
            width = self.width_est
            single = True
        else:
            single = False
        # 宽度估计时序平滑：单帧窄配对宽度突降不直接拉低供净宽检查与单侧补齐的参考宽度
        self.width_est = float(np.clip(0.75 * self.width_est + 0.25 * float(width),
                                       self.width_min, self.width_max))
        width_out = float(self.width_est)
        # 参考中心线限制在 BEV 横向范围内（留出扫掠半径余量），避免急弯远端横向偏移
        # 超出可行驶栅格后把路径末端误判为未知空间。
        y_lim = 29.0
        if len(xs) > 6:
            over = np.nonzero(np.abs(yc) > y_lim)[0]
            if over.size and int(over[0]) >= 4:
                kcut = int(over[0])
                xs, yc = xs[:kcut], yc[:kcut]
                vis = min(float(vis), float(xs[-1]))
        # 平滑与曲率：只对可见段计算，可见段外不延伸。默认三次 B 样条给出二阶连续几何，
        # 解析曲率降低滑动平均和二阶差分带来的噪点；拟合失败时退回弧长三点外接圆曲率。
        yc_s, kappa, spline_used = self._center_geometry(xs, yc)
        self._last_spline = bool(spline_used)
        ids = [c['track']['id'] for c in chosen]
        if self.last_ids is not None:
            # 选中的主边界 ID 变化且旧边界仍存在 → 记一次 ID 切换
            prev = set(self.last_ids)
            cur = set(ids)
            if cur != prev and any(t['id'] in prev for t in self.tracks):
                self.id_switches += 1
        # 中心线跳变计数（两假设并存时中心线在相邻快照间跳一个车道宽）
        c0 = float(yc[0]) if len(yc) else 0.0
        if self.last_ids is not None and self.last_ids != ids:
            prev_c0 = self._last_c0 if self._last_c0 is not None else c0
            if abs(c0 - prev_c0) > self.jump_lane * 0.8:
                self.center_jumps += 1
        self._last_c0 = c0
        self.last_ids = ids
        self._center_world = self._plan_to_world_pts(pose_now, xs, yc_s)
        self._center_t = (max(int(t.get('last_t', 0) or 0) for t in self.tracks)
                          if self.tracks else self.last_t)
        # 主参考二次拟合（供消息与对照，可见范围外不用于外推限速）
        ycoef = None
        if xs.size >= 6:
            w = 1.0 / (1.0 + xs / 15.0)
            try:
                ycoef = [float(v) for v in np.polyfit(xs, yc_s, 2, w=w)]
            except Exception:
                ycoef = None
        return dict(
            xs=xs, y=y_safe(yc_s), ycoef=ycoef, kappa=kappa, vis=float(vis),
            width=width_out, single_side=bool(single),
            conflict=bool(conflict), boundary_ids=ids, degraded=False,
            x_hi=float(xs[-1]), x_lo=float(xs[0]))

    def _pair_width(self, L, R):
        lo = max(3.0, float(L['pts'][0, 0]), float(R['pts'][0, 0]))
        hi_full = min(self.fit_horizon, L['vis'], R['vis'])
        # 宽度一致性只在近中距离检查：弯道中平行边界的横向间距随纵向距离按曲率自然展宽
        hi = min(hi_full, 32.0)
        if hi - lo < 3.0:
            hi = hi_full
        if hi - lo < 3.0:
            return None
        xs = np.arange(lo, hi + 1e-6, 0.5)
        if xs.size < 4:
            return None
        w = np.abs(np.interp(xs, L['pts'][:, 0], L['pts'][:, 1])
                   - np.interp(xs, R['pts'][:, 0], R['pts'][:, 1]))
        # 用分位数排除局部噪声，不因单帧标准差否决成对边界
        w_med = float(np.median(w))
        lo_w, hi_w = np.percentile(w, [10, 90])
        if hi_w - lo_w > 2.6:
            return None
        return w_med

    def lanes_for_msg(self, pose_now, t_now_ns=None):
        """当前时刻 ego FLU 信息：供规划节点发布带 ID 的车道消息（x 前、y 左）。"""
        out = []
        if not self.tracks:
            return out
        for a in self._active_in_plan(pose_now, t_now_ns):
            tr = a['track']
            pp = a['pts']
            m = (pp[:, 0] >= 0.0) & (pp[:, 0] <= a['vis'] + 0.5)
            pp = pp[m]
            if len(pp) < 4:
                continue
            xs = np.arange(1.0, float(a['vis']) + 1e-6, 0.5)
            if xs.size < 4:
                continue
            yl = np.interp(xs, pp[:, 0], pp[:, 1])
            # 输出 ego FLU 折线：x 为前向、y 为左向（规划系与 ego 同轴）；side 近段 y>0 为左边界
            out.append(dict(score=float(tr['quality']), x=[float(v) for v in xs],
                            y=[float(v) for v in yl], lane_id=int(tr['id']),
                            side=1 if float(np.mean(yl[:min(20, len(yl))])) > 0 else 2,
                            vis_y_max=float(a['vis']), quality=float(tr['quality']),
                            extrapolated=bool(tr['missed_s'] > 0)))
        return out

    def confirmed_segments(self, pose_now, t_now_ns):
        """Observed and held sections with independent ages on the lane polyline."""
        out = []
        now = int(t_now_ns)
        max_age_ns = round(self.max_age_s * 1e9)
        for tr in self.tracks:
            if not tr['confirmed']:
                continue
            points = self._world_to_plan_pts(pose_now, tr['pts'])
            order = np.argsort(points[:, 0])
            points = points[order]
            forward, left = points.T
            point_stamps = tr.get('point_stamps')
            ages = (now - point_stamps[order] if point_stamps is not None
                    else np.full(len(points), now - tr['last_t'], dtype=np.int64))
            supported = (forward >= 0.0) & (forward <= self.fit_horizon) & (ages <= max_age_ns)
            adjacent = np.linalg.norm(np.diff(points, axis=0), axis=1) <= 1.2
            # Use 0 for gaps, 1 for current support, and 2 for held geometry.
            edges = np.where(supported[:-1] & supported[1:] & adjacent,
                             np.where((ages[:-1] == 0) & (ages[1:] == 0), 1, 2), 0)
            splits = np.r_[0, np.flatnonzero(np.diff(edges)) + 1, len(edges)]
            for start, end in zip(splits[:-1], splits[1:]):
                if start == end or edges[start] == 0:
                    continue
                sl = slice(start, end + 1)
                # ego FLU：x 前向、y 左向
                out.append(dict(x=forward[sl].tolist(), y=left[sl].tolist(),
                                lane_id=tr['id'], extrapolated=bool(edges[start] == 2)))
        return out

    def stats(self):
        d = dict(n_update=self.n_update, id_switches=self.id_switches,
                 center_jumps=self.center_jumps, reject_new_frames=self.reject_new_frames,
                 obs_rejects=self.obs_rejects, geometry_spline=bool(getattr(self, '_last_spline', False)),
                 n_tracks=len(self.tracks))
        if self.innovations:
            for xc in (5.0, 10.0, 20.0, 30.0):
                v = [abs(it[2]) for it in self.innovations if abs(it[1] - xc) < 1e-6]
                if v:
                    d['innov%d_p50' % int(xc)] = float(np.percentile(v, 50))
                    d['innov%d_p95' % int(xc)] = float(np.percentile(v, 95))
                    d['innov%d_n' % int(xc)] = len(v)
        return d


def y_safe(y):
    return np.nan_to_num(np.asarray(y, float), nan=0.0)


def _smooth(y, win):
    y = np.asarray(y, float)
    if len(y) < win or win <= 1:
        return y
    k = np.ones(win) / float(win)
    pad = np.concatenate([np.full(win // 2, y[0]), y, np.full(win // 2, y[-1])])
    return np.convolve(pad, k, mode='valid')[:len(y)]


def _curvature_arc(x, y, win=2.5):
    """按弧长窗口三点外接圆估计曲率，首尾窗口用最近有效内部值替代。

    高斜率与远端融合残差会让二阶差分产生远大于真实曲率的尖峰；弧长三点法对圆弧精确，
    且排除首尾 win 范围，避免把路径端点噪声误判成急弯限速。
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    k = np.zeros(n)
    if n < 5:
        return k
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 2.0 * win + 0.5:
        return _curvature_x(x, y)
    sa = np.clip(s - win, s[0], s[-1])
    sc = np.clip(s + win, s[0], s[-1])
    xa = np.interp(sa, s, x)
    ya = np.interp(sa, s, y)
    xc = np.interp(sc, s, x)
    yc = np.interp(sc, s, y)
    cross = (x - xa) * (yc - ya) - (y - ya) * (xc - xa)
    ab = np.hypot(x - xa, y - ya)
    bc = np.hypot(xc - x, yc - y)
    ca = np.hypot(xc - xa, yc - ya)
    den = ab * bc * ca
    valid = (s >= s[0] + win) & (s <= s[-1] - win) & (den > 1e-6)
    if not valid.any():
        return _curvature_x(x, y)
    k[valid] = 2.0 * cross[valid] / den[valid]
    iv = np.nonzero(valid)[0]
    k[:iv[0]] = k[iv[0]]
    k[iv[-1] + 1:] = k[iv[-1]]
    return _median1d(_smooth(k, 3), 7)


def _median1d(y, win):
    y = np.asarray(y, float)
    if len(y) < win or win <= 1:
        return y
    pad = np.pad(y, (win // 2, win - 1 - win // 2), mode='edge')
    return np.array([np.median(pad[i:i + win]) for i in range(len(y))], float)


def _curvature_x(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 5:
        return np.zeros(len(x))
    dy = np.gradient(y, x)
    d2 = np.gradient(dy, x)
    return d2 / np.power(1.0 + dy * dy, 1.5)


def _cubic_bspline_geometry(x, y, *, max_ctrl=24, spacing=6.0, reg=0.35):
    """用三次 B 样条拟合中心线 y(x)，返回同采样点的 y 与解析曲率。

    采用夹持均匀节点、最小二乘加二阶差分正则，并做一次 Huber 迭代降低离群点影响；
    对拟合出的曲线直接求一、二阶导数计算曲率，避免差分曲率受离散点噪声放大。
    """
    from scipy.interpolate import BSpline
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 8:
        return y.copy(), np.zeros_like(y)
    span = float(x[-1] - x[0])
    if span < 6.0:
        return y.copy(), np.zeros_like(y)
    n_ctrl = int(np.clip(int(math.ceil(span / max(spacing, 1.0))) + 3, 4, max_ctrl))
    n_int = max(0, n_ctrl - 4)
    interior = np.linspace(0.0, 1.0, n_int + 2)[1:-1] if n_int > 0 else np.array([])
    knots = np.r_[np.zeros(4), interior, np.ones(4)]
    t = np.clip((x - x[0]) / span, 0.0, 1.0)
    eye = np.eye(n_ctrl)
    basis = BSpline(knots, eye, 3, extrapolate=True)
    B = basis(t)
    if B.shape != (len(x), n_ctrl):
        return y.copy(), np.zeros_like(y)
    D2 = np.diff(eye, 2, axis=0) if n_ctrl >= 3 else np.zeros((0, n_ctrl))
    reg_mat = reg * (D2.T @ D2) if D2.size else np.zeros((n_ctrl, n_ctrl))
    w = np.ones(len(x))
    ctrl = np.zeros(n_ctrl)
    for _ in range(2):
        Bw = B * w[:, None]
        A = Bw.T @ B + reg_mat + 1e-8 * eye
        rhs = Bw.T @ y
        try:
            ctrl = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            return y.copy(), np.zeros_like(y)
        resid = y - B @ ctrl
        delta = 0.12
        w = np.where(np.abs(resid) <= delta, 1.0,
                     delta / np.maximum(np.abs(resid), 1e-9))
    spline = BSpline(knots, ctrl, 3, extrapolate=True)
    y_fit = spline(t)
    dy = spline.derivative(1)(t) / span
    d2 = spline.derivative(2)(t) / (span * span)
    kappa = d2 / np.power(1.0 + dy * dy, 1.5)
    kappa = np.nan_to_num(kappa, nan=0.0, posinf=0.0, neginf=0.0)
    # 端点 2.5 m 使用最近内部曲率，避免夹持边界二阶导数受端点拟合误差放大。
    if span >= 7.0:
        valid = np.nonzero((x >= x[0] + 2.5) & (x <= x[-1] - 2.5))[0]
        if valid.size:
            kappa[:valid[0]] = kappa[valid[0]]
            kappa[valid[-1] + 1:] = kappa[valid[-1]]
    return y_fit, kappa
