# -*- coding: utf-8 -*-
"""局部时序环境模型：目标状态与不确定性、静态记忆、滚动 BEV 与未知空间。

- 目标：按观测时间更新，世界系位移判静止，短历史判运动未知；预测时位置协方差随时间增大；
  未再观测不等于移走，静止或运动未知的目标消失后进入静态记忆，只有新的独立空闲观测
  （可行驶分割的有效空闲格）覆盖其占据区才释放。
- 占据与路面：占据来自目标与静态记忆；路面来自可行驶分割；两者冲突时占据优先；
  未被观测覆盖的格子保持未知，不作为空闲。
- 可行驶观测保留最近 2 s 的多帧，按观测时间排序填入当前 ego 栅格，不修改原始观测时间。

坐标：输入 Object3D/Lane/BevGrid 都是 ego FLU（x 前、y 左，原点后轴中心地面投影）；世界系 X 东、Y 北。
规划系与 ego 同轴同向、原点取当前规划时刻自车，规划栅格 BEVState 的行=x 前、列=y 左；
BevGrid 栅格同为行=x 前（ix）、列=y 左（iy），行优先 i = ix*ny + iy。
"""
import collections
import math

import cv2
import numpy as np

from ..localization.ego_odometry import world_to_plan, plan_to_world
from ..common.bev_grid import BEVGrid
from ..common.geometry import BEV, rect_mask, vel_ego_to_world

# 规划系（= 当前自车 ego，FLU）滚动栅格：x 前 [-5,70]，y 左 [-32,32]，0.25 m（纵向覆盖高速停车视距，横向覆盖急弯）
# 数组 shape (GNX, GNY)：行 ix 对应 x 前、列 iy 对应 y 左。
GX0 = -5.0
GX1, GY0, GY1, GRES = BEV["x_max"], BEV["y_min"], BEV["y_max"], BEV["res"]
GNX = int(round((GX1 - GX0) / GRES))
GNY = int(round((GY1 - GY0) / GRES))


class BEVState(BEVGrid):
    """某一时刻当前规划系（与 ego 同轴，x 前 y 左）下的栅格与目标预测。"""

    def __init__(self, ego_half_len=3.898, ego_half_w=1.082, rear_overhang=0.893, blind_front=4.0):
        super().__init__(GX0, GY0, GRES, GNX, GNY, ego_half_len, ego_half_w,
                         rear_overhang, blind_front)
        self.visible = np.zeros((GNX, GNY), dtype=bool)
        self.drivable = np.zeros((GNX, GNY), dtype=np.float32)
        self.occupancy = np.zeros((GNX, GNY), dtype=bool)        # 全部目标与静态记忆
        self.occupancy_static = np.zeros((GNX, GNY), dtype=bool)  # 静态障碍，用于空闲证据
        self.free = np.zeros((GNX, GNY), dtype=bool)
        self.objects = []          # 当前时刻世界系预测目标
        self.static_memory = []    # 当前时刻静态记忆（世界系）
        self.t_now = 0
        self.pose_now = (0.0, 0.0, 0.0)
        self.obs_age_s = float('nan')


class EnvModel:
    def __init__(self, cfg):
        c = dict(((cfg.get('plan') or {}).get('env') or {}))
        p = dict(cfg.get('plan') or {})
        self.cfg_plan = p
        self.corridor_half_w = float(c.get('corridor_half_w', 1.35))
        self.static_window_s = float(c.get('static_window_s', 1.0))
        self.static_disp = float(c.get('static_disp', 1.0))
        self.static_disp_k = float(c.get('static_disp_k', 0.05))
        self.conf_decay = float(c.get('conf_decay', 0.5))
        self.coast_s = float(c.get('coast_s', 0.6))
        # 已确认运动目标的短时遮挡外推保留上限（秒，默认 1.2 与原 predict 截断一致）；静态与未知目标仍按原规则
        self.coast_moving_s = float(c.get('coast_moving_s', 1.2))
        self.max_lat_a = float(c.get('max_lat_acc_unknown', 1.5))
        self.memory_free_confirm = int(c.get('memory_free_confirm', 2))
        self.free_hold_s = float(c.get('free_hold_s', 1.5))
        self.inflate_k = float(c.get('inflate_sigma_k', 2.0))
        self.unknown_radial = float(c.get('unknown_radial_speed', 1.5))
        self.ego_half_w = float(p.get('ego_half_width', 1.082))
        self.ego_half_len = float(p.get('ego_half_len', 3.898))
        self.rear_overhang = float(p.get('rear_overhang', 0.893))
        self.blind_front = float(p.get('ego_blind_front_m', 4.0))
        self.late_window_s = float(c.get('late_window_s', 0.3))
        self.reset()

    def reset(self):
        self.tracks = {}
        self.static_memory = []
        self.drivable_obs = collections.deque(maxlen=4)
        self.mem = None
        self.last_objects_t = None
        self.last_drivable_t = None
        self.last_objects_frame = None
        self.last_drivable_frame = None
        self.n_update = 0
        self.n_dup = 0
        self.n_late = 0
        self.free_release = 0
        self.objects_stale = False

    # ------------------------------------------------------------ 目标观测
    def update_objects(self, items, pose_obs, t_obs_ns, frame_index=None):
        """items: Object3DArray 转换后的字典列表（曝光时刻 ego FLU：x 前、y 左，yaw 绕 +z 自 +x 前逆时针）。

        同一帧号或同一时间戳重复到达忽略，不重复累加计数；短时迟到观测忽略；时间大幅
        倒退视为片段切换并复位。
        """
        if pose_obs is None:
            return
        t_obs = int(t_obs_ns)
        fi = None if frame_index is None else int(frame_index)
        if fi is not None and self.last_objects_frame is not None and fi == self.last_objects_frame:
            self.n_dup += 1
            return
        if self.last_objects_t is not None:
            if t_obs == self.last_objects_t:
                self.n_dup += 1
                return
            if t_obs < self.last_objects_t:
                if (self.last_objects_t - t_obs) * 1e-9 <= self.late_window_s:
                    self.n_late += 1
                    return
                self.reset()
        self.n_update += 1
        self.last_objects_t = t_obs
        self.last_objects_frame = fi
        seen = set()
        for o in items:
            key = int(o.get('track_id', 0))
            if key <= 0:
                key = -int(abs(hash((o.get('class_id', 0), round(float(o.get('x', 0.0)), 1)))) % 100000 + 1)
            # 输入即 ego FLU（x 前、y 左），与规划/世界换算同轴：world = plan_to_world(pose, x, y)
            xf, yl = float(o.get('x', 0.0)), float(o.get('y', 0.0))
            wx, wy = plan_to_world(pose_obs, xf, yl)
            # 目标 yaw 在 ego 系（0 指前、pi/2 指左），世界朝向 = 自车航向 + 相对 yaw
            yaw_w = pose_obs[2] + float(o.get('yaw', 0.0))
            # 世界系速度：ego 速度分量（vx 前、vy 左）绕自车航向旋转到世界
            vwx, vwy = vel_ego_to_world(pose_obs, float(o.get('vx', 0.0)), float(o.get('vy', 0.0)))
            tr = self.tracks.get(key)
            if tr is None:
                tr = dict(id=key, cls=o.get('cls', ''), class_id=int(o.get('class_id', 0)),
                          L=float(o.get('length', 4.5)), W=float(o.get('width', 2.0)),
                          H=float(o.get('height', 1.5)), wx=wx, wy=wy, vwx=vwx, vwy=vwy,
                          sigma_x=max(0.5, float(o.get('sigma_x', 0.0))),
                          sigma_y=max(0.5, float(o.get('sigma_y', 0.0))),
                          first_t=t_obs, last_obs_t=t_obs, last_any_t=t_obs, hits=0,
                          missed=0, confirm=int(o.get('confirm_state', 1)), risk=bool(o.get('risk', False)),
                          confidence=float(o.get('confidence', 0.0)),
                          motion_state=int(o.get('motion_state', 0) or 0),
                          hist=collections.deque(maxlen=40),
                          dist=xf, occluded=int(o.get('occluded_frames', 0)),
                          yaw_w=yaw_w, yaw_known=False)
                self.tracks[key] = tr
            tr['yaw_w'] = yaw_w
            tr['cls'] = o.get('cls', tr['cls'])
            tr['class_id'] = int(o.get('class_id', tr['class_id']))
            tr['L'] = float(o.get('length', tr['L']))
            tr['W'] = float(o.get('width', tr['W']))
            tr['H'] = float(o.get('height', tr['H']))
            tr['wx'], tr['wy'] = wx, wy
            tr['vwx'], tr['vwy'] = vwx, vwy
            tr['sigma_x'] = max(0.5, float(o.get('sigma_x', tr['sigma_x'])))
            tr['sigma_y'] = max(0.5, float(o.get('sigma_y', tr['sigma_y'])))
            tr['last_obs_t'] = t_obs
            tr['last_any_t'] = t_obs
            tr['missed'] = 0
            tr['confirm'] = int(o.get('confirm_state', tr['confirm']))
            tr['risk'] = bool(o.get('risk', False))
            tr['confidence'] = float(o.get('confidence', tr['confidence']))
            tr['dist'] = xf
            tr['occluded'] = int(o.get('occluded_frames', 0))
            tr['hits'] += 1
            tr['hist'].append((t_obs, wx, wy))
            om = int(o.get('motion_state', 0) or 0)
            if om > 0 and tr['motion_state'] == 0:
                tr['motion_state'] = om
            tr['motion_state'] = self._classify_motion(tr, t_obs)
            seen.add(key)
        # 未见轨迹
        for key, tr in list(self.tracks.items()):
            if key in seen:
                continue
            tr['last_any_t'] = t_obs
            tr['missed'] += 1
            tr['confidence'] *= self.conf_decay
            age = (t_obs - tr['last_obs_t']) * 1e-9
            if tr['confirm'] == 0:
                # 暂定风险候选不长期保留
                if age > self.coast_s + 0.1:
                    del self.tracks[key]
                continue
            del_age = (max(self.coast_s + 0.4, self.coast_moving_s + 0.2)
                       if (tr['confirm'] == 1 and tr['motion_state'] == 2) else self.coast_s + 0.4)
            if age > del_age:
                # 消失的确认目标转静态记忆（运动目标不烙入静态地图）
                if tr['motion_state'] in (0, 1):
                    self._to_memory(tr, t_obs)
                del self.tracks[key]
        # 已有记忆与仍可见目标重叠时移除记忆
        self._prune_memory_by_tracks()

    def _classify_motion(self, tr, t_obs):
        h = tr['hist']
        if not h:
            return 0
        t0 = h[0][0]
        if (t_obs - t0) * 1e-9 < 0.5 * self.static_window_s or len(h) < 2:
            return tr['motion_state'] if tr['motion_state'] else 0
        # 取覆盖窗口的最近点
        t_win = t_obs - int(self.static_window_s * 1e9)
        first = h[0]
        for it in reversed(h):
            if it[0] <= t_win:
                first = it
                break
        disp = math.hypot(tr['wx'] - first[1], tr['wy'] - first[2])
        thr = self.static_disp + self.static_disp_k * max(0.0, tr['dist'])
        return 1 if disp < thr else 2

    def _to_memory(self, tr, t_obs):
        for m in self.static_memory:
            if math.hypot(m['wx'] - tr['wx'], m['wy'] - tr['wy']) < 1.5:
                m.update(wx=tr['wx'], wy=tr['wy'], L=tr['L'], W=tr['W'], last_obs_t=tr['last_obs_t'],
                         yaw_w=tr.get('yaw_w', 0.0))
                m['free_count'] = 0
                return
        self.static_memory.append(dict(
            id=tr['id'], cls=tr['cls'], class_id=tr['class_id'], wx=tr['wx'], wy=tr['wy'],
            L=tr['L'], W=tr['W'], H=tr['H'], last_obs_t=tr['last_obs_t'], free_count=0,
            yaw_w=tr.get('yaw_w', 0.0)))

    def _prune_memory_by_tracks(self):
        if not self.static_memory:
            return
        keep = []
        for m in self.static_memory:
            gone = False
            for tr in self.tracks.values():
                if tr['confirm'] == 1 and math.hypot(tr['wx'] - m['wx'], tr['wy'] - m['wy']) < 2.0:
                    gone = True
                    break
            if not gone:
                keep.append(m)
        self.static_memory = keep

    # ------------------------------------------------------------ 路面观测
    def update_drivable(self, bev_msg_items, pose_obs, t_obs_ns, frame_index=None):
        if pose_obs is None or bev_msg_items is None:
            return
        t_obs = int(t_obs_ns)
        fi = None if frame_index is None else int(frame_index)
        if fi is not None and self.last_drivable_frame is not None and fi == self.last_drivable_frame:
            self.n_dup += 1
            return
        if self.last_drivable_t is not None:
            if t_obs == self.last_drivable_t:
                self.n_dup += 1
                return
            if t_obs < self.last_drivable_t:
                if (self.last_drivable_t - t_obs) * 1e-9 <= self.late_window_s:
                    self.n_late += 1
                    return
                self.drivable_obs.clear()
        self.last_drivable_t = t_obs
        self.last_drivable_frame = fi
        if self.mem is None:
            self._init_mem(pose_obs)
        else:
            self._maybe_rebase_mem(pose_obs)
        nx, ny = int(bev_msg_items['nx']), int(bev_msg_items['ny'])
        res_obs = float(bev_msg_items['resolution'])
        # BevGrid（ego FLU 布局）：shape (nx, ny)，行 ix=x 前、列 iy=y 左，行优先 i=ix*ny+iy
        drv = np.asarray(bev_msg_items['drivable'], dtype=np.int16).reshape(nx, ny)
        val = np.asarray(bev_msg_items['valid'], dtype=np.uint8).reshape(nx, ny) > 0
        obs_x_min, obs_y_min = float(bev_msg_items['x_min']), float(bev_msg_items['y_min'])
        # 重采样源图按 cv2 习惯行列（行=ego y 左、列=ego x 前）转置，与记忆栅格（行=local y、列=local x）一致
        prob_img = (drv.astype(np.float32) / 255.0).T.copy()
        prob_img[~val.T] = -1.0
        valid_img = val.T.astype(np.float32)
        # 将观测栅格仿射重采样到片段局部固定系记忆栅格，累计空闲证据与时间戳
        Xo, Yo, ho = float(pose_obs[0]), float(pose_obs[1]), float(pose_obs[2])
        X0, Y0, H0 = self.mem['origin']
        dh = ho - H0
        c, s = math.cos(dh), math.sin(dh)
        # 观测像素 (col=x 前, row=y 左) -> 观测 ego 坐标 (xf, yl) 米：
        # xf = x_min + res*(col+0.5), yl = y_min + res*(row+0.5)
        # local = R(-H0)(pos_obs-O0) + R(dh) [xf, yl]
        ox = Xo - X0
        oy = Yo - Y0
        c0, s0 = math.cos(-H0), math.sin(-H0)
        bx = c0 * ox - s0 * oy
        by = s0 * ox + c0 * oy
        # R(dh) applied to (x_min+res*(col+0.5), y_min+res*(row+0.5))
        hx = obs_x_min + res_obs * 0.5
        hy = obs_y_min + res_obs * 0.5
        a00 = c * res_obs
        a01 = -s * res_obs
        a10 = s * res_obs
        a11 = c * res_obs
        # 加上常数偏移：R(dh)*(hx,hy)
        bx += c * hx - s * hy
        by += s * hx + c * hy
        mx0 = (bx - self.mem['x0']) / self.mem['res'] - 0.5
        my0 = (by - self.mem['y0']) / self.mem['res'] - 0.5
        M = np.array([[a00 / self.mem['res'], a01 / self.mem['res'], mx0],
                      [a10 / self.mem['res'], a11 / self.mem['res'], my0]], np.float32)
        NW, NH = self.mem['nx'], self.mem['ny']
        # 记忆栅格数组 shape (ny, nx) = (local y 行, local x 列)
        prob_w = cv2.warpAffine(prob_img, M, (NW, NH), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
        val_w = cv2.warpAffine(valid_img, M, (NW, NH), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        ok = (val_w > 0.5) & (prob_w >= 0.0)
        if ok.any():
            self.mem['prob'] = np.where(ok, np.maximum(self.mem['prob'], np.clip(prob_w, 0.0, 1.0)),
                                        self.mem['prob'])
            self.mem['vis'] |= ok
            fm = ok & (prob_w >= 0.5)
            if fm.any():
                self.mem['tfree'] = np.where(fm, np.maximum(self.mem['tfree'], float(t_obs)),
                                             self.mem['tfree'])
        # 静态记忆释放：仅由最新一帧独立可行驶观测的空闲格确认
        if self.static_memory:
            self._release_memory_with_obs(pose_obs, bev_msg_items)

    def _init_mem(self, pose):
        """片段局部固定系记忆栅格：0.5 m，覆盖以重定位原点计的 460 m × 120 m。"""
        self.mem = dict(origin=(float(pose[0]), float(pose[1]), float(pose[2])),
                        x0=-60.0, y0=-60.0, res=0.5, nx=920, ny=240,
                        prob=np.zeros((240, 920), dtype=np.float32),
                        vis=np.zeros((240, 920), dtype=bool),
                        tfree=np.full((240, 920), -1.0e18, dtype=np.float64))
        self.mem_rebases = 0

    def _maybe_rebase_mem(self, pose):
        """弯道/长距离行驶时固定原点的局部系会偏移出栅格；接近边界时把记忆栅格重定位到
        当前位姿并保持世界坐标内容不变（双线/prob、最近邻/vis/tfree 重采样）。"""
        mem = self.mem
        Xo, Yo, ho = float(pose[0]), float(pose[1]), float(pose[2])
        X0, Y0, H0 = mem['origin']
        dxo, dyo = Xo - X0, Yo - Y0
        c0, s0 = math.cos(H0), math.sin(H0)
        lx = c0 * dxo + s0 * dyo
        ly = -s0 * dxo + c0 * dyo
        nx, ny, res = mem['nx'], mem['ny'], mem['res']
        x0, y0 = mem['x0'], mem['y0']
        margin_f = 70.0
        margin_l = 26.0
        dh_wrap = (ho - H0 + math.pi) % (2.0 * math.pi) - math.pi
        # 航向相对原点转过较大角度时，前方 60 m 观测在旧局部系下会横向越界，也触发重定位
        if ((x0 + nx * res - margin_f) > lx > -20.0
                and abs(ly) < (ny * res * 0.5 - margin_l)
                and abs(dh_wrap) < 0.30):
            return
        xs_n = x0 + (np.arange(nx) + 0.5) * res
        ys_n = y0 + (np.arange(ny) + 0.5) * res
        XX, YY = np.meshgrid(xs_n, ys_n)  # 行=local y(左), 列=local x(前)
        ch, sh = math.cos(ho), math.sin(ho)
        dxw = dxo + ch * XX - sh * YY
        dyw = dyo + sh * XX + ch * YY
        lx_old = c0 * dxw + s0 * dyw
        ly_old = -s0 * dxw + c0 * dyw
        map_x = ((lx_old - x0) / res - 0.5).astype(np.float32)
        map_y = ((ly_old - y0) / res - 0.5).astype(np.float32)
        prob = cv2.remap(mem['prob'], map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        vis = cv2.remap(mem['vis'].astype(np.float32), map_x, map_y, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5
        tfree = cv2.remap(mem['tfree'], map_x, map_y, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0e18)
        self.mem = dict(origin=(Xo, Yo, ho), x0=x0, y0=y0, res=res, nx=nx, ny=ny,
                        prob=prob, vis=vis, tfree=tfree)
        self.mem_rebases += 1

    def _release_memory_with_obs(self, pose_obs, obs):
        res, nx, ny = float(obs['resolution']), int(obs['nx']), int(obs['ny'])
        x0, y0 = float(obs['x_min']), float(obs['y_min'])
        # BevGrid（ego FLU）：shape (nx, ny)，行 ix=x 前、列 iy=y 左
        drv = np.asarray(obs['drivable'], dtype=np.int16).reshape(nx, ny)
        val = np.asarray(obs['valid'], dtype=np.uint8).reshape(nx, ny) > 0
        X = x0 + (np.arange(nx) + 0.5) * res
        Y = y0 + (np.arange(ny) + 0.5) * res
        XX, YY = np.meshgrid(X, Y, indexing='ij')
        Xf, Yl = XX, YY
        X, Y = plan_to_world(pose_obs, Xf, Yl)
        X = X.reshape(-1)
        Y = Y.reshape(-1)
        drv_f = drv.reshape(-1)
        val_f = val.reshape(-1)
        keep = []
        for m in self.static_memory:
            # 释放判据针对障碍物自身原占据足印（有向 L×W 盒）而非外圈圆盘：外圈路面绿而足印仍被占据时不得释放
            dx, dy = X - m['wx'], Y - m['wy']
            yw = float(m.get('yaw_w', 0.0))
            cy, sy = math.cos(yw), math.sin(yw)
            u_loc = dx * cy + dy * sy
            v_loc = -dx * sy + dy * cy
            core = (np.abs(u_loc) <= 0.5 * float(m['L'])) & (np.abs(v_loc) <= 0.5 * float(m['W']))
            if int(core.sum()) < 2:
                # 足印小于单个栅格时退化为中心半径 0.4 m 圆盘
                core = np.hypot(dx, dy) <= 0.4
            if int(core.sum()) < 1:
                m['free_count'] = 0
                keep.append(m)
                continue
            core_free_ok = float(((drv_f[core] >= 128) & val_f[core]).sum()) / float(core.sum())
            if core_free_ok >= 0.6:
                m['free_count'] += 1
            else:
                m['free_count'] = 0
            if m['free_count'] < self.memory_free_confirm:
                keep.append(m)
            else:
                self.free_release += 1
        self.static_memory = keep

    # ------------------------------------------------------------ 预测与栅格
    def predict(self, t_now_ns):
        t_now = int(t_now_ns)
        out = []
        for tr in self.tracks.values():
            dt = max(0.0, (t_now - tr['last_obs_t']) * 1e-9)
            age = dt
            age_lim = (self.coast_moving_s if (tr['confirm'] == 1 and tr['motion_state'] == 2) else 1.2)
            if age > age_lim:
                continue
            vx, vy = tr['vwx'], tr['vwy']
            if tr['motion_state'] == 1:
                vx = vy = 0.0
            elif tr['motion_state'] == 0:
                # 运动未知：速度不确定性由规划按横向加速度上界扩张
                vx = vy = 0.0
            wx = tr['wx'] + vx * dt
            wy = tr['wy'] + vy * dt
            sx = math.hypot(tr['sigma_x'], 0.6 * dt * (1.0 + abs(tr['vwx'])))
            sy = math.hypot(tr['sigma_y'], 0.6 * dt * (1.0 + abs(tr['vwy'])))
            if tr['motion_state'] == 2 and math.hypot(tr['vwx'], tr['vwy']) > 0.5:
                yaw_w = math.atan2(tr['vwy'], tr['vwx'])
                yaw_known = True
            else:
                yaw_w = tr.get('yaw_w', 0.0)
                yaw_known = False
            out.append(dict(id=tr['id'], cls=tr['cls'], class_id=tr['class_id'],
                            wx=wx, wy=wy, vwx=vx, vwy=vy, L=tr['L'], W=tr['W'], H=tr['H'],
                            sigma_x=sx, sigma_y=sy, confirm=tr['confirm'], risk=tr['risk'],
                            motion_state=tr['motion_state'], age_s=age,
                            confidence=tr['confidence'],
                            occluded=tr['missed'] + tr['occluded'],
                            unknown_motion=(tr['motion_state'] == 0),
                            yaw_w=yaw_w, yaw_known=yaw_known,
                            dist_to_ego=None))
        out.sort(key=lambda o: (0 if o['confirm'] == 1 else 1, o['age_s']))
        return out

    def _raster_objects(self, objects, pose_now, t_now, margin_lon=0.0):
        """把世界系预测目标光栅化到当前 ego/规划系栅格（x 前 y 左，有向矩形，朝向不确定时扩大横向包络）。"""
        occ = np.zeros((GNX, GNY), dtype=bool)
        yaw_unc = 0.10  # 约 6 度，检测默认朝向与实际朝向偏差的包络
        xs_all = GX0 + (np.arange(GNX) + 0.5) * GRES
        ys_all = GY0 + (np.arange(GNY) + 0.5) * GRES
        for o in objects:
            xf, yl = world_to_plan(pose_now, o['wx'], o['wy'])
            if xf < -6.0 or xf > 65.0:
                continue
            infl = min(0.15 * max(o['sigma_x'], o['sigma_y']), 0.25) + 0.05
            if o['confirm'] == 0:
                hl = hw = max(0.8, 0.5 * math.hypot(o['L'], o['W'])) + 0.10
                yaw = 0.0
            else:
                yaw = float(o.get('yaw_w', 0.0)) - pose_now[2]
                hl = 0.5 * o['L'] + infl + margin_lon
                hw = 0.5 * o['W'] + infl
                if not o.get('yaw_known', False):
                    hw = max(hw, 0.5 * (o['L'] * math.sin(yaw_unc) + o['W'] * math.cos(yaw_unc)) + infl)
                if o.get('unknown_motion'):
                    t_pred = max(0.0, float(t_now - self.last_objects_t) * 1e-9) if self.last_objects_t else 0.0
                    ta = min(t_pred, 1.0)
                    extra = 0.15 * self.max_lat_a * ta * ta
                    hl += extra
                    hw += extra
            ext = math.hypot(hl, hw)
            ix0 = max(0, int((xf - ext - GX0) / GRES))
            ix1 = min(GNX - 1, int((xf + ext - GX0) / GRES))
            iy0 = max(0, int((yl - ext - GY0) / GRES))
            iy1 = min(GNY - 1, int((yl + ext - GY0) / GRES))
            if ix1 < ix0 or iy1 < iy0:
                continue
            X = xs_all[ix0:ix1 + 1][:, None]
            Y = ys_all[iy0:iy1 + 1][None, :]
            occ[ix0:ix1 + 1, iy0:iy1 + 1] |= rect_mask(X, Y, xf, yl, yaw, hl, hw)
        return occ

    def snapshot(self, t_now_ns, pose_now):
        t_now = int(t_now_ns)
        p = dict(self.cfg_plan or {})
        st = BEVState(ego_half_len=float(p.get('ego_half_len', self.ego_half_len)),
                      ego_half_w=float(p.get('ego_half_width', self.ego_half_w)),
                      rear_overhang=float(p.get('rear_overhang', self.rear_overhang)),
                      blind_front=self.blind_front)
        st.t_now = t_now
        st.pose_now = pose_now
        objects = self.predict(t_now)
        st.objects = objects
        st.static_memory = list(self.static_memory)
        # 1) 从局部固定系记忆栅格（行=local y、列=local x）重采样到当前规划系栅格（行=x 前、列=y 左），
        #    两次 remap，开销与历史帧数无关。
        # 路面分割短时缺口由 free_hold_s 保留，过期格回到未知。
        import cv2
        xs_c = GX0 + (np.arange(GNX) + 0.5) * GRES
        ys_c = GY0 + (np.arange(GNY) + 0.5) * GRES
        PX, PY = np.meshgrid(xs_c, ys_c, indexing='ij')  # (GNX,GNY)
        Xs, Ys, Rs = float(pose_now[0]), float(pose_now[1]), float(pose_now[2])
        hold_ns = self.free_hold_s * 1e9
        last_free = np.full((GNX, GNY), -1.0e18, dtype=np.float64)
        visible = np.zeros((GNX, GNY), dtype=bool)
        maxprob = np.zeros((GNX, GNY), dtype=np.float32)
        if self.mem is not None:
            X0, Y0, H0 = self.mem['origin']
            # 当前规划系点 -> 世界 -> 记忆局部系
            c0, s0 = math.cos(-H0), math.sin(-H0)
            dxw = Xs - X0
            dyw = Ys - Y0
            bmx = (c0 * dxw - s0 * dyw - self.mem['x0']) / self.mem['res']
            bmy = (s0 * dxw + c0 * dyw - self.mem['y0']) / self.mem['res']
            # local = R(-H0)(pos_now - O0) + R(Rs - H0)*(xf,yl)
            dh = Rs - H0
            cdh, sdh = math.cos(dh), math.sin(dh)
            # local x = cdh*xf - sdh*yl (+bmx*res); y = sdh*xf + cdh*yl
            map_x = ((cdh * PX - sdh * PY) / self.mem['res'] + bmx - 0.5).astype(np.float32)
            map_y = ((sdh * PX + cdh * PY) / self.mem['res'] + bmy - 0.5).astype(np.float32)
            prob_r = cv2.remap(self.mem['prob'], map_x, map_y, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            vis_r = cv2.remap(self.mem['vis'].astype(np.float32), map_x, map_y,
                              cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            tf_r = cv2.remap(self.mem['tfree'], map_x, map_y, cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0e18)
            vis_m = vis_r > 0.5
            visible = vis_m
            maxprob = np.where(vis_m, prob_r, 0.0).astype(np.float32)
            last_free = np.where(vis_m, tf_r, -1.0e18)
        st.visible = visible
        st.drivable = maxprob
        # 2) 占据（目标 + 静态记忆）；动态目标的占据进入 occupancy，但空闲证据只被静态占据否定
        occ = self._raster_objects(objects, pose_now, t_now)
        static_objs = [o for o in objects if (o.get('confirm', 1) == 1 and o.get('motion_state', 0) == 1)]
        occ_static = self._raster_objects(static_objs, pose_now, t_now) if static_objs else \
            np.zeros((GNX, GNY), dtype=bool)
        if st.static_memory:
            mem_objs = [dict(id=m['id'], cls=m['cls'], class_id=m['class_id'], wx=m['wx'], wy=m['wy'],
                             L=m['L'], W=m['W'], sigma_x=0.5, sigma_y=0.5, confirm=1, risk=False,
                             motion_state=1, unknown_motion=False, yaw_w=m.get('yaw_w', 0.0),
                             yaw_known=False) for m in self.static_memory]
            mem_occ = self._raster_objects(mem_objs, pose_now, t_now)
            occ |= mem_occ
            occ_static |= mem_occ
        st.occupancy = occ
        st.occupancy_static = occ_static
        # 3) 空闲：free_hold_s 内确认过且无静态占据
        st.free = (last_free > -1e17) & ((t_now - last_free) <= hold_ns) & (~st.occupancy_static)
        if self.last_objects_t is not None:
            st.obs_age_s = max(0.0, (t_now - self.last_objects_t) * 1e-9)
        return st
