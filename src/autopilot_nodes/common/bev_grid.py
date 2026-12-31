"""Shared BEV geometry for the in-process model and ROS snapshot reader."""
import math

import numpy as np


class BEVGrid:
    """Geometry and clearance checks for FLU grids indexed [forward, left]."""

    def __init__(self, x_min, y_min, resolution, nx, ny, ego_half_len, ego_half_width,
                 rear_overhang, blind_front):
        self.gx0, self.gy0, self.gres = float(x_min), float(y_min), float(resolution)
        self.gnx, self.gny = int(nx), int(ny)
        self.ego_half_len = float(ego_half_len)
        self.ego_half_w = float(ego_half_width)
        self.rear_overhang = float(rear_overhang)

        x = self.gx0 + (np.arange(self.gnx) + 0.5) * self.gres
        y = self.gy0 + (np.arange(self.gny) + 0.5) * self.gres
        # Preserve the initial vehicle footprint while recent road observations expire.
        front = max(self.ego_half_len + 0.05, float(blind_front))
        self.ego_init = ((x[:, None] >= -self.rear_overhang - 0.35)
                         & (x[:, None] <= front)
                         & (np.abs(y[None, :]) <= self.ego_half_w + 0.45))

    def free_along(self, xs, ys, half_w, margin, stop_step=0.5, half_len=None,
                   margin_lon=0.0, rear_overhang=None, unk_cells_max=0):
        """沿路径检查整车有向矩形扫掠区是否有空闲证据。返回 (允许的弧长, 阻塞类型)。"""
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        if xs.size == 0:
            return 0.0, 'end'
        if xs.size == 1:
            return float(xs[0]), 'end'
        hl = float(self.ego_half_len if half_len is None else half_len) + float(margin_lon)
        rr = float(self.rear_overhang if rear_overhang is None else rear_overhang) + float(margin_lon)
        hw = float(half_w) + float(margin)
        seg = np.hypot(np.diff(xs), np.diff(ys))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] < 1e-6:
            return 0.0, 'end'
        sr = np.arange(0.0, s[-1] + 1e-6, max(float(stop_step), 0.25))
        px = np.interp(sr, s, xs)
        py = np.interp(sr, s, ys)
        if len(sr) >= 2:
            tx = np.gradient(px, sr)
            ty = np.gradient(py, sr)
        else:
            tx = np.array([1.0])
            ty = np.array([0.0])
        hd = np.arctan2(ty, tx)
        n_u = max(2, int(math.ceil((hl + rr) / 0.25)) + 1)
        n_v = max(2, int(math.ceil((2.0 * hw) / 0.25)) + 1)
        u = np.linspace(-rr, hl, n_u)
        v = np.linspace(-hw, hw, n_v)
        U, V = np.meshgrid(u, v, indexing='ij')
        uf = U.reshape(-1)
        vf = V.reshape(-1)
        ch = np.cos(hd)[:, None]
        sh = np.sin(hd)[:, None]
        X = px[:, None] + ch * uf[None, :] - sh * vf[None, :]
        Y = py[:, None] + sh * uf[None, :] + ch * vf[None, :]
        gx0, gy0, gres, gnx, gny = self.gx0, self.gy0, self.gres, self.gnx, self.gny
        ix = np.floor((X - gx0) / gres).astype(int)
        iy = np.floor((Y - gy0) / gres).astype(int)
        oob = (ix < 0) | (ix >= gnx) | (iy < 0) | (iy >= gny)
        ixc = np.clip(ix, 0, gnx - 1)
        iyc = np.clip(iy, 0, gny - 1)
        safe = (self.free | self.ego_init) & (~self.occupancy_static)
        ok_cell = safe[ixc, iyc] & (~oob)
        if int(unk_cells_max) > 0:
            n_unk_bad = (~ok_cell).sum(axis=1)
            occ_st_cnt = (self.occupancy_static[ixc, iyc]
                          & (~self.ego_init[ixc, iyc]) & (~oob)).sum(axis=1)
            bad_pose = (n_unk_bad > int(unk_cells_max)) | (occ_st_cnt > 0) | oob.any(axis=1)
        else:
            bad_pose = ~ok_cell.all(axis=1)
        bad = np.nonzero(bad_pose)[0]
        if bad.size == 0:
            return float(sr[-1]), 'end'
        kbad = int(bad[0])
        cells_occ = self.occupancy_static[ixc[kbad], iyc[kbad]] & (~self.ego_init[ixc[kbad], iyc[kbad]])
        cells_bad = (~ok_cell[kbad])
        if (cells_occ & cells_bad).any():
            return float(sr[kbad]), 'occupied'
        return float(sr[kbad]), 'unknown'

    def is_free_box(self, x, y, half_l, half_w):
        pts_x = np.linspace(x - half_l, x + half_l, max(2, int(2 * half_l / self.gres) + 1))
        pts_y = np.linspace(y - half_w, y + half_w, max(2, int(2 * half_w / self.gres) + 1))
        X, Y = np.meshgrid(pts_x, pts_y, indexing='ij')
        ix = ((X - self.gx0) / self.gres).astype(int)
        iy = ((Y - self.gy0) / self.gres).astype(int)
        ok = (ix >= 0) & (ix < self.gnx) & (iy >= 0) & (iy < self.gny)
        if not ok.all():
            return False
        return bool(self.free[ix, iy].all())
