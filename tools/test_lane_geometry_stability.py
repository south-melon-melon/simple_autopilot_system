# -*- coding: utf-8 -*-
"""车道几何稳定性合成故障对照测试（纯 CPU，不依赖 rclpy）。

在直道稳定跟踪后注入单帧整体偏移、交替抖动、单侧误检和持续偏移，比较原算法与本轮
改动；再用带采样噪声的弯道比较曲率误差，最后验证规划参考路径的跨周期横向变化率限制。

用法：
  python tools/test_lane_geometry_stability.py
"""
import copy
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from autopilot_nodes.world_model.lane_model import LaneModel  # noqa: E402
from autopilot_nodes.planning.traj_planner import LocalPlanner  # noqa: E402

CFG_PATH = os.path.join(ROOT, 'config', 'system.yaml')
X = np.arange(1.5, 50.1, 0.5)


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return yaml.safe_load(f)


def lane_frames(off_l=0.0, off_r=0.0, noise=None, curve=None, count=1):
    curve_y = np.zeros_like(X) if curve is None else np.asarray(curve, float)
    noise_y = np.zeros_like(X) if noise is None else np.asarray(noise, float)
    out = []
    for _ in range(count):
        out.append([
            dict(x=X, y=1.75 + curve_y + off_l + noise_y, score=0.95),
            dict(x=X, y=-1.75 + curve_y + off_r + noise_y, score=0.95),
        ])
    return out


def run_sequence(cfg, opts, frames, pre=6):
    c = copy.deepcopy(cfg)
    c['plan']['lane_model'].update(opts)
    lm = LaneModel(c)
    vals = []
    for i, frame in enumerate(lane_frames(count=pre) + list(frames)):
        pose = (float(i), 0.0, 0.0)
        t = (10 + i) * 100000000
        lm.update(frame, pose, t)
        snap = lm.snapshot(pose, t)
        if i >= pre:
            vals.append(float(np.interp(10.0, snap['xs'], snap['y'])))
    return np.asarray(vals, float), lm.stats()


def main():
    cfg = load_cfg()
    base_opts = dict(obs_guard=False, adaptive_fusion=False, geometry_spline=False)
    new_opts = {}
    lines = ['车道几何稳定性合成测试（直道已稳定 6 帧后注入异常）', '']

    cases = [
        ('单帧整体偏移 0.8 m', [lane_frames(off_l=0.8, off_r=0.8)[0]] + lane_frames(count=4)),
        ('连续交替偏移 ±0.5 m', [lane_frames(off_l=a, off_r=a)[0]
                                for a in (0.5, -0.5, 0.5, -0.5)]),
        ('单侧边界偏移 0.8 m', [lane_frames(off_l=0.8)[0]] + lane_frames(count=4)),
        ('持续整体偏移 0.8 m（应逐步跟入）', lane_frames(off_l=0.8, off_r=0.8, count=6)),
    ]
    for name, frames in cases:
        bv, _ = run_sequence(cfg, base_opts, frames)
        nv, ns = run_sequence(cfg, new_opts, frames)
        bmax = float(np.max(np.abs(bv)))
        nmax = float(np.max(np.abs(nv)))
        lines.append(f'  {name}: 原算法最大中心偏差 {bmax:.4f} m -> 新算法 {nmax:.4f} m'
                     f'（拒绝边界观测 {ns["obs_rejects"]} 次）')
        if '持续' in name:
            assert np.max(np.abs(nv[:2])) <= 0.02, nv[:2]
            assert nv[-1] > 0.7, nv[-1]
        else:
            assert nmax <= 0.03, (name, nmax)
            assert nmax < 0.15 * bmax, (name, bmax, nmax)

    # 弯道采样噪声：比较中心线位置误差和解析曲率噪声
    rng = np.random.default_rng(7)
    noises = [rng.normal(0.0, 0.04, len(X)) for _ in range(8)]
    curve_true = 0.0008 * X * X
    kappa_true = 0.0016 / np.power(1.0 + (0.0016 * X) ** 2, 1.5)
    metrics = {}
    for name, opts in (('base', base_opts),
                       ('new', dict(obs_guard=True, adaptive_fusion=True, geometry_spline=True))):
        c = copy.deepcopy(cfg)
        c['plan']['lane_model'].update(opts)
        lm = LaneModel(c)
        snap = None
        for i in range(8):
            frame = lane_frames(noise=noises[i], curve=curve_true)[0]
            pose = (float(i), 0.0, 0.0)
            t = (10 + i) * 100000000
            lm.update(frame, pose, t)
            snap = lm.snapshot(pose, t)
        err_y = snap['y'] - curve_true
        err_k = snap['kappa'] - kappa_true
        metrics[name] = (float(np.sqrt(np.mean(err_y ** 2))),
                         float(np.sqrt(np.mean(err_k ** 2))),
                         float(np.max(np.abs(err_k))),
                         float(np.std(np.diff(snap['kappa']))))
    b = metrics['base']
    n = metrics['new']
    lines.append('')
    lines.append(f'  弯道 0.04 m 采样噪声: 中心线 RMSE {b[0]:.4f} -> {n[0]:.4f} m；'
                 f'曲率 RMSE {b[1]:.5f} -> {n[1]:.5f} 1/m；'
                 f'曲率最大误差 {b[2]:.5f} -> {n[2]:.5f}；'
                 f'曲率差分抖动 {b[3]:.5f} -> {n[3]:.5f}')
    assert n[0] <= b[0] * 1.10, metrics
    assert n[1] < b[1] * 0.5, metrics
    assert n[2] < b[2] * 0.5, metrics
    assert n[3] < b[3] * 0.5, metrics

    # 规划参考路径跨周期连续性
    c_off = copy.deepcopy(cfg)
    c_off['plan']['ref_continuity']['enabled'] = False
    p_raw = LocalPlanner(c_off)
    c_on = copy.deepcopy(cfg)
    c_on['plan']['ref_continuity'].update(enabled=True, max_lateral_rate_mps=0.5)
    p_guard = LocalPlanner(c_on)

    def snap(off):
        return dict(xs=X, y=np.full_like(X, off), kappa=np.zeros_like(X), vis=40.0,
                    width=3.5, single_side=False, conflict=False, degraded=False,
                    boundary_ids=[1, 2])

    offsets = [0.0, 0.52, 0.2, -0.2, 0.52, 0.0]
    pose = (0.0, 0.0, 0.0)
    raw_y, guarded_y = [], []
    hits = 0
    for j, off in enumerate(offsets):
        t = (20 + j) * 100000000
        ref_raw = p_raw._reference_path(snap(off), None)
        ref_on = p_guard._reference_path(snap(off), None)
        g, hit = p_guard._guard_reference(ref_on, pose, t)
        raw_y.append(float(np.interp(10.0, ref_raw['x'], ref_raw['y'])))
        guarded_y.append(float(np.interp(10.0, g['x'], g['y'])))
        hits += 1 if hit else 0
    raw_step = float(np.max(np.abs(np.diff(raw_y))))
    guarded_step = float(np.max(np.abs(np.diff(guarded_y))))
    lines.append('')
    lines.append(f'  规划参考相邻周期最大横向变化: 原路径 {raw_step:.4f} m -> 限速率 {guarded_step:.4f} m'
                 f'（触发 {hits} 次）')
    assert raw_step > 0.2, raw_y
    assert guarded_step <= 0.05 + 1e-6, guarded_y
    assert hits >= 2, hits

    # 显式机动不做参考限速
    ref = p_guard._reference_path(snap(0.52), None)
    g_man, hit_man = p_guard._guard_reference(ref, pose, (30) * 100000000, maneuver_active=True)
    assert not hit_man
    assert abs(float(np.interp(10.0, g_man['x'], g_man['y'])) - 0.4108) < 0.01

    print('\n'.join(lines))
    print('\nALL TESTS PASSED')


if __name__ == '__main__':
    main()
