# -*- coding: utf-8 -*-
"""图像系 2D 跟踪：跨帧关联、框时间平滑、定位方法锁定、确认后输出。

作用对象是检测器单帧输出。检测结果在相邻帧之间存在三类不稳定：同一目标出现重复框、
低置信度目标只出现一帧、框的底边和宽度逐帧抖动。2D 跟踪在进入 3D 定位之前处理这三类问题：

- nms_merged：按合并后的项目类别再做一次 NMS，去掉不同原始类别留下的重复框；
- Track2D：按 IoU（中心距离兜底）关联同一目标，命中次数达到 min_hits 才输出，
  置信度不低于 hi_conf 的目标达到 hi_min_hits 即输出，输出前对框坐标做指数平滑，
  并在轨迹第一次出现时锁定 3D 定位方法，之后不再切换。
"""
import math


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x1 - x0), max(0.0, y1 - y0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def nms_merged(dets, iou_thr=0.55):
    """按合并类别做 NMS，同类别保留置信度最高的框。输入输出均为 Detector 的结果列表。"""
    if not dets or iou_thr <= 0:
        return list(dets)
    order = sorted(range(len(dets)), key=lambda i: -dets[i]['score'])
    keep, dropped = [], []
    for i in order:
        d = dets[i]
        if any(d['cls'] == dets[j]['cls'] and _iou(d['box'], dets[j]['box']) >= iou_thr for j in keep):
            dropped.append(i)
            continue
        keep.append(i)
    return [dets[i] for i in sorted(keep)]


class Track2D:
    def __init__(self, iou=0.3, center_gate=0.6, min_hits=3, max_age=2, ema=0.6, reset_iou=0.7,
                 hi_conf=None, hi_min_hits=1):
        self.iou = float(iou)
        self.center_gate = float(center_gate)
        self.min_hits = int(min_hits)
        self.max_age = int(max_age)
        self.ema = float(ema)
        self.reset_iou = float(reset_iou)
        self.hi_conf = None if hi_conf is None else float(hi_conf)
        self.hi_min_hits = int(hi_min_hits)
        self.tracks = []
        self.next_id = 1

    def _confirmed(self, tr):
        if tr['hits'] >= self.min_hits:
            return True
        # 高置信度目标不等待命中次数，避免真实障碍的输出被确认延迟拖后
        return (self.hi_conf is not None and tr['hits'] >= self.hi_min_hits
                and tr['last']['score'] >= self.hi_conf)

    def reset(self):
        self.tracks = []
        self.next_id = 1

    def update(self, dets, decide=None, return_all=False):
        """dets: Detector 输出列表；decide(det, box) 返回该目标锁定的定位方法（'contact' 或 'width'）。

        返回确认后的目标列表，每项在原 dict 的拷贝上增加：
        box_s（平滑后的框）、track2d_id、hits、method（锁定的定位方法）。
        return_all=True 时返回 (confirmed, provisional)：provisional 为本帧出现但尚未达到
        确认条件的新目标，供首帧风险判断使用，不作为稳定轨迹。
        """
        used = set()
        seen = set()
        for d in dets:
            best = None
            for tr in self.tracks:
                if tr['id'] in used or tr['cls'] != d['cls']:
                    continue
                v = _iou(tr['box_s'], d['box'])
                if v < self.iou:
                    cx_t = 0.5 * (tr['box_s'][0] + tr['box_s'][2])
                    cy_t = 0.5 * (tr['box_s'][1] + tr['box_s'][3])
                    cx_d = 0.5 * (d['box'][0] + d['box'][2])
                    cy_d = 0.5 * (d['box'][1] + d['box'][3])
                    size = max(tr['box_s'][2] - tr['box_s'][0], tr['box_s'][3] - tr['box_s'][1], 1.0)
                    if math.hypot(cx_d - cx_t, cy_d - cy_t) > self.center_gate * size:
                        continue
                    v = 0.0
                if best is None or v > best[0]:
                    best = (v, tr)
            if best is None:
                tr = dict(id=self.next_id, cls=d['cls'], box_s=list(d['box']), hits=1, missed=0,
                          method=None, last=d, first_seen=True)
                self.next_id += 1
                self.tracks.append(tr)
                used.add(tr['id'])
            else:
                tr = best[1]
                used.add(tr['id'])
                tr['hits'] += 1
                tr['missed'] = 0
                tr['first_seen'] = False
                if _iou(tr['box_s'], d['box']) >= self.reset_iou:
                    a = self.ema
                    tr['box_s'] = [a * n + (1.0 - a) * p for n, p in zip(d['box'], tr['box_s'])]
                else:
                    tr['box_s'] = list(d['box'])   # 目标运动快或被遮挡后重现，不做平滑
                tr['last'] = d
            if tr['method'] is None and decide is not None:
                tr['method'] = decide(d, tr['box_s'])
            seen.add(tr['id'])
        out = []
        prov = []
        for tr in self.tracks:
            if tr['id'] not in used:
                tr['missed'] += 1
                continue
            d = dict(tr['last'])
            d['box_raw'] = list(d['box'])
            d['box'] = list(tr['box_s'])
            d['box_s'] = list(tr['box_s'])
            d['track2d_id'] = int(tr['id'])
            d['hits'] = int(tr['hits'])
            d['method'] = tr['method']
            if self._confirmed(tr):
                out.append(d)
            else:
                d['first_frame'] = bool(tr.get('first_seen', False))
                prov.append(d)
        self.tracks = [tr for tr in self.tracks if tr['missed'] <= self.max_age]
        if return_all:
            return out, prov
        return out
