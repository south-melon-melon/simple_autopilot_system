# -*- coding: utf-8 -*-
"""红绿灯感知：灯框检测、灯头类型、灯色与前进方向判定。

灯框、灯头与灯头颜色各用一个 Ultralytics 模型（TensorRT 引擎或 .pt 权重）。灯头按中心落在灯框内归属；
灯色优取颜色模型在选中灯头框内的检出，颜色模型无匹配或类别为 other 时回退 HSV 阈值投票；
前进方向由车道走廊与灯头类型共同判定：灯框中心按灯高平面反投影后落在自车车道走廊内，
且灯框内存在前进类型的灯头（圆盘或直行），才判为作用于自车前进方向。
"""
import cv2
import numpy as np

COLOR_UNKNOWN, COLOR_RED, COLOR_YELLOW, COLOR_GREEN = 0, 1, 2, 3
COLOR_NAMES = {COLOR_UNKNOWN: "unknown", COLOR_RED: "red", COLOR_YELLOW: "yellow", COLOR_GREEN: "green"}
COLOR_CLASS_IDS = {"red": COLOR_RED, "yellow": COLOR_YELLOW, "green": COLOR_GREEN, "other": COLOR_UNKNOWN}


class TrafficLightDetector:
    """灯框、灯头与灯头颜色三个模型的封装，接口与感知节点的其他分支一致：输入 1280x720 bgr 图，返回原始检出。"""

    def __init__(self, box_weight, head_weight, device=0, imgsz=None, box_conf=0.25, head_conf=0.25,
                 color_weight=None, color_conf=0.25):
        from ultralytics import YOLO
        self.box_model = YOLO(box_weight)
        self.head_model = YOLO(head_weight)
        # 颜色模型可选：未提供时灯色只用 HSV 规则
        self.color_model = YOLO(color_weight) if color_weight else None
        self.device = device
        self.imgsz = list(imgsz) if isinstance(imgsz, (list, tuple)) else imgsz
        self.box_conf = float(box_conf)
        self.head_conf = float(head_conf)
        self.color_conf = float(color_conf)

    @staticmethod
    def _run(model, img, imgsz, conf, device):
        kw = dict(verbose=False, conf=conf, device=device)
        if imgsz:
            kw["imgsz"] = imgsz
        r = model.predict(img, **kw)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        return [dict(box=[float(v) for v in b], cls=model.names[int(c)], score=float(p))
                for b, c, p in zip(boxes, cls, confs)]

    def predict(self, img_bgr):
        """返回 dict(boxes=[...], heads=[...], colors=[...])，每项含 box、cls、score；无颜色模型时无 colors 键。"""
        out = dict(boxes=self._run(self.box_model, img_bgr, self.imgsz, self.box_conf, self.device),
                   heads=self._run(self.head_model, img_bgr, self.imgsz, self.head_conf, self.device))
        if self.color_model is not None:
            out["colors"] = self._run(self.color_model, img_bgr, self.imgsz, self.color_conf, self.device)
        return out


def tl_child_main(conn, box_w, head_w, color_w, device, imgsz, box_conf, head_conf, color_conf):
    """红绿灯慢分支独立进程：加载三模型、预热后循环接收 (tag, shape, bytes) 返回预测结果。

    独立进程避免 Ultralytics 预处理/后处理与 GPU 推理在 GIL 和默认 CUDA 流上与主感知争用，
    消除主路回调长尾；父进程退出或管道关闭时进程自动结束。
    """
    try:
        det = TrafficLightDetector(box_w, head_w, device=device, imgsz=imgsz,
                                   box_conf=box_conf, head_conf=head_conf,
                                   color_weight=color_w, color_conf=color_conf)
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        det.predict(dummy)
        conn.send(('ready', None))
    except Exception as e:
        try:
            conn.send(('error', repr(e)))
        except Exception:
            pass
        return
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        if msg is None:
            break
        tag, shape, buf = msg
        img = np.frombuffer(buf, dtype=np.uint8).reshape(shape)
        try:
            out = det.predict(img)
            conn.send(('ok', tag, out))
        except Exception as e:
            try:
                conn.send(('error', tag, repr(e)))
            except Exception:
                break
    try:
        conn.close()
    except Exception:
        pass


def plane_unproject(u, v, K, T, z_plane):
    """像素 -> cf 相机地面系（x 右、y 前、z 上）射线与 z=z_plane 平面的交点；射线与平面不相交时返回 None。

    与 geometry.ground_unproject 的区别是不要求射线朝下，灯框位于相机上方时也能求交。
    """
    R, t = T[:3, :3], T[:3, 3]
    C = -R.T @ t
    dc = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    dv = R.T @ dc
    dz = z_plane - C[2]
    if abs(dv[2]) < 1e-6 or dz * dv[2] <= 0:
        return None
    s = dz / dv[2]
    if s <= 0:
        return None
    return C + s * dv


def head_in_box(head_box, box, expand):
    """灯头中心是否落在灯框按 expand 比例外扩后的范围内。"""
    cx = 0.5 * (head_box[0] + head_box[2])
    cy = 0.5 * (head_box[1] + head_box[3])
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - expand * w <= cx <= box[2] + expand * w
            and box[1] - expand * h <= cy <= box[3] + expand * h)


def vote_color(img_bgr, box, v_min=130, s_min=70, min_lit=12):
    """在框内对高亮高饱和像素按色相投票，返回 (颜色编号, 红/黄/绿占比字典)。

    色相为 OpenCV 的 0..179：红取 h<=8 或 h>=172，黄取 8<h<=32，绿取 32<h<=90。
    亮像素少于 min_lit 时返回未知，远处灯头的框只有几个像素，投票不可靠。
    """
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img_bgr.shape[1], x1), min(img_bgr.shape[0], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return COLOR_UNKNOWN, dict(red=0.0, yellow=0.0, green=0.0)
    roi = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    h = roi[..., 0].astype(int)
    s = roi[..., 1].astype(int)
    v = roi[..., 2].astype(int)
    lit = (v > v_min) & (s > s_min)
    n = int(lit.sum())
    if n < min_lit:
        return COLOR_UNKNOWN, dict(red=0.0, yellow=0.0, green=0.0)
    hl = h[lit]
    red = int(((hl <= 8) | (hl >= 172)).sum())
    yellow = int(((hl > 8) & (hl <= 32)).sum())
    green = int(((hl > 32) & (hl <= 90)).sum())
    tot = max(1, red + yellow + green)
    ratio = dict(red=red / tot, yellow=yellow / tot, green=green / tot)
    best = max(ratio, key=ratio.get)
    cid = dict(red=COLOR_RED, yellow=COLOR_YELLOW, green=COLOR_GREEN)[best] if ratio[best] > 0 else COLOR_UNKNOWN
    return cid, ratio


def corridor_at(lanes, y, lane_width=3.5):
    """自车车道在纵向距离 y 处的左右边界。

    lanes 为 cf 折线列表（x 右、y 前；lane_algo 原始输出口径），每项含 x、y 数组。左侧取 x<0 中最大的，右侧取 x>0 中最小的；
    只有单侧时按名义车道宽补另一侧，两侧都没有时按以自车为中心的直行走廊。
    返回 (左边界, 右边界, 来源)。
    """
    xs = []
    for l in lanes or []:
        yy = np.asarray(l.get("y", []), float)
        xx = np.asarray(l.get("x", []), float)
        if len(yy) < 2:
            continue
        if y <= yy[0]:
            xs.append(float(xx[0]))
        elif y >= yy[-1]:
            xs.append(float(xx[-1]))
        else:
            xs.append(float(np.interp(y, yy, xx)))
    left = max([x for x in xs if x < 0], default=None)
    right = min([x for x in xs if x > 0], default=None)
    if left is None and right is None:
        return -0.5 * lane_width, 0.5 * lane_width, "nominal"
    if left is None:
        return right - lane_width, right, "right_only"
    if right is None:
        return left, left + lane_width, "left_only"
    return left, right, "both"


def model_color(head_box, colors, expand):
    """在灯头框按 expand 外扩的范围内找置信度最高的颜色模型检出，返回颜色编号与置信度。

    无匹配或类别为 other 时返回 COLOR_UNKNOWN，由调用方回退 HSV 投票。
    """
    mine = [c for c in colors if head_in_box(c["box"], head_box, expand)]
    if not mine:
        return COLOR_UNKNOWN, 0.0
    best = max(mine, key=lambda c: c["score"])
    return COLOR_CLASS_IDS.get(best["cls"], COLOR_UNKNOWN), float(best["score"])


def classify(det, img_bgr, lanes, K, T, z_ground=0.0, head_expand=0.3, vehicle_classes=(),
             forward_types=(), light_height=5.0, corridor_margin=0.5, lane_width=3.5,
             v_min=130, s_min=70, min_lit=12):
    """把灯框、灯头与颜色检出合并为逐灯框的判定结果。

    灯色优先取颜色模型在选中灯头框内的检出，模型无匹配或类别为 other 时回退 HSV 阈值投票。
    返回列表，每项 dict：box_class、box_score、box、head_count、head_type、head_score、head_box、
    color、color_source（model / hsv / none）、in_corridor、forward、located、x、y、corridor（来源字符串）。
    """
    heads = det.get("heads", [])
    colors = det.get("colors", [])
    out = []
    for b in det.get("boxes", []):
        mine = [h for h in heads if head_in_box(h["box"], b["box"], head_expand)]
        fwd = [h for h in mine if h["cls"] in forward_types]
        pick = max(fwd or mine, key=lambda h: h["score"]) if mine else None
        color, color_source = COLOR_UNKNOWN, "none"
        if pick is not None:
            color, _ = model_color(pick["box"], colors, head_expand)
            if color != COLOR_UNKNOWN:
                color_source = "model"
            else:
                color, _ = vote_color(img_bgr, pick["box"], v_min=v_min, s_min=s_min, min_lit=min_lit)
                color_source = "hsv"
        cx = 0.5 * (b["box"][0] + b["box"][2])
        cy = 0.5 * (b["box"][1] + b["box"][3])
        p = plane_unproject(cx, cy, K, T, z_ground + light_height)
        located = p is not None
        x = float(p[0]) if located else 0.0
        y = float(p[1]) if located else 0.0
        src = "none"
        in_corridor = False
        if located and y > 1.0:
            xl, xr, src = corridor_at(lanes, y, lane_width)
            in_corridor = bool(xl - corridor_margin <= x <= xr + corridor_margin)
        forward = bool(in_corridor and b["cls"] in vehicle_classes and pick is not None
                       and pick["cls"] in forward_types)
        out.append(dict(box_class=b["cls"], box_score=b["score"], box=list(b["box"]),
                        head_count=len(mine),
                        head_type=pick["cls"] if pick is not None else "",
                        head_score=pick["score"] if pick is not None else 0.0,
                        head_box=list(pick["box"]) if pick is not None else [0.0, 0.0, 0.0, 0.0],
                        color=color, color_source=color_source, in_corridor=in_corridor, forward=forward,
                        located=located, x=x, y=y, corridor=src))
    return out
