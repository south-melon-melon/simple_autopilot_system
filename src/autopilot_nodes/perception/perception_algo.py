# -*- coding: utf-8 -*-
"""单目前视感知算法：去畸变/缩放、2D 检测、地面反投影 3D 定位、BEV 输出。

来源：既有离线试验代码。改动：几何函数改为从 geometry 导入，
权重路径由构造参数传入，去掉评估用的类别匹配表与物流车缩放函数。
输入只有一路前视图像和对应相机标定；不读取任何真值、点云或原车融合结果。
本模块内部几何（locate_box、bev_from_objects 的输入框、LanePredictor 输出）统一使用相机地面系
cf：x 右、y 前、z 上（与相机外参 T_vehicle_to_camera 同口径），感知节点在出消息处一次经
geometry.cf_to_ego/ego_to_cf 换到 ego（FLU：x 前、y 左、z 上）。
BEV 栅格（bev_from_objects、bev_drivable_from_mask 的返回值）直接按 ego FLU 布局输出：
shape = (BEV_NX, BEV_NY) = (280, 256)，行 ix 对应 x = x_min + (ix+0.5)*res（前），
列 iy 对应 y = y_min + (iy+0.5)*res（左），行优先 i = ix*BEV_NY + iy，与 BevGrid.msg 一致。
"""
import math

import numpy as np
import cv2

from ..common.geometry import BEV, BEV_NX, BEV_NY, rotz, project_vehicle_to_cam, ground_unproject

# 项目类别顺序与编号；class_id 用于感知消息与规划分流（0、1、2 为车辆，其余为障碍）
CLASS_ORDER = ("Car", "Truck", "Bus", "Pedestrian", "Bicycle", "Motorcycle",
               "Cone", "Barrier", "Bollard", "Sign", "Animal", "OtherObstacle")
CLASS_IDS = {name: i for i, name in enumerate(CLASS_ORDER)}

# COCO 检测类别 -> 统一类别；未配置 class_map 时的默认映射，兼容 YOLO11m
COCO_TO_CLASS = {
    "car": "Car",
    "truck": "Truck",
    "bus": "Bus",
    "person": "Pedestrian",
    "bicycle": "Bicycle",
    "motorcycle": "Motorcycle",
}
# 尺寸先验（L,W,H；m）：前 6 类来自 M18 开发组前视框内 GT 中位数（见 结果/03_单目感知/size_priors.json），
# 其余为障碍合并类别的默认值，原始类别可在 config 的 size_prior 中单独覆盖
SIZE_PRIOR = {
    "Car": (4.55, 2.10, 1.52),
    "Truck": (7.70, 2.84, 3.16),
    "Bus": (9.00, 2.90, 3.10),
    "Pedestrian": (0.60, 0.70, 1.60),
    "Bicycle": (1.70, 0.60, 1.40),
    "Motorcycle": (1.85, 0.70, 1.40),
    "Cone": (0.45, 0.45, 0.75),
    "Barrier": (1.80, 0.50, 0.85),
    "Bollard": (0.35, 0.35, 0.65),
    "Sign": (0.60, 0.15, 0.75),
    "Animal": (0.90, 0.40, 0.65),
    "OtherObstacle": (1.00, 0.60, 1.00),
}
DEFAULT_Z_GROUND = 0.0
_IPM_CACHE = {}


class Prep:
    """原始畸变图 -> 去畸变并直接缩放到评估尺寸；输出新内参与映射。"""

    def __init__(self, K, D, out_w=1280, out_h=720, src_w=3840.0):
        self.K = np.asarray(K, float)
        self.D = np.asarray(D, float)
        self.out_w, self.out_h = out_w, out_h
        s = out_w / float(src_w)
        self.scale = s
        Ks = np.array([[self.K[0, 0] * s, 0, self.K[0, 2] * s],
                       [0, self.K[1, 1] * s, self.K[1, 2] * s],
                       [0, 0, 1.0]], float)
        self.K_eval = Ks
        self._map = cv2.initUndistortRectifyMap(self.K, self.D, None, Ks,
                                                (out_w, out_h), cv2.CV_32FC1)
        # 无畸变且尺寸不变时映射为恒等，调用时直接返回原图，省去一次 remap
        self._identity = (not np.any(np.abs(self.D) > 1e-12)) and abs(s - 1.0) < 1e-9

    def __call__(self, img_raw):
        if self._identity and img_raw.shape[1] == self.out_w and img_raw.shape[0] == self.out_h:
            return img_raw
        return cv2.remap(img_raw, self._map[0], self._map[1], cv2.INTER_LINEAR)


class Detector:
    """YOLO 检测封装：模型类别名经 class_map 合并为项目类别，尺寸先验按原始类别查找。"""

    def __init__(self, weight, device=0, imgsz=None, conf=0.25, quantize=None,
                 class_map=None, size_prior=None, group_prior=None):
        from ultralytics import YOLO
        self.model = YOLO(weight)
        self.device = device
        self.imgsz = imgsz
        self.conf = float(conf)
        self.quantize = quantize
        self.class_map = dict(class_map) if class_map else dict(COCO_TO_CLASS)
        self.size_prior = dict(size_prior or {})
        self.group_prior = dict(SIZE_PRIOR if group_prior is None else group_prior)

    def predict(self, img_bgr, conf=None):
        kw = dict(verbose=False, conf=self.conf if conf is None else float(conf),
                  device=self.device)
        if self.imgsz:
            kw["imgsz"] = list(self.imgsz) if isinstance(self.imgsz, (list, tuple)) else int(self.imgsz)
        if self.quantize:
            kw["quantize"] = int(self.quantize)
        r = self.model.predict(img_bgr, **kw)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        out = []
        for b, c, p in zip(boxes, cls, confs):
            name = self.model.names[int(c)]
            if name not in self.class_map:
                continue
            target = self.class_map[name]
            if target not in CLASS_IDS:
                continue
            prior = self.size_prior.get(name, self.group_prior.get(target))
            out.append(dict(box=[float(x) for x in b], raw_cls=name, coco=name, cls=target,
                            class_id=CLASS_IDS[target], raw_class_id=int(c),
                            score=float(p), size_prior=prior))
        return out


def camera_center(T):
    return -T[:3, :3].T @ T[:3, 3]


def locate_box(box, cls, K, T, z_ground=DEFAULT_Z_GROUND, size_prior=None,
               yaw_mode="aligned", use_shift=True, min_x=1.0, max_x=120.0,
               method="contact", img_h=720, hybrid_y_max=35.0):
    """2D 框 -> cf 系 3D 中心 (x右,y前,z上) 与尺寸估计（cf 不是 ego，出消息前须 cf_to_ego）。

    method:
      contact：框底边中心反投影到地面 z=z_ground（目标前表面接触点），沿射线补半车长；
      width  ：框宽 + 类别宽度先验反算深度（fx*W/wpx），沿框中心像素射线反投影；
      hybrid ：底边未触及图像下沿且接触点合理时用 contact，否则用 width。
    yaw_mode='aligned' 取 yaw=pi/2（车头朝前）。
    """
    sp = SIZE_PRIOR if size_prior is None else size_prior
    if isinstance(sp, dict):
        L, W, H = sp.get(cls, (4.5, 2.0, 1.5))
    else:
        L, W, H = [float(v) for v in sp]
    x0, y0, x1, y1 = box
    u_c = 0.5 * (x0 + x1)
    if method == "hybrid":
        touch_bottom = y1 >= img_h - 3
        r_c = locate_box(box, cls, K, T, z_ground, size_prior, yaw_mode, use_shift,
                         min_x, max_x, method="contact", img_h=img_h)
        if (not touch_bottom) and r_c is not None and r_c["y"] <= hybrid_y_max:
            return r_c
        return locate_box(box, cls, K, T, z_ground, size_prior, yaw_mode, use_shift,
                          min_x, max_x, method="width", img_h=img_h)
    if method == "width":
        wpx = max(1.0, x1 - x0)
        d = float(K[0, 0] * W / wpx)  # 相机 z 深度
        R, t = T[:3, :3], T[:3, 3]
        v_c = y0 + 0.575 * (y1 - y0)
        pc = np.array([(u_c - K[0, 2]) / K[0, 0] * d, (v_c - K[1, 2]) / K[1, 1] * d, d])
        pv = R.T @ (pc - t)
        C = camera_center(T)
        dx, dy = pv[0] - C[0], pv[1] - C[1]
        n = math.hypot(dx, dy)
        if n < 1e-3:
            return None
        shift = 0.5 * L if use_shift else 0.0
        if cls in ("Pedestrian", "Bicycle", "Motorcycle"):
            shift = 0.2
        cx, cy = pv[0] + dx / n * shift, pv[1] + dy / n * shift
        cz = z_ground + 0.5 * H
        if not (min_x <= cy <= max_x) or abs(cx) > 80:
            return None
        yaw = math.pi / 2 if yaw_mode == "aligned" else (math.atan2(dy, dx) if yaw_mode == "radial" else float(yaw_mode))
        return dict(x=float(cx), y=float(cy), z=float(cz), L=L, W=W, H=H, yaw=float(yaw),
                    contact=(float(pv[0]), float(pv[1])), range_front=float(math.hypot(cx, cy)))
    # contact
    v_b = y1
    p = ground_unproject(u_c, v_b, K, T, z_ground)
    if p is None:
        return None
    C = camera_center(T)
    dx, dy = p[0] - C[0], p[1] - C[1]
    n = math.hypot(dx, dy)
    if n < 1e-3:
        dx, dy, n = 0.0, 1.0, 1.0
    dx, dy = dx / n, dy / n
    shift = 0.5 * L if use_shift else 0.0
    if cls in ("Pedestrian", "Bicycle", "Motorcycle"):
        shift = 0.3
    cx = p[0] + dx * shift
    cy = p[1] + dy * shift
    cz = z_ground + 0.5 * H
    if not (min_x <= cy <= max_x) or abs(cx) > 80:
        return None
    if yaw_mode == "aligned":
        yaw = math.pi / 2
    elif yaw_mode == "radial":
        yaw = math.atan2(dy, dx)
    else:
        yaw = float(yaw_mode)
    return dict(x=float(cx), y=float(cy), z=float(cz), L=L, W=W, H=H, yaw=float(yaw),
                contact=(float(p[0]), float(p[1])), range_front=float(math.hypot(cx, cy)))


def bev_from_objects(objs, bev=None):
    """cf 系 3D 框 -> ego FLU 布局的 BEV obstacle_probability(0/1) 与 height 网格。

    objs 每项为 cf 框 dict(x 右, y 前, z, L, W, H, yaw 绕 cf +z)；先换到 ego：x_e = y_cf、y_e = -x_cf，
    yaw_e = yaw_cf - pi/2（cf 0 指向右、pi/2 指向前；ego 0 指向前、pi/2 指向左）。
    返回 (obs, hgt) shape (BEV_NX, BEV_NY)，行 ix 对应 ego x 前，列 iy 对应 ego y 左。
    足迹按旋转矩形完整填充：栅格中心落入框局部坐标范围（|lx|<=L/2 且 |ly|<=W/2）即置 1。
    """
    x_min = BEV["x_min"]
    y_min = BEV["y_min"]
    res = BEV["res"]
    nx, ny = BEV_NX, BEV_NY
    obs = np.zeros((nx, ny), np.float32)
    hgt = np.zeros((nx, ny), np.float32)
    for o in objs:
        ex, ey = float(o["y"]), -float(o["x"])
        eyaw = float(o["yaw"]) - math.pi / 2.0
        R = rotz(eyaw)
        half_L, half_W = float(o["L"]) / 2.0, float(o["W"]) / 2.0
        ext_x = abs(R[0, 0]) * half_L + abs(R[0, 1]) * half_W
        ext_y = abs(R[1, 0]) * half_L + abs(R[1, 1]) * half_W
        ix0 = max(0, int(np.floor((ex - ext_x - x_min) / res)))
        ix1 = min(nx - 1, int(np.ceil((ex + ext_x - x_min) / res)))
        iy0 = max(0, int(np.floor((ey - ext_y - y_min) / res)))
        iy1 = min(ny - 1, int(np.ceil((ey + ext_y - y_min) / res)))
        if ix1 < ix0 or iy1 < iy0:
            continue
        gx = x_min + (np.arange(ix0, ix1 + 1) + 0.5) * res
        gy = y_min + (np.arange(iy0, iy1 + 1) + 0.5) * res
        GX, GY = np.meshgrid(gx, gy, indexing="ij")  # (n_ix, n_iy)
        dx = GX - ex
        dy = GY - ey
        lx = R[0, 0] * dx + R[1, 0] * dy
        ly = R[0, 1] * dx + R[1, 1] * dy
        inside = (np.abs(lx) <= half_L) & (np.abs(ly) <= half_W)
        if not inside.any():
            continue
        sub = obs[ix0:ix1 + 1, iy0:iy1 + 1]
        sub[inside] = 1.0
        hsub = hgt[ix0:ix1 + 1, iy0:iy1 + 1]
        hsub[inside] = np.maximum(hsub[inside], float(o["z"] + o["H"] / 2.0))
    return obs, hgt


def bev_drivable_from_mask(mask_prob, K_eval, T, z_ground=DEFAULT_Z_GROUND):
    """可行驶概率图(720x1280) -> ego FLU 布局 BEV 每格 drivable_probability（IPM，地面 z=z_ground）。

    对 ego 格中心 (x 前, y 左) 经 cf_to_ego 的逆变换得到 cf 地面点 (x_cf = -y_e, y_cf = x_e)，
    再按相机外参投影取图像概率。返回 (drivable_prob, valid_mask)，shape (BEV_NX, BEV_NY)；
    图像外或目标太近(<2m)为无效(-1)。"""
    b = BEV
    x_min, x_max = b["x_min"], b["x_max"]
    y_min, y_max = b["y_min"], b["y_max"]
    res = b["res"]
    nx, ny = BEV_NX, BEV_NY
    H, W = mask_prob.shape[:2]
    key = (K_eval.tobytes(), T.tobytes(), float(z_ground),
           x_min, x_max, y_min, y_max, res, nx, ny, H, W)
    ent = _IPM_CACHE.get(key)
    if ent is None:
        xs = x_min + (np.arange(nx) + 0.5) * res
        ys = y_min + (np.arange(ny) + 0.5) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")  # ego (x 前, y 左)
        Xc, Yc = -Y.ravel(), X.ravel()  # ego_to_cf: cf_x = -y_e, cf_y = x_e
        P = np.stack([Xc, Yc, np.full(X.size, z_ground)], axis=1)
        uv, zc_, ok = project_vehicle_to_cam(P, K_eval, T)
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        ok_idx = np.where(ok)[0]
        chunks = []
        # cv2.remap 要求映射数组每维 < 32767；宽 BEV 栅格点数超过该限制时按块投影
        for s0 in range(0, len(ok_idx), 16000):
            idx = ok_idx[s0:s0 + 16000]
            chunks.append((idx, uv[idx, 0].astype(np.float32), uv[idx, 1].astype(np.float32)))
        ent = dict(n=X.size, ok=ok, chunks=chunks)
        _IPM_CACHE[key] = ent
    prob = np.full(ent['n'], -1.0, np.float32)
    mf = mask_prob if mask_prob.dtype == np.float32 else mask_prob.astype(np.float32)
    for idx, u, v in ent['chunks']:
        val = cv2.remap(mf, u[None], v[None], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]
        prob[idx] = val
    return prob.reshape(nx, ny), ent['ok'].reshape(nx, ny)


def _drivable_letterbox(img_bgr):
    """YOLOPv2 预处理：按 640x640 等比缩放并补 114 边，返回图像与还原参数。"""
    h, w = img_bgr.shape[:2]
    new_shape = (640, 640)
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = np.mod(dw, 32), np.mod(dh, 32)
    dw /= 2; dh /= 2
    im = cv2.resize(img_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    meta = dict(h=h, w=w, new_unpad=new_unpad, top=top, left=left)
    return im, meta


def _drivable_post(prob, meta, torch, F):
    """输出概率图 [1,2,H,W] -> 裁掉填充并插值回原图尺寸的可行驶概率。"""
    h, w = meta["h"], meta["w"]
    unpad, top, left = meta["new_unpad"], meta["top"], meta["left"]
    # 通道 0 为背景，通道 1 为可行驶；概率已是 [0,1]，不能再取 sigmoid。
    # 画布四周的填充行不属于原图，先裁掉再插值回原图尺寸。
    da = prob[:, :, top:top + unpad[1], left:left + unpad[0]]
    da = F.interpolate(da, size=(h, w), mode="bilinear")[:, 1]
    return da[0].cpu().numpy().astype(np.float32)


class DrivableModel:
    """YOLOPv2 可行驶区域（BDD 预训练）PyTorch 封装，输出 720x1280 可行驶概率。"""
    def __init__(self, weight, device="cuda"):
        import torch
        import torch.nn.functional as F
        self.torch = torch
        self.F = F
        self.device = device
        self.model = torch.load(weight, map_location="cpu", weights_only=False).eval().to(device)

    def infer(self, img_bgr):
        torch, F = self.torch, self.F
        im, meta = _drivable_letterbox(img_bgr)
        x = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
        x = x.to(self.device)
        with torch.no_grad():
            out = self.model(x)
        return _drivable_post(out[1], meta, torch, F)


class DrivableEngine:
    """YOLOPv2 可行驶区域 TensorRT FP32 引擎封装，接口与 DrivableModel 相同。"""
    def __init__(self, engine_path, device="cuda"):
        import torch
        import torch.nn.functional as F
        import tensorrt as trt
        self.torch = torch
        self.F = F
        self.device = torch.device(device)
        logger = trt.Logger(trt.Logger.WARNING)
        self.trt_runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as fh:
            data = fh.read()
        engine = self.trt_runtime.deserialize_cuda_engine(data)
        if engine is None:
            raise RuntimeError("YOLOPv2 TensorRT 引擎加载失败：%s" % engine_path)
        self.trt_engine = engine
        self.trt_context = engine.create_execution_context()
        self.trt_input_name = None
        self.trt_input_shape = None
        self.trt_output_name = None
        self.trt_output = None
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)
            shape = tuple(int(v) for v in engine.get_tensor_shape(name))
            if mode == trt.TensorIOMode.INPUT:
                self.trt_input_name = name
                self.trt_input_shape = shape
            else:
                if self.trt_output is not None:
                    raise ValueError("YOLOPv2 引擎应只有一个输出，实际多于一个")
                t = torch.empty(shape, device=self.device, dtype=torch.float32)
                self.trt_output_name = name
                self.trt_output = t
                self.trt_context.set_tensor_address(name, t.data_ptr())
        if self.trt_input_name is None or self.trt_output is None:
            raise ValueError("YOLOPv2 引擎输入或输出缺失：%s" % engine_path)
        if len(self.trt_input_shape) != 4 or self.trt_input_shape[1] != 3:
            raise ValueError("YOLOPv2 引擎输入形状异常：%s" % (self.trt_input_shape,))
        self.trt_stream = torch.cuda.Stream()

    def infer(self, img_bgr):
        torch, F = self.torch, self.F
        im, meta = _drivable_letterbox(img_bgr)
        x = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
        x = x.to(self.device)
        if tuple(x.shape) != self.trt_input_shape:
            raise ValueError("YOLOPv2 输入形状 %s 与引擎 %s 不符" % (
                tuple(x.shape), self.trt_input_shape))
        cur = torch.cuda.current_stream()
        self.trt_stream.wait_stream(cur)
        self.trt_context.set_tensor_address(self.trt_input_name, x.data_ptr())
        self.trt_context.execute_async_v3(self.trt_stream.cuda_stream)
        self.trt_stream.synchronize()
        return _drivable_post(self.trt_output, meta, torch, F)
