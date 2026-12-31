# -*- coding: utf-8 -*-
"""车道线推理：CLRerNet（DLA34，CULane EMA）独立封装与地面反投影。

来源：既有离线试验代码（CLRerNetDet 与 LanePredictor）。改动：仓库与权重路径
由构造参数传入，几何函数从 geometry 导入。
CLRerNet 不依赖 mmcv/mmdet，用最小 stub 加载官方代码与权重。
"""
import importlib.util
import os
import sys
import types
from contextlib import nullcontext as _nullcontext

import cv2
import numpy as np
import torch
import torch.nn as nn

_MODS = {}

CROP_TOP_FULL = 988.0   # CLRerNet 裁剪上边（3840x2160 坐标）
FULL_H = 2160.0


def _mk(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    if "." in name:
        parent, attr = name.rsplit(".", 1)
        if parent in sys.modules:
            setattr(sys.modules[parent], attr, m)
    return m


class _ConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1,
                 groups=1, bias="auto", norm_cfg=None, act_cfg=dict(type="ReLU"), inplace=True, **kw):
        super().__init__()
        if bias == "auto":
            bias = norm_cfg is None
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation,
                              groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1) if norm_cfg is not None else None
        self.activate = nn.ReLU(inplace=inplace) if act_cfg is not None else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.activate is not None:
            x = self.activate(x)
        return x


class _Reg:
    def register_module(self, name=None, force=False):
        def deco(cls):
            return cls
        return deco

    def build(self, cfg, default_args=None):
        if cfg is None:
            return None
        if hasattr(cfg, "items"):
            t = cfg.get("type")
            kw = {k: v for k, v in cfg.items() if k != "type"}
            if t == "CLRerNetAnchorGenerator":
                return _MODS["anchor"].CLRerNetAnchorGenerator(**kw)
            if t == "ROIGather":
                return _MODS["attn"].ROIGather(**kw)
            return nn.Identity()
        return nn.Identity()


def _install_stubs():
    if "mmcv" in sys.modules and getattr(sys.modules["mmcv"], "_clr_stub", False):
        return
    if "mmcv" in sys.modules:
        return
    mmcv = _mk("mmcv"); mmcv._clr_stub = True
    cnn = _mk("mmcv.cnn"); cnn.ConvModule = _ConvModule
    _mk("mmcv.cnn.bricks")
    tr = _mk("mmcv.cnn.bricks.transformer")

    def build_attention(cfg):
        if hasattr(cfg, "items"):
            cf = dict(cfg)
            cf.pop("type", None)
            return _MODS["attn"].ROIGather(**cf)
        return cfg
    tr.build_attention = build_attention

    _mk("mmdet")
    reg = _mk("mmdet.registry")
    reg.MODELS = _Reg(); reg.TASK_UTILS = _Reg(); reg.TRANSFORMS = _Reg()
    _mk("mmdet.models")
    _mk("mmdet.models.dense_heads")
    bdh = _mk("mmdet.models.dense_heads.base_dense_head")
    bdh.BaseDenseHead = nn.Module
    st = _mk("mmdet.structures")
    st.SampleList = list

    def nms_py(boxes, scores, overlap=50, top_k=4):
        boxes = boxes.detach().float().cpu()
        scores = scores.detach().float().cpu()
        order = torch.argsort(scores, descending=True)
        keep = []
        suppressed = torch.zeros(len(scores), dtype=torch.bool)
        xs = boxes[:, 5:5 + 72].numpy()
        starts = (boxes[:, 2].numpy() * 71.0 + 0.5).astype(int)
        lens = (boxes[:, 4].numpy() + 0.5).astype(int)
        for idx in order.tolist():
            if suppressed[idx]:
                continue
            keep.append(idx)
            if len(keep) >= top_k:
                break
            sa, la = starts[idx], lens[idx]
            ea = sa + la - 1
            for j in range(len(scores)):
                if suppressed[j] or j == idx or keep and j in keep:
                    continue
                sb, lb = starts[j], lens[j]
                eb = sb + lb - 1
                s0 = max(sa, sb); e0 = min(min(ea, eb), 71)
                if e0 < s0:
                    continue
                dist = np.abs(xs[idx, s0:e0 + 1] - xs[j, s0:e0 + 1]).sum()
                if dist < overlap * (e0 - s0 + 1):
                    suppressed[j] = True
        keep_t = torch.zeros(len(scores), dtype=torch.long)
        keep_t[:len(keep)] = torch.tensor(keep, dtype=torch.long)
        parent = torch.zeros(len(scores), dtype=torch.long)
        return keep_t, len(keep), parent
    nm = _mk("nms"); nm.nms = nms_py

    # skeleton parent packages for repo modules
    for p in ("libs", "libs.models", "libs.models.dense_heads", "libs.models.layers",
              "libs.models.backbones", "libs.models.necks", "libs.utils"):
        if p not in sys.modules:
            _mk(p)


def _load_source(name, relpath, repo):
    path = os.path.join(repo, relpath)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_repo_modules(repo):
    if _MODS:
        return
    _install_stubs()
    _MODS["lane_utils"] = _load_source("libs.utils.lane_utils", "libs/utils/lane_utils.py", repo)
    _MODS["seg"] = _load_source("libs.models.dense_heads.seg_decoder",
                               "libs/models/dense_heads/seg_decoder.py", repo)
    _MODS["attn"] = _load_source("libs.models.layers.attentions",
                                "libs/models/layers/attentions.py", repo)
    _MODS["anchor"] = _load_source("libs.core.anchor.anchor_generator",
                                  "libs/core/anchor/anchor_generator.py", repo)
    _MODS["head"] = _load_source("libs.models.dense_heads.clrernet_head",
                                 "libs/models/dense_heads/clrernet_head.py", repo)
    _MODS["fpn"] = _load_source("libs.models.necks.clrernet_fpn",
                               "libs/models/necks/clrernet_fpn.py", repo)
    _MODS["dla"] = _load_source("libs.models.backbones.dla",
                               "libs/models/backbones/dla.py", repo)


class _AttrDict(dict):
    def __getattr__(self, k):
        return self[k]

    def __setattr__(self, k, v):
        self[k] = v


class CLRerNetDet:
    def __init__(self, repo, ckpt=None, device=None, conf=None, crop_top=988, out_w=800, out_h=320,
                 amp=False, engine=None):
        _load_repo_modules(repo)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.out_w, self.out_h = out_w, out_h
        self.crop_top = crop_top
        self.amp = bool(amp) and self.device.type == "cuda"
        self.engine_path = engine
        self.head = self._make_head(conf)
        self.trt_context = None
        self.trt_engine = None
        if engine:
            self._init_engine(engine)
            self.model = None
            self.missing = []
            self.unexpected = []
            return
        if not ckpt:
            raise ValueError("未指定 TensorRT 引擎时必须提供 CLRerNet 权重")
        self.backbone = _MODS["dla"].DLANet(dla="dla34", pretrained=False,
                                             levels=[1, 1, 1, 2, 2, 1],
                                             in_channels=[16, 32, 64, 128, 256, 512])
        self.neck = _MODS["fpn"].CLRerNetFPN([128, 256, 512], 64, 3)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        model_sd = {}
        for k, v in sd.items():
            if k.startswith("backbone."):
                model_sd["backbone." + k[len("backbone."):]] = v
            elif k.startswith("neck."):
                model_sd["neck." + k[len("neck."):]] = v
            elif k.startswith("bbox_head."):
                model_sd["bbox_head." + k[len("bbox_head."):]] = v
        wrapper = nn.Module()
        wrapper.backbone = self.backbone
        wrapper.neck = self.neck
        wrapper.bbox_head = self.head
        missing, unexpected = wrapper.load_state_dict(model_sd, strict=False)
        self.missing = list(missing)
        self.unexpected = list(unexpected)
        self.model = wrapper.to(self.device).eval()
        # 将模型中的彩图预处理参数（BGR 0..1）
        self.mean = torch.zeros(1, 3, 1, 1, device=self.device)
        self.std = torch.full((1, 3, 1, 1), 255.0, device=self.device)

    def _make_head(self, conf):
        cfg = _AttrDict(
            type="ROIGather",
        )
        test_cfg = _AttrDict(conf_threshold=0.43 if conf is None else conf,
                             use_nms=True, as_lanes=False, extend_bottom=True,
                             nms_thres=50, nms_topk=4, ori_img_w=1640, ori_img_h=590,
                             cut_height=270)
        return _MODS["head"].CLRerHead(
            anchor_generator=dict(type="CLRerNetAnchorGenerator", num_priors=192, num_points=72),
            img_w=self.out_w, img_h=self.out_h, prior_feat_channels=64, fc_hidden_dim=64, num_fc=2,
            refine_layers=3, sample_points=36, attention=cfg,
            loss_cls=dict(type="none", loss_weight=2.0),
            loss_bbox=dict(type="none", loss_weight=0.2),
            loss_iou=dict(type="none", loss_weight=4.0),
            loss_seg=dict(type="none", loss_weight=0.0),
            train_cfg=None, test_cfg=test_cfg)

    def _init_engine(self, engine_path):
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        self.trt_runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as fh:
            data = fh.read()
        engine = self.trt_runtime.deserialize_cuda_engine(data)
        if engine is None:
            raise RuntimeError("CLRerNet TensorRT 引擎加载失败：%s" % engine_path)
        self.trt_engine = engine
        self.trt_context = engine.create_execution_context()
        self.trt_input_name = None
        self.trt_input_shape = None
        self.trt_outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)
            shape = tuple(int(v) for v in engine.get_tensor_shape(name))
            if mode == trt.TensorIOMode.INPUT:
                self.trt_input_name = name
                self.trt_input_shape = shape
            else:
                t = torch.empty(shape, device=self.device, dtype=torch.float32)
                self.trt_outputs[name] = t
                self.trt_context.set_tensor_address(name, t.data_ptr())
        want = tuple(self.trt_input_shape) if self.trt_input_shape else None
        if want != (1, 3, self.out_h, self.out_w):
            raise ValueError("CLRerNet 引擎输入尺寸 %s 与期望 (1,3,%d,%d) 不符" % (
                want, self.out_h, self.out_w))
        for name in ("cls_logits", "anchor_params", "lengths", "xs"):
            if name not in self.trt_outputs:
                raise ValueError("CLRerNet 引擎缺少输出：%s" % name)
        # 将用于后处理的 head 缓冲（prior_ys 等）放到同一设备
        self.head = self.head.to(self.device).eval()
        self.trt_stream = torch.cuda.Stream()

    @torch.no_grad()
    def predict_raw(self, img_bgr, crop_top=None, conf=None, return_all=False):
        """img_bgr: HxWx3 uint8 BGR; 返回 lanes 列表：每项 dict(points_model Nx2, score)；
        points_model 为模型坐标系归一化 (x_norm∈[0,1], y_norm∈[0,1] 对应 ori 590 全图坐标)。"""
        if crop_top is None:
            crop_top = self.crop_top
        H, W = img_bgr.shape[:2]
        crop = img_bgr[crop_top:H, :, :]
        x = cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        if self.trt_context is not None:
            xt = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).to(self.device).float()[None] / 255.0
            cur = torch.cuda.current_stream()
            self.trt_stream.wait_stream(cur)
            self.trt_context.set_tensor_address(self.trt_input_name, xt.data_ptr())
            self.trt_context.execute_async_v3(self.trt_stream.cuda_stream)
            self.trt_stream.synchronize()
            pred_dict = {k: self.trt_outputs[k] for k in ("cls_logits", "anchor_params", "lengths", "xs")}
            if conf is not None:
                old = self.head.test_cfg["conf_threshold"]
                self.head.test_cfg["conf_threshold"] = conf
            lanes_all, scores_all = self.head.get_lanes(pred_dict, as_lanes=False, extend_bottom=True)
        else:
            x = torch.from_numpy(x).to(self.device).float().permute(2, 0, 1)[None]
            x = (x - self.mean) / self.std
            # amp=True 时在 CUDA 上用 autocast FP16 跑前向，权重保持 FP32
            ctx = torch.autocast("cuda", dtype=torch.float16) if self.amp else _nullcontext()
            with ctx:
                feats = self.model.backbone(x)
                feats = self.model.neck(feats)
                if conf is not None:
                    old = self.head.test_cfg["conf_threshold"]
                    self.head.test_cfg["conf_threshold"] = conf
                preds = self.head.forward(feats)
                pred_dict = preds[-1]
                lanes_all, scores_all = self.head.get_lanes(pred_dict, as_lanes=False, extend_bottom=True)
        if conf is not None:
            self.head.test_cfg["conf_threshold"] = old
        res = []
        for pts, sc in zip(lanes_all[0], scores_all[0]):
            pts = pts.cpu().numpy()
            res.append(dict(points_model=pts, score=float(sc)))
        if return_all:
            return res, pred_dict
        return res

    def to_image_points(self, lane_points_model, crop_top=None):
        """模型归一化点 -> s31a 全分辨率图像像素 (u,v)。
        y_norm 为 CULane 全图归一化（cut_height/590 .. 1）；先还原模型 320 行裁剪行号分数，再映射回 s31a 裁剪区。"""
        if crop_top is None:
            crop_top = self.crop_top
        H = 2160; W = 3840
        pts = np.asarray(lane_points_model, float)
        x_norm = pts[:, 0]
        y_norm = pts[:, 1]
        # CULane 像素行 -> 裁剪后 320 行分数
        y_crop_px = y_norm * 590.0 - 270.0
        f = np.clip(y_crop_px / 320.0, 0.0, 1.0)
        v = crop_top + f * (H - crop_top)
        u = x_norm * W
        return np.stack([u, v], axis=1)


def _ground_pts(u, v, K, T, z_ground=0.0):
    """像素 -> cf 相机地面系点（x 右、y 前、z 上，z = z_ground）；出消息前由 perception_node 转 ego FLU。"""
    R, t = T[:3, :3], T[:3, 3]
    C = -R.T @ t
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], 1)
    dv = dc @ R
    ok = dv[:, 2] < -1e-6
    s = (z_ground - C[2]) / np.where(ok, dv[:, 2], -1e-6)
    P = C[None] + s[:, None] * dv
    ok &= (P[:, 1] > 1.0) & (P[:, 1] < 100.0) & (np.abs(P[:, 0]) < 30.0)
    return P[ok]


def _resample(P):
    """cf 折线（y 前）按 y 重采样：仅取 y 单调上升段，步长 0.5 m。"""
    if len(P) < 2:
        return None
    y = P[:, 1]
    if not np.all(np.diff(y) > 1e-4):
        idx = np.argsort(y)
        P = P[idx]
        y = P[:, 1]
        keep = np.concatenate([[True], np.diff(y) > 1e-4])
        P = P[keep]
        y = P[:, 1]
    if len(P) < 2 or y[-1] - y[0] < 3.0:
        return None
    y_grid = np.arange(max(3.0, y[0]), min(50.0, y[-1]) + 1e-6, 0.5)
    if len(y_grid) < 4:
        return None
    return np.interp(y_grid, y, P[:, 0]), y_grid


class LanePredictor:
    """在 1280x720 去畸变图上推理车道线，反投影到地面，返回 cf 折线（x 右、y 前，非 ego）。"""

    def __init__(self, repo, ckpt=None, device="cuda", conf=None, amp=False, engine=None):
        self.det = CLRerNetDet(repo=repo, ckpt=ckpt, device=device, conf=conf, amp=amp, engine=engine)

    def predict(self, small, K, T, z_ground=0.0):
        """small: 1280x720 去畸变图；K、T 为该尺寸下的内参与外参。

        返回列表，每项 dict(score, x, y, z)：cf 地面折线（x 向右、y 向前，m）；perception_node 经 cf_to_ego 转 ego FLU 后发布。
        """
        H, W = small.shape[:2]
        crop_top = int(round(CROP_TOP_FULL * H / FULL_H))
        lanes = self.det.predict_raw(small, crop_top=crop_top)
        out = []
        for l in lanes:
            pts = np.asarray(l["points_model"], float)
            if len(pts) < 2:
                continue
            # 模型归一化坐标 -> 裁剪区行 -> 当前图像像素（与 CLRerNetDet.to_image_points 同一映射）
            y_crop = pts[:, 1] * 590.0 - 270.0
            f = np.clip(y_crop / 320.0, 0.0, 1.0)
            v = crop_top + f * (H - crop_top)
            u = pts[:, 0] * W
            P = _ground_pts(u, v, K, T, z_ground)
            r = _resample(P) if len(P) >= 2 else None
            if r is None:
                continue
            out.append(dict(score=float(l["score"]), x=r[0], y=r[1], z=float(z_ground)))
        return out
