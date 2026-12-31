# -*- coding: utf-8 -*-
"""导出 ONNX 或 TensorRT 引擎（缺省检测 FP16；车道线与可行驶区域引擎固定 FP32）。

检测：Ultralytics 导出，按矩形填充尺寸固定输入（1280x720 图像在 imgsz=640 下为 384x640）。
可行驶区域：YOLOPv2 TorchScript 导出时只保留 2 通道概率图输出，再构建 TensorRT FP32 引擎
（输入 1x3x384x640，输出 1x2x384x640）。
车道线：CLRerNet 用 backbone + neck + head 包装并导出最后一级 4 个张量，再构建 TensorRT FP32 引擎
（输入 1x3x320x800，输出 cls_logits / anchor_params / lengths / xs）。
红绿灯：灯框（subcategory）、灯头（head_subtype）、灯头颜色（head_color）三个 Ultralytics 权重按矩形
填充尺寸导出 FP32 引擎（1280x720 图像在 imgsz=1088 下为 640x1088），输出到 weights/engine/traffic_light。

用法（py312）：
    python tools\\export_models.py --det-weight weights\\detection\\yolo26x_s31a_20260824\\weights\\best.pt --imgsz 640
    python tools\\export_models.py --skip-detection
    python tools\\export_models.py --engine --fp32 --skip-lane
    python tools\\export_models.py --engine --skip-detection --fp32
    python tools\\export_models.py --engine --skip-detection --skip-drivable

引擎文件与 GPU、驱动、TensorRT 版本绑定，换机器或升级后需重新导出。
"""
import argparse
import os
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True
# Ultralytics 导出引擎时会自动安装依赖并升级 numpy、ml_dtypes、onnxruntime，破坏本环境；关闭自动安装
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NODE_SRC = os.path.join(_ROOT, "src")
if _NODE_SRC not in sys.path:
    sys.path.insert(0, _NODE_SRC)
ONNX_DIR = os.path.join(_ROOT, "weights", "onnx")
ENGINE_DIR = os.path.join(_ROOT, "weights", "engine")
_MODELS_DIR = os.environ.get("AP_AUTODRIVE_MODELS_DIR") or os.path.join(_ROOT, "models")


def export_detection(pt, imgsz, out_dir, half=True, rect=True, eval_w=1280, eval_h=720):
    """rect=True 时按 Ultralytics 推理时的矩形填充尺寸导出，与 .pt 推理的计算量一致。"""
    from ultralytics import YOLO
    m = YOLO(pt)
    if rect:
        hh, ww = letterbox_hw(eval_w, eval_h, (imgsz, imgsz))
        shape = [hh, ww]
    else:
        shape = [imgsz, imgsz]
    p = m.export(format="onnx", imgsz=shape, half=half, simplify=False, dynamic=False,
                 opset=17, device=0)
    os.makedirs(os.path.join(out_dir, "detection"), exist_ok=True)
    dst = os.path.join(out_dir, "detection", "%s%s_%dx%d.onnx" % (
        os.path.splitext(os.path.basename(pt))[0], "_fp16" if half else "", shape[0], shape[1]))
    shutil.copyfile(p, dst)
    return dst, shape


def export_engine(pt, imgsz, out_dir, half=True, rect=True, eval_w=1280, eval_h=720, workspace=4):
    """导出 TensorRT 引擎，输出到 weights/engine/detection。"""
    from ultralytics import YOLO
    m = YOLO(pt)
    if rect:
        hh, ww = letterbox_hw(eval_w, eval_h, (imgsz, imgsz))
        shape = [hh, ww]
    else:
        shape = [imgsz, imgsz]
    p = m.export(format="engine", imgsz=shape, half=half, device=0, batch=1,
                 simplify=False, dynamic=False, opset=17, workspace=workspace)
    os.makedirs(os.path.join(out_dir, "detection"), exist_ok=True)
    dst = os.path.join(out_dir, "detection", "%s%s_%dx%d.engine" % (
        os.path.splitext(os.path.basename(pt))[0], "_fp16" if half else "", shape[0], shape[1]))
    shutil.copyfile(p, dst)
    return dst, shape


def export_yolo_engine(pt, imgsz, out_dir, sub, name, half=False, rect=True, eval_w=1280, eval_h=720,
                       workspace=4):
    """把任意 Ultralytics 检测权重按矩形填充尺寸导出为 TensorRT 引擎，输出到 out_dir/sub。"""
    from ultralytics import YOLO
    m = YOLO(pt)
    if rect:
        hh, ww = letterbox_hw(eval_w, eval_h, (imgsz, imgsz))
        shape = [hh, ww]
    else:
        shape = [imgsz, imgsz]
    p = m.export(format="engine", imgsz=shape, half=half, device=0, batch=1,
                 simplify=False, dynamic=False, opset=17, workspace=workspace)
    os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    dst = os.path.join(out_dir, sub, "%s%s_%dx%d.engine" % (name, "_fp16" if half else "_fp32",
                                                            shape[0], shape[1]))
    shutil.copyfile(p, dst)
    return dst, shape


def letterbox_hw(w, h, new_shape=(640, 640)):
    """与 DrivableModel.infer 相同的填充逻辑，返回实际输入高、宽。"""
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = np.mod(new_shape[1] - new_unpad[0], 32)
    dh = np.mod(new_shape[0] - new_unpad[1], 32)
    dw /= 2
    dh /= 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return new_unpad[1] + top + bottom, new_unpad[0] + left + right


def export_drivable(weight, out_dir, half=True, eval_w=1280, eval_h=720):
    model = torch.load(weight, map_location="cpu", weights_only=False).eval().to("cuda")
    if half:
        model = model.half()
    hh, ww = letterbox_hw(eval_w, eval_h)
    dummy = torch.zeros(1, 3, hh, ww, device="cuda", dtype=torch.half if half else torch.float)
    os.makedirs(os.path.join(out_dir, "drivable"), exist_ok=True)
    dst = os.path.join(out_dir, "drivable", "yolopv2" + ("_fp16" if half else "") + ".onnx")
    with torch.no_grad():
        torch.onnx.export(model, dummy, dst, opset_version=17, input_names=["images"],
                          dynamo=False)
    return dst, (hh, ww)


def build_engine_from_onnx(onnx_path, engine_path, workspace=1):
    """用 TensorRT 从 ONNX 构建 FP32 引擎并写盘。"""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fh:
        ok = parser.parse(fh.read())
    if not ok:
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX 解析失败：%s" % "; ".join(errs))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace * (1 << 30)))
    ser = builder.build_serialized_network(network, cfg)
    if ser is None:
        raise RuntimeError("TensorRT 引擎构建失败：%s" % onnx_path)
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, "wb") as fh:
        fh.write(bytes(ser))
    return engine_path


def export_drivable_engine(weight, out_dir, eval_w=1280, eval_h=720):
    """YOLOPv2 -> 仅保留概率图输出的 ONNX -> TensorRT FP32 引擎。"""
    model = torch.load(weight, map_location="cpu", weights_only=False).eval().to("cuda")
    hh, ww = letterbox_hw(eval_w, eval_h)
    dummy = torch.zeros(1, 3, hh, ww, device="cuda")
    onnx_dir = os.path.join(ONNX_DIR, "drivable")
    os.makedirs(onnx_dir, exist_ok=True)
    full_onnx = os.path.join(onnx_dir, "yolopv2_full_tmp.onnx")
    with torch.no_grad():
        torch.onnx.export(model, dummy, full_onnx, opset_version=17, input_names=["images"],
                          dynamo=False)
    import onnx
    from onnx.utils import extract_model
    graph = onnx.load(full_onnx)
    prob_out = None
    for o in graph.graph.output:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        if len(dims) == 4 and dims[1] == 2:
            prob_out = o.name
            break
    if prob_out is None:
        raise RuntimeError("未在 YOLOPv2 ONNX 中找到 2 通道概率图输出")
    onnx_path = os.path.join(onnx_dir, "yolopv2_fp32.onnx")
    extract_model(full_onnx, onnx_path, input_names=["images"], output_names=[prob_out])
    try:
        os.remove(full_onnx)
    except OSError:
        pass
    engine_path = os.path.join(out_dir, "drivable", "yolopv2_fp32.engine")
    build_engine_from_onnx(onnx_path, engine_path)
    return engine_path, onnx_path, (hh, ww)


class _LaneExportWrap(torch.nn.Module):
    def __init__(self, det):
        super().__init__()
        self.backbone = det.backbone
        self.neck = det.neck
        self.head = det.head

    def forward(self, x):
        feats = self.backbone(x)
        feats = self.neck(feats)
        d = self.head.forward(feats)[-1]
        return d["cls_logits"], d["anchor_params"], d["lengths"], d["xs"]


def export_lane_engine(lane_repo, lane_ckpt, out_dir):
    """CLRerNet -> 最后一级 4 个输出张量的 ONNX -> TensorRT FP32 引擎。"""
    from autopilot_nodes.perception.lane_algo import CLRerNetDet
    det = CLRerNetDet(repo=lane_repo, ckpt=lane_ckpt, device="cuda", conf=0.43, amp=False)
    wrap = _LaneExportWrap(det).eval()
    x = torch.zeros(1, 3, det.out_h, det.out_w, device="cuda")
    onnx_dir = os.path.join(ONNX_DIR, "lane")
    os.makedirs(onnx_dir, exist_ok=True)
    onnx_path = os.path.join(onnx_dir, "clrernet_fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(wrap, x, onnx_path, opset_version=17, input_names=["images"],
                          output_names=["cls_logits", "anchor_params", "lengths", "xs"],
                          dynamo=False)
    engine_path = os.path.join(out_dir, "lane", "clrernet_fp32.engine")
    build_engine_from_onnx(onnx_path, engine_path)
    return engine_path, onnx_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-weight", default=os.path.join(
        _ROOT, "weights", "detection", "yolo26x_s31a_20260824", "weights", "best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--drivable-weight", default=os.path.join(
        _MODELS_DIR, "p1_weights", "yolopv2_modelscope", "pytorch_model.pt"))
    ap.add_argument("--lane-repo", default=os.path.join(_MODELS_DIR, "CLRerNet"))
    ap.add_argument("--lane-ckpt", default=os.path.join(_MODELS_DIR, "clrernet_culane_dla34_ema.pth"))
    ap.add_argument("--out", default=None, help="输出目录，缺省 ONNX 为 weights/onnx，引擎为 weights/engine")
    ap.add_argument("--engine", action="store_true", help="导出 TensorRT 引擎（检测缺省 FP16，车道线与可行驶区域固定 FP32）")
    ap.add_argument("--eval-w", type=int, default=1280, help="可行驶区域输入图像宽")
    ap.add_argument("--eval-h", type=int, default=720, help="可行驶区域输入图像高")
    ap.add_argument("--fp32", action="store_true", help="检测导出 FP32；车道线与可行驶区域引擎总是 FP32")
    ap.add_argument("--square", action="store_true", help="检测按正方形 imgsz 导出，缺省按矩形填充尺寸导出")
    ap.add_argument("--skip-detection", action="store_true")
    ap.add_argument("--skip-drivable", action="store_true")
    ap.add_argument("--skip-lane", action="store_true")
    ap.add_argument("--tl-box-weight", default=os.path.join(
        _ROOT, "weights", "traffic_light", "s31a_traffic_light_subcategory_yolo26l_1088_e100_20260414",
        "best.pt"), help="红绿灯灯框权重（subcategory）")
    ap.add_argument("--tl-head-weight", default=os.path.join(
        _ROOT, "weights", "traffic_light", "s31a_traffic_light_head_subtype_yolo26l_1088_e100_20260415",
        "best.pt"), help="红绿灯灯头权重（head_subtype）")
    ap.add_argument("--tl-color-weight", default=os.path.join(
        _ROOT, "weights", "traffic_light", "s31a_traffic_light_head_color_yolo26x_1088_e100_20260414",
        "best.pt"), help="红绿灯灯头颜色权重（head_color）")
    ap.add_argument("--tl-imgsz", type=int, default=1088, help="红绿灯三个模型的训练输入尺寸")
    ap.add_argument("--skip-traffic-light", action="store_true")
    args = ap.parse_args()
    half = not args.fp32
    if args.out is None:
        args.out = ENGINE_DIR if args.engine else ONNX_DIR
    os.makedirs(args.out, exist_ok=True)

    if args.engine:
        if not args.skip_detection:
            try:
                p, shape = export_engine(args.det_weight, args.imgsz, args.out, half=half,
                                         rect=not args.square, eval_w=args.eval_w, eval_h=args.eval_h)
                print("检测引擎：%s（%.1f MB，输入 %dx%d）" % (
                    p, os.path.getsize(p) / 1048576.0, shape[0], shape[1]), flush=True)
            except Exception as e:
                print("检测引擎导出失败：%r" % (e,), flush=True)
        if not args.skip_lane:
            try:
                p, onnx_p = export_lane_engine(args.lane_repo, args.lane_ckpt, args.out)
                print("车道线引擎：%s（%.1f MB，ONNX %s）" % (
                    p, os.path.getsize(p) / 1048576.0, onnx_p), flush=True)
            except Exception as e:
                print("车道线引擎导出失败：%r" % (e,), flush=True)
        if not args.skip_drivable:
            try:
                p, onnx_p, hw = export_drivable_engine(args.drivable_weight, args.out,
                                                       eval_w=args.eval_w, eval_h=args.eval_h)
                print("可行驶区域引擎：%s（%.1f MB，输入 %dx%d，ONNX %s）" % (
                    p, os.path.getsize(p) / 1048576.0, hw[0], hw[1], onnx_p), flush=True)
            except Exception as e:
                print("可行驶区域引擎导出失败：%r" % (e,), flush=True)
        if not args.skip_traffic_light:
            for pt, name in ((args.tl_box_weight, "subcategory"), (args.tl_head_weight, "head_subtype"),
                             (args.tl_color_weight, "head_color")):
                try:
                    p, shape = export_yolo_engine(pt, args.tl_imgsz, args.out, "traffic_light", name,
                                                  half=False, rect=not args.square,
                                                  eval_w=args.eval_w, eval_h=args.eval_h)
                    print("红绿灯 %s 引擎：%s（%.1f MB，输入 %dx%d）" % (
                        name, p, os.path.getsize(p) / 1048576.0, shape[0], shape[1]), flush=True)
                except Exception as e:
                    print("红绿灯 %s 引擎导出失败：%r" % (name, e), flush=True)
        return

    if not args.skip_detection:
        try:
            p, shape = export_detection(args.det_weight, args.imgsz, args.out, half=half,
                                        rect=not args.square, eval_w=args.eval_w, eval_h=args.eval_h)
            print("检测模型：%s（输入 %dx%d）" % (p, shape[0], shape[1]), flush=True)
        except Exception as e:
            print("检测模型导出失败：%r" % (e,), flush=True)
    if not args.skip_drivable:
        try:
            p, hw = export_drivable(args.drivable_weight, args.out, half=half,
                                    eval_w=args.eval_w, eval_h=args.eval_h)
            print("可行驶区域模型：%s（输入 %dx%d）" % (p, hw[0], hw[1]), flush=True)
        except Exception as e:
            print("可行驶区域模型导出失败：%r" % (e,), flush=True)


if __name__ == "__main__":
    main()
