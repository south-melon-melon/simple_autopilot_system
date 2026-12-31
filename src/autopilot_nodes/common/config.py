# -*- coding: utf-8 -*-
"""配置读取与节点运行入口。"""
import argparse
import math
import os

import yaml

from autopilot_nodes import bootstrap


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            if key_node.tag == 'tag:yaml.org,2002:merge':
                continue
            key = self.construct_object(key_node, deep=deep)
            if key in keys:
                raise ValueError(f"重复配置项 {key!r} ({key_node.start_mark})")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def default_config_path():
    return os.environ.get("AP_CONFIG") or os.path.join(bootstrap.ROOT, "config", "system.yaml")


def _read_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_ConfigLoader)


def profiles_dir():
    return os.path.join(bootstrap.ROOT, "config", "vehicles")


def _profile_dirs():
    """基础档案目录与本地扩展包内的车型档案目录（存在时参与查找）。"""
    dirs = [profiles_dir()]
    ext = os.path.join(bootstrap.ROOT, "private")
    if os.path.isdir(ext):
        for name in sorted(os.listdir(ext)):
            cand = os.path.join(ext, name, "config")
            if os.path.isdir(cand) and cand not in dirs:
                dirs.append(cand)
    return dirs


def profile_path(name):
    """车型档案路径。找不到时抛 ValueError 并列出可用档案，不做静默回退。"""
    name = str(name).strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"车型档案名无效：{name!r}")
    for ext in (".yaml", ".yml"):
        for d in _profile_dirs():
            path = os.path.join(d, name + ext)
            if os.path.isfile(path):
                return path
    avail = [p["name"] for p in list_profiles()]
    raise ValueError("找不到车型档案 %r（目录 %s，可用：%s）"
                     % (name, profiles_dir(), ", ".join(avail) or "无"))


def list_profiles():
    """列出全部车型档案：name、path、label、calibrated。

    meta.calibrated 为 false 表示该档案的几何或转向参数尚未实测，生效值可能继承基础配置。
    """
    out = []
    for d in _profile_dirs():
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith((".yaml", ".yml")):
                continue
            name = os.path.splitext(fn)[0]
            path = os.path.join(d, fn)
            meta = {}
            try:
                data = _read_yaml(path)
                if isinstance(data, dict):
                    meta = data.get("meta") or {}
            except Exception:  # noqa: BLE001  档案自身格式错误不应让档案列表整体失败
                meta = {}
            out.append(dict(name=name, path=path,
                            label=str(meta.get("label") or name),
                            calibrated=bool(meta.get("calibrated", False))))
    return out


def _deep_merge(base, over, prefix=""):
    """把车型档案叠加到基础配置：映射逐键递归合并，列表与标量整体替换。

    meta 段只用于档案自身说明（名称、是否实测），不进入运行配置。
    """
    for key, value in over.items():
        if key.startswith("_") or key == "meta":
            continue
        path = (prefix + "." + key) if prefix else key
        cur = base.get(key)
        if isinstance(value, dict) and isinstance(cur, dict):
            _deep_merge(cur, value, path)
        elif isinstance(value, dict):
            base[key] = _deep_merge({}, value, path)
        else:
            base[key] = value
    return base


def apply_private_config(cfg):
    """叠加 private/config 下的本地扩展配置（目录不存在时无影响）。"""
    d = os.path.join(bootstrap.ROOT, "private", "config")
    if not os.path.isdir(d):
        return cfg
    for fn in sorted(os.listdir(d)):
        if not fn.endswith((".yaml", ".yml")):
            continue
        over = _read_yaml(os.path.join(d, fn))
        if isinstance(over, dict):
            _deep_merge(cfg, over)
    return cfg


def _apply_private_profile(cfg, name):
    """叠加本地扩展包内的同名车型档案（private/*/config/vehicles/<name>.yaml）。"""
    ext = os.path.join(bootstrap.ROOT, "private")
    if not name or not os.path.isdir(ext):
        return
    for sub in sorted(os.listdir(ext)):
        path = os.path.join(ext, sub, "config", "vehicles", name + ".yaml")
        if os.path.isfile(path):
            over = _read_yaml(path)
            if isinstance(over, dict):
                _deep_merge(cfg, over)


def apply_profile(cfg, name):
    """在已读取的基础配置上叠加车型档案，记录到 cfg['_profile']；name 为空表示不叠加。"""
    name = (name or "").strip()
    cfg["_profile"] = None
    if not name:
        return cfg
    path = profile_path(name)
    over = _read_yaml(path)
    if not isinstance(over, dict):
        raise ValueError(f"车型档案应为 YAML 映射: {path}")
    _deep_merge(cfg, over)
    _apply_private_profile(cfg, name)
    meta = over.get("meta") or {}
    cfg["_profile"] = dict(name=name, path=path,
                           label=str(meta.get("label") or name),
                           calibrated=bool(meta.get("calibrated", False))
                           if "calibrated" in meta else None)
    return cfg


def profile_name(cfg):
    """当前生效的车型档案名，无档案时返回空串。"""
    info = cfg.get("_profile") if isinstance(cfg, dict) else None
    return str(info.get("name") or "") if isinstance(info, dict) else ""


def load_config(path=None, profile=None):
    """读取基础配置并按车型档案叠加。

    档案来源优先级：load_config 的 profile 参数 > 环境变量 AP_PROFILE。
    环境变量为空串表示不叠加档案，此时各节点使用 config/system.yaml 的取值。
    """
    p = path or default_config_path()
    cfg = _read_yaml(p)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件应为 YAML 映射: {p}")
    for section in ("system", "plan", "sample", "perception", "ego", "control", "camera", "viz"):
        if section in cfg and not isinstance(cfg[section], dict):
            raise ValueError(f"配置项 {section} 应为映射")
    cfg["_root"] = bootstrap.ROOT
    cfg["_config_path"] = os.path.abspath(p)
    apply_private_config(cfg)
    name = profile if profile is not None else os.environ.get("AP_PROFILE", "")
    apply_profile(cfg, name)
    apply_env_overrides(cfg)
    _validate_config(cfg)
    return cfg


def _bool_value(value):
    value = value.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(value)


def _validate_config(cfg):
    system = cfg.get("system", {})
    if system.get("data_source", "phone") not in ("phone", "sample"):
        raise ValueError("system.data_source 应为 phone 或 sample")
    plan = cfg.get("plan", {})
    if plan.get("mode", "core") not in ("core", "legacy"):
        raise ValueError("plan.mode 应为 core 或 legacy")
    for section, keys in (
            ("system", ("stale_s", "plan_hz", "control_hz", "vehicle_hz")),
            ("sample", ("fps",))):
        for key in keys:
            value = cfg.get(section, {}).get(key, 1.0)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{section}.{key} 应为有限正数")
    junction = plan.get("junction", {})
    if not isinstance(junction, dict) or type(junction.get("enabled", False)) is not bool:
        raise ValueError("plan.junction 应为映射，enabled 应为布尔值")
    if type(cfg.get("control", {}).get("use_traj", True)) is not bool:
        raise ValueError("control.use_traj 应为布尔值")
    source = camera_source(cfg)
    if source not in ("legacy", "phone", "yipai"):
        raise ValueError("camera.source 应为 legacy、phone 或 yipai")
    if source == "yipai" and not all(cfg["camera"].get(key) for key in ("input_topic", "input_calib")):
        raise ValueError("yipai 模式需配置前视 camera.input_topic 和 camera.input_calib")
    if source in ("phone", "yipai"):
        topic = cfg["camera"].get("input_topic")
        if topic and (not isinstance(topic, str) or not topic.endswith("/image_capture")):
            raise ValueError("camera.input_topic 必须指向使用采样时间戳的 /image_capture 话题")
    _validate_geometry(cfg)


def _validate_geometry(cfg):
    """校验随车型变化的几何与转向参数。

    车型档案叠加时最容易出错的是单位与口径：转角写成弧度、半宽填成车宽、
    steer_table 未覆盖 [-1, 1] 都被这里拦住，错误信息带上档案名便于定位。
    """
    prof = profile_name(cfg)
    where = f"车型档案 {prof}" if prof else "基础配置"
    for section, key, low in (
            ("plan", "ego_half_len", 0.5), ("plan", "rear_overhang", 0.0),
            ("plan", "ego_half_width", 0.5), ("control", "wheelbase", 1.0),
            ("control", "max_wheel_deg", 1.0)):
        value = cfg.get(section, {}).get(key)
        if value is None:
            # 叠加档案时几何键必须能从基础配置或档案取到；无档案的部分配置（如单测）不强制
            if prof:
                raise ValueError(f"{where} 缺少 {section}.{key}")
            continue
        if type(value) not in (float, int) or not math.isfinite(value) or value <= low:
            raise ValueError(f"{where} 的 {section}.{key} 应为大于 {low} 的有限数，当前 {value!r}")
    tbl = cfg.get("control", {}).get("steer_table")
    if tbl is None and not prof:
        return
    if not isinstance(tbl, list) or len(tbl) < 2:
        raise ValueError(f"{where} 的 control.steer_table 至少需要两个点")
    pairs = []
    for item in tbl:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{where} 的 control.steer_table 每项应为 [steer, 前轮转角]，当前 {item!r}")
        steer, ang = item
        if type(steer) not in (float, int) or type(ang) not in (float, int):
            raise ValueError(f"{where} 的 control.steer_table 数值应为数字，当前 {item!r}")
        if not (math.isfinite(steer) and math.isfinite(ang)) or not -1.0 <= steer <= 1.0:
            raise ValueError(f"{where} 的 control.steer_table 的 steer 应为 [-1, 1] 内的有限数，当前 {item!r}")
        pairs.append((float(steer), float(ang)))
    pairs.sort()
    for (s0, a0), (s1, a1) in zip(pairs, pairs[1:]):
        if s1 == s0:
            raise ValueError(f"{where} 的 control.steer_table 存在重复 steer={s0}")
        if a1 <= a0:
            raise ValueError(f"{where} 的 control.steer_table 前轮转角应随 steer 递增，"
                             f"当前 {s0}->{a0} 与 {s1}->{a1}")
    if pairs[0][0] > -1.0 or pairs[-1][0] < 1.0:
        raise ValueError(f"{where} 的 control.steer_table 需覆盖 steer 全量程 [-1, 1]")
    max_wheel = float(cfg["control"]["max_wheel_deg"])
    if max_wheel > abs(pairs[-1][1]) or max_wheel > abs(pairs[0][1]):
        raise ValueError(f"{where} 的 control.max_wheel_deg={max_wheel} 超出 steer_table 可达转角 "
                         f"[{pairs[0][1]}, {pairs[-1][1]}]")


def apply_env_overrides(cfg):
    """将启动器环境变量应用到各节点共同的配置。"""
    cfg.setdefault("sample", {})
    for name, path, parser in (
            ("AP_DATA_SOURCE", ("system", "data_source"), str),
            ("AP_CAMERA_SOURCE", ("camera", "source"), str),
            ("AP_CAMERA_TOPIC", ("camera", "input_topic"), str),
            ("AP_CAMERA_CALIB", ("camera", "input_calib"), str),
            ("AP_SAMPLE_VEHICLE", ("sample", "vehicle"), str),
            ("AP_SAMPLE_CLIP", ("sample", "clip"), str),
            ("AP_SAMPLE_CLIPS", ("sample", "clips"),
             lambda value: [c.strip() for c in value.split(",") if c.strip()]),
            ("AP_SAMPLE_ONCE", ("sample", "once"), _bool_value),
            ("AP_SAMPLE_SEGMENT_BASE", ("sample", "segment_base"), int),
            ("AP_SAMPLE_FPS", ("sample", "fps"), float),
            ("AP_PLAN_MODE", ("plan", "mode"), str),
            ("AP_PLAN_JUNCTION", ("plan", "junction", "enabled"), _bool_value),
            ("AP_TL_MODE", ("perception", "traffic_light", "mode"), str),
            ("AP_TL_ENABLED", ("perception", "traffic_light", "enabled"), _bool_value),
            ("AP_RISK_ENABLED", ("perception", "risk", "enabled"), _bool_value),
            ("AP_TL_HZ", ("perception", "traffic_light", "hz"), float),
            ("AP_EGO_POSE_SOURCE", ("ego", "motion", "pose_source"), str)):
        raw = os.environ.get(name)
        if not raw:
            continue
        section = cfg
        for key in path[:-1]:
            section = section.setdefault(key, {})
            if not isinstance(section, dict):
                raise ValueError(f"{'.'.join(path[:-1])} 应为映射")
        try:
            value = parser(raw)
            if name == "AP_TL_HZ" and (not math.isfinite(value) or value <= 0):
                raise ValueError(raw)
        except ValueError as exc:
            raise ValueError(f"环境变量 {name} 的值无效: {raw!r}") from exc
        section[path[-1]] = value


def resolve_path(cfg, p):
    """相对路径按工程根目录解析。"""
    if not p:
        return p
    if os.path.isabs(p):
        return p
    return os.path.normpath(os.path.join(cfg.get("_root", bootstrap.ROOT), p))


def camera_source(cfg):
    if cfg.get("system", {}).get("data_source") == "sample":
        return "legacy"
    return cfg.get("camera", {}).get("source", "legacy")


def camera_topic(cfg):
    source = camera_source(cfg)
    if source == "legacy":
        return "/autopilot/camera/image"
    if source == "phone":
        return cfg["camera"].get("input_topic") or "/phone/camera/front/image_capture"
    return cfg["camera"]["input_topic"]


def camera_qos(cfg, depth):
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    reliability = ReliabilityPolicy.BEST_EFFORT if camera_source(cfg) == "yipai" else ReliabilityPolicy.RELIABLE
    return QoSProfile(reliability=reliability, history=HistoryPolicy.KEEP_LAST, depth=depth)


def load_calib(cfg):
    """相机标定。data_source 为 sample 时由样例数据模块给出与发布图像对应的标定。"""
    if str(cfg.get("system", {}).get("data_source", "phone")) == "sample":
        from ..sensor_bridge import sample_data
        return sample_data.calibration(cfg)
    camera = cfg["camera"]
    calibration = camera.get("input_calib") if camera_source(cfg) != "legacy" else None
    path = resolve_path(cfg, calibration or camera["calib"])
    with open(path, encoding="utf-8") as f:
        cal = yaml.safe_load(f)
    if not isinstance(cal, dict):
        raise ValueError(f"相机标定文件应为映射：{path}")
    frame_id = cal.get("frame_id")
    if camera_source(cfg) == "yipai" and not (isinstance(frame_id, str) and frame_id.strip()):
        raise ValueError(f"车机前视标定需填写 frame_id：{path}")
    return cal


def camera_input_frame(cfg, cal):
    source = camera_source(cfg)
    if source == "legacy":
        return str(cfg["camera"].get("frame_id", "camera_front"))
    return cal.get("frame_id", "phone_camera")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="配置文件路径，缺省为 config/system.yaml")
    ap.add_argument("--profile", default=None,
                    help="车型档案名（config/vehicles/<名>.yaml），缺省取环境变量 AP_PROFILE")
    args, ros_args = ap.parse_known_args(argv)
    if args.profile:
        # 写入环境变量，使节点内其它读取配置的位置与本节点一致
        os.environ["AP_PROFILE"] = args.profile
    return args, ros_args


def spin(node_cls, cfg, ros_args):
    import rclpy
    rclpy.init(args=ros_args or None)
    node = node_cls(cfg)
    try:
        # 预热 inspect 的模块文件映射缓存：rclpy 日志首次记录调用方信息时会遍历 sys.modules
        # 并对每个文件做 realpath，在本机约 0.7~1.9 s，放在启动阶段避免运行中阻塞定时或工作线程
        try:
            import inspect
            inspect.getframeinfo(inspect.currentframe())
        except Exception:
            pass
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


def stamp_ns(msg):
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def set_stamp(msg, t_ns):
    msg.header.stamp.sec = int(t_ns // 1_000_000_000)
    msg.header.stamp.nanosec = int(t_ns % 1_000_000_000)
