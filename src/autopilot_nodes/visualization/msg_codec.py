# -*- coding: utf-8 -*-
"""可视化网关共用的消息编解码：Foxglove schema 生成、消息转字典、数值信号打平与曲线定义。

CHANNELS 是网关对外发布（Foxglove WebSocket）与上位机可查看的通道表，按“话题 -> 消息类型”登记；
STD_DEFS 列出 autopilot_msgs 之外用到的标准消息定义，autopilot_msgs 定义直接读 src/autopilot_msgs/msg/*.msg。

坐标：本模块不做任何坐标变换，原样转发消息字段（BevGrid/WorldBevGrid 已是 ego FLU 布局，
ix 沿 x 前、iy 沿 y 左，行优先 i=ix*ny+iy）；合成 BEV 图（viz_node）由 viz_node 负责转成
“上为前进方向、左为 y 左正”的屏幕方向。序列曲线 ego.x/ego.y 为世界系 X/Y。
"""
import os

from autopilot_nodes import bootstrap  # noqa: F401  提供 ROOT

TOPIC_IMAGE = '/autopilot/camera/image'
TOPIC_OBJECTS = '/autopilot/perception/objects'
TOPIC_LANES = '/autopilot/perception/lanes'
TOPIC_BEV = '/autopilot/perception/bev'
TOPIC_TL = '/autopilot/perception/traffic_lights'
TOPIC_EGO = '/autopilot/ego/state'
TOPIC_EGO_VEHICLE = '/autopilot/ego/vehicle'
TOPIC_VEHICLE_STATUS = '/autopilot/vehicle/status'
TOPIC_TELEMETRY = '/autopilot/vehicle/telemetry'
TOPIC_MODULE_STATUS = '/autopilot/vehicle/module_status'
TOPIC_WORLD_OBJECTS = '/autopilot/world/objects'
TOPIC_WORLD_LANES = '/autopilot/world/lanes'
TOPIC_WORLD_BEV = '/autopilot/world/bev'
TOPIC_WORLD_STATUS = '/autopilot/world/status'
TOPIC_PREDICTION_OBJECTS = '/autopilot/prediction/objects'
TOPIC_PREDICTION_STATUS = '/autopilot/prediction/status'
TOPIC_PLAN = '/autopilot/plan/state'
TOPIC_CONTROL = '/autopilot/control/command'
TOPIC_SAFETY_STATUS = '/autopilot/safety/status'
TOPIC_DIAGNOSTICS = '/autopilot/diagnostics'
TOPIC_INTENT_REQUEST = '/autopilot/intent/request'
TOPIC_INTENT_SUPPORT = '/autopilot/intent/support'
TOPIC_ANNOTATED = '/autopilot/viz/annotated'
TOPIC_BEV_IMAGE = '/autopilot/viz/bev'
TOPIC_PLAN_PATH = '/autopilot/viz/plan_path'
TOPIC_EGO_ODOM = '/autopilot/viz/ego_odometry'

PRIMITIVES = {'bool', 'byte', 'char', 'float32', 'float64', 'int8', 'uint8', 'int16', 'uint16',
              'int32', 'uint32', 'int64', 'uint64', 'string', 'wstring'}

# Foxglove 以 ros2msg + cdr 解析消息，字段类型与会话名都要写全限定形式。
STD_DEFS = {
    'std_msgs/msg/Header': 'builtin_interfaces/msg/Time stamp\nstring frame_id\n',
    'std_msgs/msg/ColorRGBA': 'float32 r\nfloat32 g\nfloat32 b\nfloat32 a\n',
    'builtin_interfaces/msg/Time': 'int32 sec\nuint32 nanosec\n',
    'builtin_interfaces/msg/Duration': 'int32 sec\nuint32 nanosec\n',
    'sensor_msgs/msg/CompressedImage':
        'std_msgs/msg/Header header\nstring format\nuint8[] data\n',
    'sensor_msgs/msg/Image':
        'std_msgs/msg/Header header\nuint32 height\nuint32 width\nstring encoding\n'
        'uint8 is_bigendian\nuint32 step\nuint8[] data\n',
    'geometry_msgs/msg/Point': 'float64 x\nfloat64 y\nfloat64 z\n',
    'geometry_msgs/msg/Vector3': 'float64 x\nfloat64 y\nfloat64 z\n',
    'geometry_msgs/msg/Quaternion': 'float64 x\nfloat64 y\nfloat64 z\nfloat64 w\n',
    'geometry_msgs/msg/Pose': 'geometry_msgs/msg/Point position\n'
                             'geometry_msgs/msg/Quaternion orientation\n',
    'geometry_msgs/msg/PoseStamped': 'std_msgs/msg/Header header\ngeometry_msgs/msg/Pose pose\n',
    'geometry_msgs/msg/Twist': 'geometry_msgs/msg/Vector3 linear\n'
                               'geometry_msgs/msg/Vector3 angular\n',
    'geometry_msgs/msg/PoseWithCovariance':
        'geometry_msgs/msg/Pose pose\nfloat64[36] covariance\n',
    'geometry_msgs/msg/TwistWithCovariance':
        'geometry_msgs/msg/Twist twist\nfloat64[36] covariance\n',
    'nav_msgs/msg/Path': 'std_msgs/msg/Header header\ngeometry_msgs/msg/PoseStamped[] poses\n',
    'nav_msgs/msg/Odometry':
        'std_msgs/msg/Header header\nstring child_frame_id\n'
        'geometry_msgs/msg/PoseWithCovariance pose\n'
        'geometry_msgs/msg/TwistWithCovariance twist\n',
    'diagnostic_msgs/msg/KeyValue': 'string key\nstring value\n',
    'diagnostic_msgs/msg/DiagnosticStatus':
        'byte level\nstring name\nstring message\nstring hardware_id\n'
        'diagnostic_msgs/msg/KeyValue[] values\n',
    'diagnostic_msgs/msg/DiagnosticArray':
        'std_msgs/msg/Header header\ndiagnostic_msgs/msg/DiagnosticStatus[] status\n',
}

# 通道顺序即 Foxglove channel id 顺序（1 起）。
CHANNELS = {
    TOPIC_ANNOTATED: 'sensor_msgs/msg/CompressedImage',
    TOPIC_BEV_IMAGE: 'sensor_msgs/msg/CompressedImage',
    TOPIC_PLAN_PATH: 'nav_msgs/msg/Path',
    TOPIC_EGO_ODOM: 'nav_msgs/msg/Odometry',
    TOPIC_EGO: 'autopilot_msgs/msg/EgoState',
    TOPIC_EGO_VEHICLE: 'autopilot_msgs/msg/EgoState',
    TOPIC_VEHICLE_STATUS: 'autopilot_msgs/msg/EgoState',
    TOPIC_MODULE_STATUS: 'autopilot_msgs/msg/ModuleStatus',
    TOPIC_OBJECTS: 'autopilot_msgs/msg/Object3DArray',
    TOPIC_LANES: 'autopilot_msgs/msg/LaneArray',
    TOPIC_BEV: 'autopilot_msgs/msg/BevGrid',
    TOPIC_TL: 'autopilot_msgs/msg/TrafficLightArray',
    TOPIC_WORLD_OBJECTS: 'autopilot_msgs/msg/WorldObjects',
    TOPIC_WORLD_LANES: 'autopilot_msgs/msg/WorldLanes',
    TOPIC_WORLD_BEV: 'autopilot_msgs/msg/WorldBevGrid',
    TOPIC_WORLD_STATUS: 'autopilot_msgs/msg/ModuleStatus',
    TOPIC_PREDICTION_OBJECTS: 'autopilot_msgs/msg/PredictionResult',
    TOPIC_PREDICTION_STATUS: 'autopilot_msgs/msg/ModuleStatus',
    TOPIC_PLAN: 'autopilot_msgs/msg/PlanState',
    TOPIC_CONTROL: 'autopilot_msgs/msg/ControlCommand',
    TOPIC_SAFETY_STATUS: 'autopilot_msgs/msg/ModuleStatus',
    TOPIC_DIAGNOSTICS: 'diagnostic_msgs/msg/DiagnosticArray',
    TOPIC_INTENT_REQUEST: 'autopilot_msgs/msg/DrivingIntent',
    TOPIC_INTENT_SUPPORT: 'autopilot_msgs/msg/IntentSupport',
}

# 上位机曲线：id、话题、打平后的字段名、图例名、单位。
SERIES = [
    ('ego.v', TOPIC_EGO, 'v_long', '车速 v_long', 'm/s'),
    ('ego.yaw_rate', TOPIC_EGO, 'yaw_rate', '横摆角速度', 'rad/s'),
    ('ego.steer', TOPIC_EGO, 'steer_deg', '前轮转角反馈', '°'),
    ('ego.x', TOPIC_EGO, 'x', '世界 X', 'm'),
    ('ego.y', TOPIC_EGO, 'y', '世界 Y', 'm'),
    ('plan.v_ref', TOPIC_PLAN, 'v_ref', '规划 v_ref', 'm/s'),
    ('plan.v_set', TOPIC_PLAN, 'v_set', '设定车速 v_set', 'm/s'),
    ('plan.kappa', TOPIC_PLAN, 'kappa_max', '最大曲率', '1/m'),
    ('plan.gap', TOPIC_PLAN, 'gap', '跟车间距', 'm'),
    ('plan.lc_w', TOPIC_PLAN, 'lc_w', '换道进度 lc_w', ''),
    ('ctrl.steer', TOPIC_CONTROL, 'steer', '转向指令 steer', ''),
    ('ctrl.throttle', TOPIC_CONTROL, 'throttle', '油门 throttle', ''),
    ('ctrl.brake', TOPIC_CONTROL, 'brake', '刹车 brake', ''),
    ('ctrl.a_cmd', TOPIC_CONTROL, 'a_cmd', '加速度 a_cmd', 'm/s²'),
    ('ctrl.delta_deg', TOPIC_CONTROL, 'delta_deg', '前轮转角指令', '°'),
    ('veh.steer_deg', TOPIC_TELEMETRY, 'steer_deg', '方向盘转角(遥测)', '°'),
    ('plan.compute_ms', TOPIC_PLAN, 'compute_ms', 'plan 耗时', 'ms'),
    ('world.compute_ms', TOPIC_WORLD_STATUS, 'compute_ms', 'world 耗时', 'ms'),
    ('ctrl.compute_ms', TOPIC_CONTROL, 'compute_ms', 'control 耗时', 'ms'),
]
SERIES_TOPICS = {s[1] for s in SERIES}


def _qualify(t):
    base, suffix = t, ''
    while base.endswith(']'):
        i = base.rindex('[')
        suffix = base[i:] + suffix
        base = base[:i]
    if base in PRIMITIVES:
        return t
    if '/' not in base:
        raise ValueError('消息字段类型缺少包名：%s' % t)
    pkg, name = base.split('/', 1)
    if name.startswith('msg/'):
        return t
    return '%s/msg/%s%s' % (pkg, name, suffix)


def load_defs():
    """读取 autopilot_msgs 的 .msg 定义，字段类型改写为全限定形式。"""
    defs = dict(STD_DEFS)
    msg_dir = os.path.join(bootstrap.ROOT, 'src', 'autopilot_msgs', 'msg')
    for fn in sorted(os.listdir(msg_dir)):
        if not fn.endswith('.msg'):
            continue
        lines = []
        with open(os.path.join(msg_dir, fn), encoding='utf-8') as f:
            for raw in f:
                line = raw.split('#', 1)[0].strip()
                if not line:
                    continue
                parts = line.split()
                parts[0] = _qualify(parts[0])
                lines.append(' '.join(parts))
        defs['autopilot_msgs/msg/%s' % fn[:-4]] = '\n'.join(lines) + '\n'
    return defs


def schema_data(defs, name):
    """本类型定义在前，依赖定义按 MSG: 全限定名 分节追加。"""
    seen, order, stack = set(), [], [name]
    while stack:
        n = stack.pop(0)
        if n in seen:
            continue
        seen.add(n)
        order.append(n)
        for line in defs[n].splitlines():
            parts = line.split()
            if len(parts) >= 2:
                base = parts[0].split('[')[0]
                if base in defs and base not in seen:
                    stack.append(base)
    out = [defs[name]]
    for n in order[1:]:
        out.append('=' * 80 + '\nMSG: %s\n%s' % (n, defs[n]))
    return ''.join(out).encode()


_DEFS = None


def get_defs():
    global _DEFS
    if _DEFS is None:
        _DEFS = load_defs()
    return _DEFS


def _scalar(v):
    if hasattr(v, 'item'):
        try:
            return v.item()
        except Exception:
            pass
    if isinstance(v, (bytes, bytearray)):
        # rosidl 的 byte 字段可能是单字节 bytes，JSON 只能序列化成整数或字符串
        return v[0] if len(v) == 1 else list(v)
    if isinstance(v, float):
        if v != v or v in (float('inf'), float('-inf')):
            return None
        return v
    if isinstance(v, (bool, int, str)):
        return v
    return str(v)


def msg_to_dict(msg, max_array=8, max_depth=5, _depth=0):
    """ROS 消息转可 JSON 序列化的字典；数组只保留前 max_array 项并附总长。"""
    out = {}
    for field, ftype in msg.get_fields_and_field_types().items():
        out[field] = _val_to_json(getattr(msg, field), ftype, max_array, max_depth, _depth)
    if not out:
        return {}
    return out


def _is_sequence(ftype):
    # 该 rosidl 版本用 sequence<T> 表示数组，.msg 文本里是 T[]；两种都要认
    return '[' in ftype or ftype.startswith('sequence<')


def _val_to_json(val, ftype, max_array, max_depth, depth):
    base = ftype.split('[')[0]
    if _is_sequence(ftype) and hasattr(val, '__len__'):
        n = len(val)
        if n == 0 or not _is_msg(val[0]):
            items = [_scalar(x) for x in list(val)[:max_array]]
            if n > max_array:
                items.append('...(+%d)' % (n - max_array))
            return items
        if depth >= max_depth:
            return 'array[%d]' % n
        out = [msg_to_dict(m, max_array, max_depth, depth + 1) for m in list(val)[:min(n, 2)]]
        if n > 2:
            out.append('...(+%d)' % (n - 2))
        return out
    if not _is_msg(val):
        return _scalar(val)
    if depth >= max_depth:
        return '<%s>' % base
    return msg_to_dict(val, max_array, max_depth, depth + 1)


def _is_msg(val):
    return hasattr(val, 'get_fields_and_field_types')


# autopilot_msgs 定义直接读 .msg 文件；标准消息在本版本 rosidl 的 field type 字符串里既出现
# float32 也出现 float、boolean 等写法，打平时按这些别名归为标量。
NUMERIC_TYPES = PRIMITIVES | {'float', 'double', 'boolean'}


def flatten_numeric(msg):
    """把顶层数值/布尔字段打平为 {字段名: 数值}，供曲线采样使用。"""
    out = {}
    flds = getattr(msg, 'get_fields_and_field_types', None)
    if flds is None:
        return out
    for field, ftype in flds().items():
        if _is_sequence(ftype):
            continue
        base = ftype.split('[')[0]
        if base not in NUMERIC_TYPES:
            continue
        v = getattr(msg, field)
        try:
            fv = float(v) if base not in ('bool', 'boolean') else (1.0 if v else 0.0)
        except (TypeError, ValueError):
            continue
        if fv != fv or fv in (float('inf'), float('-inf')):
            continue  # NaN/Inf 不进曲线（JSON 无表示，绘图会断）
        out[field] = fv
    return out
