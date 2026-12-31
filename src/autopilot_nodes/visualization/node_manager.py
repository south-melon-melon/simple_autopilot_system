# -*- coding: utf-8 -*-
"""节点进程管理（上位机后端调用，纯 Python + psutil，不依赖 ROS）。

进程识别按命令行中的模块路径（python -m autopilot_nodes.<module>）匹配，不保存固定 PID：
PID 每轮启动都会变化，只有命令行是稳定的。上位机自己拉起节点时写入 logs/pids.json，
与 tools/nodes/common.ps1 的登记格式一致，stop_all.ps1 可继续使用。

日志约定与 tools/nodes/common.ps1 相同：logs/<name>_out.txt 与 logs/<name>_err.txt；
额外保留上一次运行的 logs/<name>_out.prev.txt / _err.prev.txt，便于节点退出后回看。
"""
import importlib
import json
import os
import subprocess
import sys
import threading
import time

import psutil

from autopilot_nodes import bootstrap
from autopilot_nodes.common import config as ap_config

ROOT = bootstrap.ROOT
LOGS = os.path.join(ROOT, 'logs')
PID_FILE = os.path.join(LOGS, 'pids.json')
REGISTRY_PATH = os.path.join(ROOT, 'private', 'registry.json')
REGISTRY = {}
FEATURES = {}
if os.path.isfile(REGISTRY_PATH):
    with open(REGISTRY_PATH, encoding='utf-8') as _f:
        REGISTRY = json.load(_f)
    FEATURES = REGISTRY.get('features', {})
# 节点定义：name 与 tools/nodes/start_<name>.ps1、logs/<name>_out.txt 一致。
# module 为 None 的条目由外部脚本管理（手机桥接、录播），上位机只显示状态。
# opts 是启动时可切换的选项，key -> (默认值, 命令行附加参数或节点专用参数)。
NODE_SPECS = {
    'camera': dict(module='sensor_bridge.camera_node', ros='autopilot_camera',
                   desc='解码手机前视 JPEG，发布 bgr8 图像与相机内参'),
    'ego': dict(module='localization.ego_node', ros='autopilot_ego',
                desc='统一自车状态 /autopilot/ego/state'),
    'perception': dict(module='perception.perception_node', ros='autopilot_perception',
                       desc='检测、车道线、可行驶区域、红绿灯'),
    'world_model': dict(module='world_model.world_model_node', ros='autopilot_world_model',
                        desc='时序车道与环境模型融合'),
    'prediction': dict(module='prediction.prediction_node', ros='autopilot_prediction',
                       desc='占位预测'),
    'diagnostics': dict(module='diagnostics.diagnostic_node', ros='autopilot_diagnostics',
                        desc='汇总 /autopilot/diagnostics'),
    'plan': dict(module='planning.plan_node', ros='autopilot_plan',
                 desc='多候选规划、安全监控与意图执行'),
    'control': dict(module='control.control_node', ros='autopilot_control',
                    desc='纵横向控制与独立否决'),
    'vehicle': dict(module='vehicle_interface.vehicle_mock_node', ros='autopilot_vehicle_mock',
                    desc='mock 车辆模型'),
    'viz': dict(module='visualization.viz_node', ros='autopilot_viz',
                desc='统一 Web 网关：上位机页面 + Foxglove WebSocket'),
    'panel': dict(module='visualization.panel_node', ros='autopilot_panel',
                  desc='面板写盘'),
    'sample': dict(module='sensor_bridge.sample_node', ros='autopilot_sample',
                   desc='样例数据回放',
                   opts={'vehicle': ('M18', ['--vehicle'])},
                   manual=False),
    'bridge': dict(module=None, cmd=os.path.join(os.environ.get('AP_PHONE_APP_DIR') or 'phone_bridge', 'tools', 'start_ros2.ps1'),
                   desc='手机桥接'),
    'replay': dict(module=None, cmd='tools/replay_phone.py',
                   desc='手机录播回放'),
}

# 运行组合：启动栈后，上位机据此给出待启节点建议与“补全运行栈”按钮。
# profile 为该运行栈默认使用的车型档案（config/vehicles/<名>.yaml），None 表示不叠加档案。
STACKS = {
    'full': dict(label='实车/手机回传', nodes=['camera', 'ego', 'perception', 'world_model',
                                               'prediction', 'diagnostics', 'plan', 'control',
                                               'vehicle', 'viz'],
                 desc='手机桥接或录播 + 感知模型 + mock 车辆接口',
                 profile=None),
    'sample': dict(label='样例数据', nodes=['ego', 'perception', 'world_model', 'prediction',
                                           'diagnostics', 'plan', 'control', 'sample', 'viz'],
                   desc='三种车型样例数据回放，不启动车辆接口与相机',
                   profile='auto'),
    'minimal': dict(label='仅可视化', nodes=['viz'],
                    desc='只运行 Web 网关，看已有话题',
                    profile=None),
}



# 本地扩展注册表：private/registry.json 存在时合并节点、运行栈与环境变量钩子。
EXT_STACK_ENV_HOOKS = []
NODE_SPECS.update(REGISTRY.get("node_specs", {}))
STACKS.update(REGISTRY.get("stacks", {}))
for _mod in REGISTRY.get("manager_extensions", []):
    importlib.import_module(_mod).install(sys.modules[__name__])

def stack_profile(stack, sample_vehicle=None):
    """运行栈的默认车型档案名。返回空串表示不叠加档案。

    sample 栈按样例车型取同名档案（M18 / logi / s31a），档案里没有实测几何时
    合并不改变基础配置取值，只在状态里留下档案名以便追溯。
    """
    spec = STACKS.get(stack) or {}
    prof = spec.get('profile')
    if prof == 'auto':
        return str(sample_vehicle or '').strip().lower()
    return str(prof or '')


def list_profiles():
    return ap_config.list_profiles()

_LOCK = threading.RLock()


def spec_module_args(name, opts):
    """把选项字典转为节点模块的命令行参数列表。"""
    spec = NODE_SPECS.get(name) or {}
    opt_def = spec.get('opts') or {}
    args = []
    for key, val in (opts or {}).items():
        if key not in opt_def:
            continue
        default, flag = opt_def[key]
        if isinstance(flag, list):
            if val not in (None, ''):
                args += flag + [str(val)]
        elif isinstance(flag, str) and flag:
            if bool(val):
                args.append(flag)
    return args


def _pids_file():
    try:
        with open(PID_FILE, encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_pids(items):
    try:
        os.makedirs(LOGS, exist_ok=True)
        with open(PID_FILE, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def register_pid(name, pid, profile=None):
    items = [e for e in _pids_file() if str(e.get('name')) != name
             and int(e.get('pid', -1)) != int(pid)]
    entry = dict(name=name, pid=int(pid))
    if profile:
        entry['profile'] = str(profile)
    items.append(entry)
    _write_pids(items)


def _pid_profile(name):
    """pids.json 里记录的启动档案名（进程环境读不到时的回退来源）。"""
    for e in _pids_file():
        if str(e.get('name')) == name:
            return str(e.get('profile') or '')
    return ''


def proc_profile(name, procs=None):
    """节点进程实际生效的车型档案名，空串表示未叠加档案。

    以进程环境变量 AP_PROFILE 为准（进程可能不是上位机拉起的，如 start_all.ps1）；
    读不到环境变量时回退到 pids.json 里登记的值。
    """
    for p in find_pids(name, procs=procs):
        try:
            val = p.environ().get('AP_PROFILE')
        except Exception:  # noqa: BLE001  跨权限读取环境变量可能失败
            val = None
        if val is not None:
            return str(val)
        break
    return _pid_profile(name)


def unregister_pid(name, pid=None):
    items = _pids_file()
    keep = []
    for e in items:
        if str(e.get('name')) == name and (pid is None or int(e.get('pid', -1)) == int(pid)):
            continue
        keep.append(e)
    _write_pids(keep)


def _cmd_match(name):
    spec = NODE_SPECS.get(name) or {}
    mod = spec.get('module')
    if mod:
        return ('autopilot_nodes.' + mod).lower()
    cmd = spec.get('cmd') or ''
    if cmd.endswith('.py'):
        return os.path.basename(cmd).lower()
    return os.path.basename(cmd).lower()


def _match_cmdline(name, argv):
    """按命令行判断进程是否属于该节点。

    模块节点：python -m autopilot_nodes.<module>，argv 中有 -m 且下一项等于模块名；
    脚本节点（bridge/replay）：argv 任一项以脚本文件名结尾（如 ros2_bridge.py、replay_phone.py）。
    不用简单子串匹配，避免把包含模块名的启动脚本、日志查看命令算作节点进程。
    """
    spec = NODE_SPECS.get(name) or {}
    low = [a.replace('\\', '/').lower() for a in argv]
    mod = spec.get('module')
    if mod:
        target = _module_cmd(mod).lower()
        for i, a in enumerate(low[:-1]):
            if a == '-m' and low[i + 1] == target:
                return True
        return False
    cmd = spec.get('cmd') or ''
    if cmd.endswith('.py'):
        return any(a.endswith(os.path.basename(cmd).lower()) for a in low)
    # powershell 包装脚本 start_ros2.ps1 与其拉起的 python 子进程都算 bridge
    return any('ros2_bridge.py' in a or a.endswith('start_ros2.ps1') for a in low)


def _scan_procs():
    """一次遍历进程表，返回 [(pid, argv)]。只对 python/powershell 进程取命令行，其余跳过。

    psutil.process_iter 传入多个字段时在 Windows 上会触发额外查询；这里先按进程名粗筛，
    再对候选逐个取 cmdline，耗时从秒级降到百毫秒级。网关运行在 viz 进程内，不能排除自身：
    viz 节点本身也要在节点表里显示为运行中。
    """
    out = []
    for p in psutil.process_iter(['pid', 'name']):
        try:
            nm = (p.info.get('name') or '').lower()
            if not (nm.startswith('python') or nm.startswith('powershell') or nm.startswith('pwsh')):
                continue
            argv = p.cmdline()
            if argv:
                out.append((int(p.pid), argv))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def find_pids(name, procs=None):
    """按命令行查找节点进程，返回 psutil.Process 列表（排除当前进程）。procs 传入扫描结果可复用一次扫描。"""
    if procs is None:
        procs = _scan_procs()
    out = []
    for pid, argv in procs:
        if _match_cmdline(name, argv):
            try:
                out.append(psutil.Process(pid))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    return out


def proc_status(name, procs=None):
    pids = find_pids(name, procs=procs)
    if not pids:
        return dict(state='stopped', pid=None, uptime_s=0.0)
    p = pids[0]
    try:
        uptime = time.time() - p.create_time()
    except Exception:
        uptime = 0.0
    ids = [int(x.pid) for x in pids]
    return dict(state='running' if len(ids) == 1 else 'multi', pid=ids[0],
                pids=ids, uptime_s=round(max(0.0, uptime), 1))


def list_nodes(procs=None):
    if procs is None:
        procs = _scan_procs()
    out = []
    for name, spec in NODE_SPECS.items():
        st = proc_status(name, procs=procs)
        out.append(dict(name=name, desc=spec.get('desc', ''), ros=spec.get('ros', ''),
                        module=spec.get('module') or spec.get('cmd', ''),
                        opts={k: v[0] for k, v in (spec.get('opts') or {}).items()},
                        profile=proc_profile(name, procs=procs) if st['state'] != 'stopped' else '',
                        **st))
    return out


def _kill_tree(pid, timeout=3.0):
    try:
        p = psutil.Process(int(pid))
    except psutil.NoSuchProcess:
        return True
    procs = [p] + (p.children(recursive=True) if p.children(recursive=True) else [])
    for q in procs:
        try:
            q.terminate()
        except Exception:
            pass
    gone, alive = psutil.wait_procs(procs, timeout=timeout)
    for q in alive:
        try:
            q.kill()
        except Exception:
            pass
    psutil.wait_procs(alive, timeout=2.0)
    return True


def _rotate_logs(name):
    for suffix in ('_out.txt', '_err.txt'):
        cur = os.path.join(LOGS, name + suffix)
        prev = os.path.join(LOGS, name + suffix.replace('.txt', '.prev.txt'))
        if os.path.exists(cur):
            try:
                if os.path.exists(prev):
                    os.remove(prev)
                os.replace(cur, prev)
            except Exception:
                pass


def start_node(name, opts=None, config=None, *, stack=None, sample_vehicle=None, profile=None):
    """拉起一个节点进程，返回 {ok, pid, name, error}。已运行时先报错，不重复拉起。

    profile 为车型档案名，写入子进程环境变量 AP_PROFILE；为空时取运行栈默认档案
    （stack 的 profile 字段，sample 栈取样例车型同名档案）。档案名在拉起前校验，
    不存在时直接返回错误，不静默回退到基础配置。
    """
    spec = NODE_SPECS.get(name)
    if spec is None:
        return dict(ok=False, error='unknown node: %s' % name)
    if not spec.get('module'):
        return dict(ok=False, error='%s 由外部脚本管理（tools/nodes），上位机不直接拉起' % name)
    if profile is None:
        profile = stack_profile(stack, sample_vehicle) if stack else ''
    profile = str(profile or '').strip()
    if profile:
        try:
            ap_config.profile_path(profile)
        except ValueError as exc:
            return dict(ok=False, error=str(exc))
    with _LOCK:
        pids = find_pids(name)
        if pids:
            return dict(ok=False, error='already running', pid=int(pids[0].pid))
        exe = os.environ.get('AP_PYTHON') or sys.executable
        args = [exe, '-m', _module_cmd(spec['module'])]
        if config:
            args += ['--config', config]
        args += spec_module_args(name, opts or {})
        os.makedirs(LOGS, exist_ok=True)
        _rotate_logs(name)
        env = os.environ.copy()
        env.setdefault('AP_ROOT', ROOT)
        env.setdefault('PYTHONPATH', os.path.join(ROOT, 'src'))
        if profile:
            env['AP_PROFILE'] = profile
        else:
            env.pop('AP_PROFILE', None)
        for hook in EXT_STACK_ENV_HOOKS:
            hook(stack, env)
        if stack in ('sample', 'full'):
            env.pop('AP_PLAN_JUNCTION', None)
            env['AP_DATA_SOURCE'] = 'sample' if stack == 'sample' else 'phone'
            if stack == 'sample' and sample_vehicle:
                env['AP_SAMPLE_VEHICLE'] = str(sample_vehicle)
        out_path = os.path.join(LOGS, name + '_out.txt')
        err_path = os.path.join(LOGS, name + '_err.txt')
        creation = 0
        if sys.platform == 'win32':
            creation = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | \
                getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
        try:
            with open(out_path, 'wb') as fo, open(err_path, 'wb') as fe:
                p = subprocess.Popen(args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=fo, stderr=fe, creationflags=creation,
                                     close_fds=True)
        except Exception as exc:  # noqa: BLE001
            return dict(ok=False, error='spawn failed: %r' % (exc,))
        register_pid(name, p.pid, profile=profile)
        return dict(ok=True, pid=int(p.pid), name=name, profile=profile)


def stop_node(name):
    """停止节点及其子进程（按命令行匹配），返回 {ok, stopped, pids}。"""
    if name not in NODE_SPECS:
        return dict(ok=False, error='unknown node: %s' % name)
    with _LOCK:
        pids = find_pids(name)
        stopped = []
        for p in pids:
            try:
                _kill_tree(p.pid)
                stopped.append(int(p.pid))
            except Exception:
                pass
        unregister_pid(name)
        return dict(ok=bool(stopped), stopped=stopped, pids=stopped)


def restart_node(name, opts=None, config=None, *, stack=None, sample_vehicle=None, profile=None):
    stop_node(name)
    time.sleep(0.6)
    r = start_node(name, opts=opts, config=config, stack=stack, sample_vehicle=sample_vehicle,
                   profile=profile)
    r['restarted'] = True
    return r


def read_log(name, kind='out', tail=200):
    if name not in NODE_SPECS:
        return dict(ok=False, error='unknown node')
    suffix = '_out.txt' if kind == 'out' else '_err.txt'
    path = os.path.join(LOGS, name + suffix)
    if not os.path.exists(path):
        prev = path.replace('.txt', '.prev.txt')
        if os.path.exists(prev):
            path = prev
        else:
            return dict(ok=True, text='', path=path, size=0)
    try:
        size = os.path.getsize(path)
        with open(path, 'rb') as f:
            f.seek(max(0, size - 65536))
            data = f.read().decode('utf-8', 'replace')
        lines = data.splitlines()[-int(tail):]
        return dict(ok=True, text='\n'.join(lines), path=path, size=size)
    except Exception as exc:  # noqa: BLE001
        return dict(ok=False, error=repr(exc))


def _run_ps1(script, timeout=30):
    if not os.path.exists(script):
        return dict(ok=False, error='script not found: %s' % script)
    r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                        '-File', script], capture_output=True, text=True, timeout=timeout,
                       cwd=os.path.dirname(os.path.dirname(script)))
    return dict(ok=r.returncode == 0, stdout=(r.stdout or '').strip(),
                stderr=(r.stderr or '').strip(), returncode=r.returncode)


def _module_cmd(mod):
    """把节点模块名转成 python -m 参数（扩展包使用完整模块路径）。"""
    return mod if '.' in mod and mod.split('.', 1)[0] in REGISTRY.get('extension_packages', []) \
        else 'autopilot_nodes.' + mod


def detect_stack(procs=None):
    """按正在运行的节点推断当前运行栈，用于上位机提示缺哪些节点。"""
    if procs is None:
        procs = _scan_procs()
    running = {n for n in NODE_SPECS if find_pids(n, procs=procs)}
    best, best_score = None, -1
    for key, st in STACKS.items():
        score = len(running & set(st['nodes']))
        if score > best_score:
            best, best_score = key, score
    return dict(running=sorted(running), stack=best if best_score > 0 else None,
                stacks={k: dict(label=v['label'], desc=v['desc'], nodes=v['nodes'])
                        for k, v in STACKS.items()})
