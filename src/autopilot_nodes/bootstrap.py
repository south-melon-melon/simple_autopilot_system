# -*- coding: utf-8 -*-
r"""节点启动引导：补齐 rclpy 的依赖路径与 Windows DLL 搜索目录。
所有节点在导入 rclpy 与 numpy 之前先导入本模块。

节点用 py312 解释器运行（torch、cv2、ultralytics 在该环境）。rclpy 由 ROS 2 安装目录（C:\dev\ros2_lyrical）
提供，由 local_setup.ps1 写入 PYTHONPATH；它依赖的 em 等包在 ros2_lyrical 环境的 site-packages 里，
需要追加到 sys.path 末尾。追加而不是插入，保证 py312 自己的 numpy、torch 优先。

DLL：py312 解释器启动时 _hashlib 已载入 py312 自己的 libcrypto-3-x64.dll，而 ros2_lyrical 环境的
libssl-3-x64.dll 使用更新的符号，跨环境混用会报 WinError 127。实测 fastdds-3.6.dll 需要的 OpenSSL
符号在 py312 版本里全部存在，因此这里不预载 ros2_lyrical 的 OpenSSL，只把 ROS bin 与 ros2_lyrical
Library\bin（fastdds、fastcdr、tinyxml2 等）加入 DLL 搜索目录。
"""
import ctypes
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

_ROS2_ENV = os.environ.get("AP_ROS2_ENV", sys.prefix)
_ROS2_PREFIX = os.environ.get("AP_ROS2_PREFIX", r"C:\dev\ros2_lyrical")

_ROS2_SITE = os.environ.get("AP_ROS2_SITE", os.path.join(_ROS2_ENV, "Lib", "site-packages"))
if os.path.isdir(_ROS2_SITE) and _ROS2_SITE not in sys.path:
    sys.path.append(_ROS2_SITE)
# 精简安装（只有 C:/dev/ros2_lyrical 前缀）时 rclpy 在该前缀的 Lib/site-packages 下
_ROS2_SITE2 = os.path.join(_ROS2_PREFIX, "Lib", "site-packages")
if os.path.isdir(_ROS2_SITE2) and _ROS2_SITE2 not in sys.path:
    sys.path.append(_ROS2_SITE2)
# 精简安装缺少的 ROS 运行库（spdlog、yaml-cpp 等）可在工程目录内提供，
# 由 AP_ROS_DEPS 指向，缺省为 <工程根>/logs/rosdeps
_ROS_DEPS = os.environ.get("AP_ROS_DEPS", os.path.join(ROOT, "logs", "rosdeps"))
_PHONE_SITE = os.environ.get("AP_PHONE_MSGS_SITE") or os.path.join(
    os.environ.get("AP_PHONE_APP_DIR") or os.path.join(os.path.dirname(ROOT), "phone_bridge"),
    "ros2_ws", "install", "phone_msgs", "lib", "site-packages")
_DLL_DIRECTORIES = []


def _add_dll_dirs():
    if sys.platform != "win32":
        return
    dirs = [
        os.path.join(ROOT, "install", "autopilot_msgs", "bin"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(_PHONE_SITE))), "bin"),
        os.path.join(_ROS2_PREFIX, "bin"),
        os.path.join(_ROS2_ENV, "Library", "bin"),
        os.path.join(_ROS2_ENV, "Scripts"),
        os.path.join(_ROS2_ENV, "bin"),
        _ROS_DEPS,
    ]
    for d in dirs:
        if os.path.isdir(d):
            try:
                _DLL_DIRECTORIES.append(os.add_dll_directory(d))
            except OSError:
                pass
            # fastdds 的传递依赖由加载器按 PATH 查找，追加到 PATH 末尾避免覆盖 py312 自己的库
            if d not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + d


def _preload_py_ssl():
    # 显式先载入 py312 环境自己的 libssl，避免加载器从 PATH 命中 ros2_lyrical 的 libssl
    # （后者依赖更新的 libcrypto 符号，与进程内已载入的 py312 libcrypto 不匹配，报 WinError 127）
    if sys.platform != "win32":
        return
    lib_dir = os.path.join(sys.prefix, "Library", "bin")
    for name in ("libcrypto-3-x64.dll", "libssl-3-x64.dll"):
        path = os.path.join(lib_dir, name)
        if os.path.exists(path):
            try:
                ctypes.WinDLL(path)
            except OSError as exc:
                print("bootstrap: 载入 %s 失败：%s" % (path, exc), file=sys.stderr)


_add_dll_dirs()
_preload_py_ssl()

# Windows 默认定时器粒度约 15.6 ms，并可能对后台进程启用 EcoQoS 降频/节流；
# 节点进程内提升定时器精度到 1 ms、关闭执行速度节流并提高调度优先级，避免 1 秒级回调停顿
try:
    if sys.platform == "win32":
        ctypes.WinDLL("winmm").timeBeginPeriod(1)
        k32 = ctypes.WinDLL("kernel32")
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000080)  # HIGH_PRIORITY_CLASS

        class _PT_STATE(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                        ("StateMask", ctypes.c_ulong)]

        _st = _PT_STATE(1, 1, 0)  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED=1, StateMask=0 关闭节流
        k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(_st), ctypes.sizeof(_st))
except Exception:
    pass
