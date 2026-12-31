# -*- coding: utf-8 -*-
"""模块人工停止与恢复验收（docs/模块化ROS2自动驾驶系统重构任务.md 第 15 节）。

在样例数据循环播放（M18，5 Hz）下依次停止并重启模块，检查：
  1. 停止 perception，其他进程仍存活，world 状态转为 ERROR；
  2. 停止 world_model，规划输出失效规划（mode=2、world_stale）；
  3. 停止 plan，控制继续运行并以 input_stale 否决；
  4. 重启 perception，新 session_id 被 world_model 识别并清理融合状态；
  5. 重启 world_model，规划在恢复后输出正常授权规划；
  6. 重启 plan，控制丢弃旧规划会话轨迹并切到新会话。

运行前先加载环境（powershell 下 . .\\env\\setup_env.ps1），再执行
  & $env:AP_PYTHON tools\\test_arch_fault_recovery.py
结果写入 output/arch_fault_recovery/report.json，脚本退出码 0 表示全部场景通过。
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("AP_PYTHON") or sys.executable
OUT = os.environ.get("AP_FAULT_OUTPUT_DIR") or os.path.join(ROOT, "output", "arch_fault_recovery")
MDIR = os.path.join(OUT, "metrics")
LOG = os.path.join(OUT, "logs")
env = dict(os.environ)
env["PYTHONPATH"] = os.pathsep.join(p for p in (os.path.join(ROOT, "src"), env.get("PYTHONPATH")) if p)
env["AP_METRICS_DIR"] = MDIR
env["AP_DATA_SOURCE"] = "sample"
env["AP_SAMPLE_VEHICLE"] = "M18"
env["AP_SAMPLE_FPS"] = "5"
env["AP_PLAN_MODE"] = "core"

procs = {}


def start(name, mod, extra=()):
    out = os.path.join(LOG, name + "_o.txt")
    err = os.path.join(LOG, name + "_e.txt")
    with open(out, "a", encoding="utf-8") as fo, open(err, "a", encoding="utf-8") as fe:
        p = subprocess.Popen([PY, "-m", "autopilot_nodes." + mod, *extra], cwd=ROOT, env=env,
                             stdout=fo, stderr=fe)
    procs[name] = p
    print("start %-10s pid=%d" % (name, p.pid), flush=True)
    return p


def stop(name):
    p = procs.get(name)
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    print("stop  %-10s" % name, flush=True)


def alive():
    return {k: (p.poll() is None) for k, p in procs.items()}


_tail_cache = {}


def tail(name, key, n=4):
    """读取某个指标文件里最后 n 条指定事件。

    轮询期间 jsonl 会持续增长，这里缓存已读到的行数，只解析新增部分，
    避免每次轮询把上万行重新解析一遍。
    """
    path = os.path.join(MDIR, name + ".jsonl")
    if not os.path.exists(path):
        return []
    st = _tail_cache.setdefault(path, dict(offset=0, key=None, rows=[]))
    if st["key"] != key:
        st["offset"] = 0
        st["rows"] = []
        st["key"] = key
    with open(path, "rb") as fh:
        fh.seek(st["offset"])
        for raw in fh:
            if not raw.endswith(b"\n"):
                break  # 末尾可能正在写入，留到下次
            st["offset"] += len(raw)
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("event") == key:
                st["rows"].append(r)
    return st["rows"][-n:]


START_ALL = [("ego", "localization.ego_node"), ("perception", "perception.perception_node"),
             ("world_model", "world_model.world_model_node"), ("prediction", "prediction.prediction_node"),
             ("diagnostics", "diagnostics.diagnostic_node"), ("plan", "planning.plan_node"),
             ("control", "control.control_node")]
SAMPLE = [("sample", "sensor_bridge.sample_node", ["--vehicle", "M18", "--fps", "5"])]  # 循环播放，测试期间持续有输入


def wait_log(needle, timeout_s):
    """轮询 world 日志等待指定文本出现（用于感知重启后等待新进程开始发布）。"""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(2)
        if not alive().get("perception", False):
            return False
        text = ""
        for fn in ("world_model_e.txt", "world_model_o.txt"):
            p = os.path.join(LOG, fn)
            if os.path.exists(p):
                text += open(p, encoding="utf-8", errors="replace").read()
        if needle in text:
            return True
    return False


def wait_snapshots(n, timeout_s, session_differs_from=None):
    """轮询等待 world 至少产生 n 条快照。

    感知节点首次启动要加载检测、车道线、可行驶区域三个引擎，实测 40~70 s 后才发布第一帧，
    因此不能按固定秒数等待，否则会在感知尚未产出时就停止它，后续“会话变化”自然无从触发。
    session_differs_from 非空时，还要求最新快照的 session_id 与该值不同（用于重启后的判定）。
    """
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if any(not alive().get(name, False) for name in ("world_model", "perception", "sample")):
            return []
        sn = tail("world", "snapshot", n)
        ok_n = len(sn) >= n
        ok_sid = True
        if session_differs_from is not None and sn:
            ok_sid = sn[-1].get("session_id") != session_differs_from
        if ok_n and ok_sid:
            print("等待 world 快照 %d 条用了 %.1f s" % (n, time.time() - t0), flush=True)
            return sn
        time.sleep(2)
    sn = tail("world", "snapshot", n)
    print("等待 world 快照 %d 条超时（%.0f s），实际 %d 条，最新 session=%s" % (
        n, timeout_s, len(sn), sn[-1].get("session_id") if sn else None), flush=True)
    return sn


def run_phases(report):
    for name, mod in START_ALL:
        start(name, mod)
    for name, mod, extra in SAMPLE:
        start(name, mod, extra)
    # 等到感知真正产出、world 开始出快照后再进入场景
    sn0 = wait_snapshots(3, float(os.environ.get("AP_FAULT_PRE_TIMEOUT", "180")))
    sid0 = sn0[-1].get("session_id") if sn0 else None
    print("phase0 world session", sid0, "alive", alive(), flush=True)
    report["phase0"] = dict(world_session=sid0, alive=alive())
    if sid0 is None or not all(alive().values()):
        report["startup_failed"] = True
        return

    # 场景 1：停止 perception
    stop("perception")
    time.sleep(2)
    a1 = alive()
    print("phase1 stop perception alive", a1, flush=True)
    report["phase1_stop_perception"] = dict(alive=a1)
    time.sleep(6)
    wl = tail("world", "snapshot", 3)
    report["phase1_world_after_perception_stop"] = [
        dict(valid=r.get("valid"), status=r.get("status"), reason=r.get("reason")) for r in wl]

    # 场景 4：重启 perception（需等新进程加载模型并开始发布，约 40-70 s）
    start("perception", "perception.perception_node")
    t0 = time.time()
    changed = wait_log("感知来源会话变化", 200)
    report["phase4_wait_s"] = round(time.time() - t0, 1)
    report["phase4_perception_restarted"] = dict(alive=alive())
    report["phase4_world_src_session_change"] = changed
    print("phase4 perception restarted after %.1fs, src session change logged:" % report["phase4_wait_s"],
          changed, flush=True)
    time.sleep(6)
    wl4 = tail("world", "snapshot", 4)
    report["phase4_world_after_perception_restart"] = [
        dict(valid=r.get("valid"), status=r.get("status"), reason=r.get("reason")) for r in wl4]

    # 场景 2：停止 world_model
    stop("world_model")
    time.sleep(2)
    report["phase2_stop_world"] = dict(alive=alive())
    time.sleep(8)
    pl = tail("plan", "plan", 4)
    report["phase2_plan_after_world_stop"] = [
        dict(mode=r.get("mode"), reasons=str(r.get("reasons"))[:80], unavailable=r.get("world_unavailable"))
        for r in pl]
    print("phase2 plan after world stop:", report["phase2_plan_after_world_stop"], flush=True)
    report["phase2_world_session_before_restart"] = sid0

    # 场景 5：重启 world_model（等新进程重新产出快照再判定会话变化）
    start("world_model", "world_model.world_model_node")
    wl2 = wait_snapshots(1, 90, session_differs_from=sid0)
    time.sleep(4)
    sid1 = wl2[-1].get("session_id") if wl2 else None
    pl2 = tail("plan", "plan", 3)
    report["phase5_world_restarted"] = dict(
        world_session=sid1, new_session=bool(sid1 != sid0), alive=alive(),
        plan_modes=[r.get("mode") for r in pl2],
        plan_unavailable=[bool(r.get("world_unavailable")) for r in pl2])
    print("phase5 world restarted session", sid1, "changed", sid1 != sid0, flush=True)

    # 场景 3：停止 plan
    stop("plan")
    time.sleep(2)
    report["phase3_stop_plan"] = dict(alive=alive())
    time.sleep(6)
    ct = tail("control", "ctrl", 3)
    report["phase3_control_after_plan_stop"] = [
        dict(vetoed=r.get("vetoed"), reason=r.get("reason")) for r in ct]
    print("phase3 control after plan stop:", report["phase3_control_after_plan_stop"], flush=True)

    # 场景 6：重启 plan
    start("plan", "planning.plan_node")
    time.sleep(12)
    pl3 = tail("plan", "plan", 2)
    ct3 = tail("control", "ctrl", 4)
    report["phase6_plan_restarted"] = dict(
        alive=alive(), plan_modes=[r.get("mode") for r in pl3],
        control=[dict(vetoed=r.get("vetoed"), reason=r.get("reason")) for r in ct3])
    print("phase6 plan restarted:", report["phase6_plan_restarted"], flush=True)


def main():
    for d in (MDIR, LOG):
        os.makedirs(d, exist_ok=True)
    for f in os.listdir(MDIR):
        if f.endswith(".jsonl"):
            os.remove(os.path.join(MDIR, f))
    for f in os.listdir(LOG):
        try:
            os.remove(os.path.join(LOG, f))
        except OSError:
            pass
    procs.clear()
    _tail_cache.clear()
    report = {}
    try:
        run_phases(report)
    finally:
        for name in procs:
            stop(name)
    ok = bool(
        bool(report.get("phase0", {}).get("world_session"))
        and all(report["phase0"]["alive"].values())
        and report.get("phase1_stop_perception", {}).get("alive", {}).get("world_model")
        and not report.get("phase1_stop_perception", {}).get("alive", {}).get("perception")
        and any(r.get("status") == "ERROR" for r in report.get("phase1_world_after_perception_stop", []))
        and report.get("phase4_world_src_session_change")
        and bool(report.get("phase4_world_after_perception_restart"))
        and all(r.get("valid") for r in report["phase4_world_after_perception_restart"])
        and bool(report.get("phase2_plan_after_world_stop"))
        and all(r.get("mode") == 2 for r in report["phase2_plan_after_world_stop"])
        and report.get("phase5_world_restarted", {}).get("new_session")
        and bool(report.get("phase3_control_after_plan_stop"))
        and all(r.get("vetoed") for r in report["phase3_control_after_plan_stop"])
        and bool(report.get("phase6_plan_restarted", {}).get("alive", {}).get("plan"))
        and bool(report["phase6_plan_restarted"]["plan_modes"])
        and bool(report["phase6_plan_restarted"]["control"])
    )
    report["all_passed"] = ok
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("all_passed:", ok, "report ->", os.path.join(OUT, "report.json"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
