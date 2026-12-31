# -*- coding: utf-8 -*-
"""MPC 横向候选求解超时与异常回退模块级测试（纯 CPU，不依赖外部服务）。

验证点（Spec 4.2 / 7.2 求解超时保护）：
1. 正常预算下求解成功且不触发回退；
2. 超时解（即使求解器返回数值）不采用，回退到上一指令并统一限幅，n_timeout 计数正确；
3. 求解器抛异常时不向外抛错、进入回退且不误计为超时；
4. 恢复正常预算后恢复正常求解。
结果写入 output/eval_offline/mpc_timeout_test.json。
"""
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_PROJ, "src"))

from autopilot_nodes.common.config import load_config  # noqa: E402
import autopilot_nodes.control.mpc_lateral as ml  # noqa: E402


def main():
    cfg = load_config()
    mpc_params = dict(q_e=40.0, q_psi=14.0, q_term_scale=15.0, r=0.2, rd=4.0, w_a_lat=0.02, a_lat_max=3.5)
    mpc = ml.make_mpc(cfg, mpc_params)
    mpc.reset()

    def make_obs(ey=0.2):
        return dict(ycoef=[0.0004, 0.002, ey])

    checks = {}
    ok_normal = True
    for i in range(5):
        out = mpc.step(make_obs(0.2 + 0.02 * i), dict(v=8.0, yaw_rate=0.0), 0.05)
        if mpc.diag["fallback"] or mpc.diag["timeout"] or not math.isfinite(out["steer"]):
            ok_normal = False
    checks["normal_solve_ok"] = ok_normal
    n_fb_before = mpc.n_fallback
    n_to_before = mpc.n_timeout

    tout_flags, fb_flags, reason_ok = [], [], True
    steer_abs_max = 0.0
    for _ in range(8):
        mpc.p["timeout_ms"] = 1e-6
        out = mpc.step(make_obs(0.3), dict(v=8.0, yaw_rate=0.0), 0.05)
        tout_flags.append(bool(mpc.diag["timeout"]))
        fb_flags.append(bool(mpc.diag["fallback"]))
        if mpc.diag["fail_reason"] != "timeout":
            reason_ok = False
        steer_abs_max = max(steer_abs_max, abs(float(out["steer"])))
    checks["forced_timeout_flag_all"] = all(tout_flags)
    checks["forced_timeout_fallback_all"] = all(fb_flags)
    checks["forced_timeout_fail_reason"] = reason_ok
    checks["forced_timeout_counts_8"] = (mpc.n_timeout - n_to_before == 8) and (mpc.n_fallback - n_fb_before == 8)

    orig_lsq = ml.lsq_linear

    def boom(*a, **k):
        raise RuntimeError("injected_exception")

    ml.lsq_linear = boom
    mpc.p["timeout_ms"] = 20.0
    n_to_before = mpc.n_timeout
    try:
        mpc.step(make_obs(0.25), dict(v=8.0, yaw_rate=0.0), 0.05)
        ex_ok = mpc.diag["fallback"] and not mpc.diag["timeout"] and str(mpc.diag["fail_reason"]).startswith("exception:")
        ex_cnt = (mpc.n_timeout == n_to_before)
    except Exception:
        ex_ok, ex_cnt = False, False
    finally:
        ml.lsq_linear = orig_lsq
    checks["solver_exception_fallback_no_crash"] = ex_ok
    checks["exception_not_counted_as_timeout"] = ex_cnt

    rec_ok = True
    for _ in range(5):
        out = mpc.step(make_obs(0.1), dict(v=8.0, yaw_rate=0.0), 0.05)
        if mpc.diag["fallback"] or mpc.diag["timeout"]:
            rec_ok = False
    checks["recovery_after_timeout_ok"] = rec_ok

    res = dict(n_pass=sum(1 for v in checks.values() if v), n_total=len(checks),
               passed=all(checks.values()), checks=checks,
               n_timeout_final=int(mpc.n_timeout), n_fallback_final=int(mpc.n_fallback),
               steer_abs_max_round=round(steer_abs_max, 4))
    out_dir = os.path.join(_PROJ, "output", "eval_offline")
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, "mpc_timeout_test.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
