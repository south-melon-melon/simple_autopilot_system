# -*- coding: utf-8 -*-
"""车辆接口通用模式仲裁：UI 手动控车、AD 介入与急停，无 ROS 依赖。

车辆接口共用的一套模式仲裁规则：

    OFF      无人掌权
    MANUAL   UI 手动目标，UI 心跳保活
    AUTO     /autopilot/control/command 授权，命令流保活
    ESTOP    最高优先级，退出到 OFF

仲裁器只依赖 guard / switches 两个鸭子类型接口：
    switches.get(name)、switches.set(name, on)
    guard.activate()、guard.deactivate()、guard.soc_heartbeat()、
    guard.set_target(angle_deg=..., angle_spd=..., torque=...)、
    guard.snapshot()、guard.target()
各车辆接口的守卫模块满足该接口。

UI 指令（/autopilot/vehicle/ui_command）与 AD 指令（/autopilot/control/command）分别由
on_ui_command / on_control_command 注入；tick 由各节点定时器周期调用。
"""

import math
import threading
import time

MODE_OFF = "OFF"
MODE_MANUAL = "MANUAL"
MODE_AUTO = "AUTO"
MODE_ESTOP = "ESTOP"

ANGLE_LIMIT_DEG = 470.0
ANGLE_SPD_DEFAULT = 100.0
TORQUE_DEFAULT = 100.0


def _clamp(v, lo, hi):
    return max(lo, min(hi, float(v)))


class VehicleArbitrator:
    """模式仲裁器。线程安全，由 ROS 回调与定时器调用。"""

    def __init__(self, guard, switches, steering_ratio=17.0,
                 stale_ns=0.5e9, hb_timeout_s=0.2):
        self.guard = guard
        self.switches = switches
        self.steering_ratio = float(steering_ratio)
        self.stale_ns = float(stale_ns)
        self.hb_timeout_s = float(hb_timeout_s)
        self._lock = threading.RLock()
        self._mode = MODE_OFF
        self._reason = "init"
        self._ego_valid = False
        self._ui_hb_t = 0.0
        self._auto_deadline = 0.0
        self._auto_since_ns = None
        self._auto_stamp_ns = None
        self._auto_command = None
        self._ctrl_source_id = ""

    def _clear_auto(self):
        self._auto_since_ns = None
        self._auto_stamp_ns = None
        self._auto_command = None
        self._ctrl_source_id = ""

    def _off(self, reason):
        self.guard.deactivate()
        self._clear_auto()
        self._mode = MODE_OFF
        self._reason = reason

    def set_ego_valid(self, valid):
        with self._lock:
            self._ego_valid = bool(valid)

    def set_tx_enable(self, on):
        """发送总使能。关闭时硬切断，不走退出序列。"""
        on = bool(on)
        with self._lock:
            self.switches.set("tx", on)
            if not on:
                self._off("tx_disabled")
            else:
                self._reason = "tx_enabled"

    def request_mode(self, mode, now=None, now_ns=None):
        """请求模式，返回 (是否切换成功, 原因)。"""
        now = time.perf_counter() if now is None else now
        mode = str(mode).upper()
        if mode == MODE_ESTOP:
            return self.estop(), "estop"
        if mode not in (MODE_OFF, MODE_MANUAL, MODE_AUTO):
            return False, "unknown_mode"
        with self._lock:
            if mode == MODE_OFF:
                self._off("off")
                return True, "off"
            if not self.switches.get("tx"):
                self._reason = "tx_disabled"
                return False, "tx_disabled"
            if mode == MODE_AUTO and not self._ego_valid:
                self._reason = "ego_invalid"
                return False, "ego_invalid"
            if mode == MODE_AUTO and self._mode == MODE_AUTO:
                return True, self._reason
            self.switches.set("lat", True)
            if mode == MODE_MANUAL and not self.guard.activate():
                self._reason = "activate_rejected"
                return False, "activate_rejected"
            self._clear_auto()
            self._mode = mode
            self._reason = ""
            if mode == MODE_MANUAL:
                self._ui_hb_t = now
            else:
                self.guard.deactivate()
                self._auto_since_ns = now_ns
                self._auto_deadline = now + self.stale_ns * 1e-9
                self._reason = "waiting_for_control"
            return True, ""

    def estop(self):
        """紧急停止：无论当前模式，走退出流程并回到 OFF。"""
        with self._lock:
            self._off("estop")
        return True

    def on_ui_command(self, msg, now=None, now_ns=None):
        """处理 /autopilot/vehicle/ui_command。字段顺序：tx_enable -> mode -> target -> hb。"""
        now = time.perf_counter() if now is None else now
        with self._lock:
            if getattr(msg, "tx_enable_valid", False):
                self.set_tx_enable(bool(msg.tx_enable))
            mode = str(getattr(msg, "mode", "") or "").upper()
            if mode:
                self.request_mode(mode, now=now, now_ns=now_ns)
            if getattr(msg, "heartbeat", False):
                self._ui_hb_t = now
                if self._mode == MODE_MANUAL:
                    self.guard.soc_heartbeat()
            if self._mode == MODE_MANUAL:
                spd = float(getattr(msg, "angle_spd_deg_s", 0.0) or 0.0)
                torque = float(getattr(msg, "torque_pct", -1))
                kw = {"angle_deg": _clamp(msg.target_angle_deg, -ANGLE_LIMIT_DEG, ANGLE_LIMIT_DEG)}
                if spd > 0.0:
                    kw["angle_spd"] = _clamp(spd, 1.0, 780.0)
                if torque >= 0.0:
                    kw["torque"] = _clamp(torque, 0.0, 100.0)
                self.guard.set_target(**kw)

    def on_control_command(self, msg, now_ns, now=None):
        """处理 /autopilot/control/command。仅 AUTO 模式消费。"""
        stamp = msg.header.stamp
        cmd_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        age = now_ns - cmd_ns
        now = time.perf_counter() if now is None else now
        with self._lock:
            if self._mode != MODE_AUTO:
                return
            if not self._ego_valid:
                self._off("ego_invalid")
                return
            if now > self._auto_deadline:
                self._off("control_timeout")
                return
            if (self._auto_since_ns is not None and cmd_ns < self._auto_since_ns
                    or self._auto_stamp_ns is not None and cmd_ns <= self._auto_stamp_ns):
                return
            if age > self.stale_ns or age < -1e8:
                self._off("control_stale")
                return
            if bool(msg.vetoed):
                self._off("control_vetoed:" + str(getattr(msg, "veto_reason", "")))
                return
            delta = float(msg.delta_deg)
            throttle = float(getattr(msg, "throttle", 0.0))
            brake = float(getattr(msg, "brake", 0.0))
            if not all(map(math.isfinite, (delta, throttle, brake))):
                self._off("control_nonfinite")
                return
            angle = _clamp(delta * self.steering_ratio, -ANGLE_LIMIT_DEG, ANGLE_LIMIT_DEG)
            self.guard.set_target(angle_deg=angle,
                                  angle_spd=ANGLE_SPD_DEFAULT,
                                  torque=TORQUE_DEFAULT)
            if not self.guard.snapshot()[0] and not self.guard.activate():
                self._off("activate_rejected")
                return
            self.guard.soc_heartbeat()
            self._auto_stamp_ns = cmd_ns
            self._auto_command = (angle, _clamp(throttle, 0.0, 1.0), _clamp(brake, 0.0, 1.0))
            self._auto_deadline = now + self.stale_ns * 1e-9
            self._ctrl_source_id = str(getattr(msg, "source_id", "") or "")
            self._reason = ""

    def tick(self, now=None, now_ns=None):
        """定时检查心跳与命令超时，超时时主动退出到 OFF。"""
        now = time.perf_counter() if now is None else now
        with self._lock:
            if self._mode == MODE_MANUAL:
                if now - self._ui_hb_t > self.hb_timeout_s:
                    self._off("ui_hb_timeout")
            elif self._mode == MODE_AUTO:
                if not self._ego_valid:
                    self._off("ego_invalid")
                elif (now > self._auto_deadline
                      or (now_ns is not None and self._auto_stamp_ns is not None
                          and not -1e8 <= now_ns - self._auto_stamp_ns <= self.stale_ns)):
                    self._off("control_timeout")

    def snapshot(self):
        with self._lock:
            active, hb_age = self.guard.snapshot()
            return {
                "mode": self._mode,
                "reason": self._reason,
                "ego_valid": self._ego_valid,
                "tx_enable": bool(self.switches.get("tx")),
                "lat_enable": bool(self.switches.get("lat")),
                "long_enable": bool(self.switches.get("long")),
                "control_active": bool(active),
                "hb_age_s": float(hb_age),
                "ctrl_source_id": self._ctrl_source_id,
                "auto_command": self._auto_command if active else None,
            }
