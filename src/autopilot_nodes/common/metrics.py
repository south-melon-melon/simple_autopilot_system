# -*- coding: utf-8 -*-
"""轻量运行指标记录：设置 AP_METRICS_DIR 时按节点写 JSONL，否则不落盘。

写盘由独立后台线程完成，节点线程只做入队，避免磁盘/杀毒扫描抖动阻塞控制与规划定时器。
"""
import json
import os
import queue
import threading
import time


class JsonlWriter:
    def __init__(self, name, enabled=None):
        d = os.environ.get('AP_METRICS_DIR', '')
        if enabled is None:
            enabled = bool(d)
        self.enabled = bool(enabled and d)
        self.path = os.path.join(d, name + '.jsonl') if self.enabled else None
        self._q = None
        self._th = None
        self._fh = None
        if self.enabled:
            os.makedirs(d, exist_ok=True)
            self._fh = open(self.path, 'a', encoding='utf-8')
            self._q = queue.Queue()
            self._th = threading.Thread(target=self._loop, name='metrics-' + name, daemon=True)
            self._th.start()
            self.write({'event': 'start', 't_mono_ns': time.perf_counter_ns(),
                        't_wall_ns': time.time_ns(), 'pid': os.getpid()})

    def _loop(self):
        while True:
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                try:
                    if self._fh is not None:
                        self._fh.flush()
                except Exception:
                    pass
                continue
            if item is None:
                try:
                    if self._fh is not None:
                        self._fh.flush()
                        self._fh.close()
                except Exception:
                    pass
                self._fh = None
                return
            try:
                self._fh.write(json.dumps(item, ensure_ascii=False) + '\n')
            except Exception:
                pass

    def write(self, row):
        if not self.enabled or self._q is None:
            return
        try:
            self._q.put_nowait(row)
        except Exception:
            pass

    def close(self):
        if self._q is not None:
            try:
                self._q.put_nowait(None)
            except Exception:
                pass
            self._q = None
