# -*- coding: utf-8 -*-
"""ROS 2 全话题 MCAP 录制器，运行在 autopilot_viz 进程内。

viz_node 订阅了 msg_codec.CHANNELS 中的全部 25 个通道，并在 _emit() 中按
Foxglove 需求做 CDR 序列化。录制开启时，同一份 CDR 字节送入本录制器的有界队列，
由落盘线程批量写 MCAP，避免重复订阅与重复序列化退回 ROS 回调线程。

schema 复用 msg_codec.schema_data()，编码为 ros2msg，消息编码为 cdr，
写出的 .mcap 可由 ros2 bag info/play 与 Foxglove 读取。
"""
import os
import queue
import threading
import time
from datetime import datetime

from mcap.writer import CompressionType, Writer

from .msg_codec import get_defs, schema_data

QUEUE_MAX = 4000
BATCH_MAX = 64


class RosMcapRecorder:
    """按上位机指令录制全部已登记话题，单实例，同时只写一个文件。"""

    def __init__(self, root, channels, out_dir='logs/rosbag', compression='none',
                 flush_interval=1.0, max_seconds=0, max_mb=0):
        self.root = os.path.abspath(root)
        self.channels = dict(channels)
        self.defs = get_defs()
        self.default_out_dir = str(out_dir or 'logs/rosbag')
        self.compression = str(compression or 'none').lower()
        self.flush_interval = max(0.0, float(flush_interval))
        self.max_seconds = max(0.0, float(max_seconds or 0))
        self.max_mb = max(0.0, float(max_mb or 0))
        self._lock = threading.RLock()
        self._q = queue.Queue(maxsize=QUEUE_MAX)
        self._stop_evt = threading.Event()
        self._thread = None
        self._writer = None
        self._file = None
        self._channel_ids = {}
        self._active = False
        self._path = ''
        self._messages = 0
        self._dropped = 0
        self._bytes = 0
        self._t0 = 0.0
        self._last_error = ''
        self._last_result = None

    def _resolve_path(self, out_dir):
        base = out_dir if os.path.isabs(out_dir) else os.path.join(self.root, out_dir)
        os.makedirs(base, exist_ok=True)
        stem = 'ros2_' + datetime.now().strftime('%Y%m%d_%H%M%S')
        path = os.path.join(base, stem + '.mcap')
        n = 1
        while os.path.exists(path):
            path = os.path.join(base, '%s_%d.mcap' % (stem, n))
            n += 1
        return path

    def _open(self, path):
        comp = CompressionType.ZSTD if self.compression == 'zstd' else CompressionType.NONE
        f = open(path, 'wb', buffering=1024 * 1024)
        writer = Writer(f, chunk_size=1024 * 1024, compression=comp)
        writer.start()
        schemas = {}
        channel_ids = {}
        for topic, msg_type in self.channels.items():
            if msg_type not in schemas:
                body = schema_data(self.defs, msg_type)
                schemas[msg_type] = writer.register_schema(
                    name=msg_type, encoding='ros2msg', data=body)
            channel_ids[topic] = writer.register_channel(
                topic=topic, message_encoding='cdr', schema_id=schemas[msg_type])
        return f, writer, channel_ids

    def start(self, out_dir=None, max_seconds=None, max_mb=None):
        with self._lock:
            if self._active:
                return dict(ok=False, error='already recording', path=self._path)
            out_dir = str(out_dir or self.default_out_dir)
            try:
                limit_s = self.max_seconds if max_seconds is None else max(0.0, float(max_seconds))
                limit_mb = self.max_mb if max_mb is None else max(0.0, float(max_mb))
                path = self._resolve_path(out_dir)
                f, writer, channel_ids = self._open(path)
            except Exception as exc:  # noqa: BLE001
                self._last_error = repr(exc)
                return dict(ok=False, error=repr(exc))
            self._file, self._writer, self._channel_ids = f, writer, channel_ids
            self._path = path
            self._messages = 0
            self._dropped = 0
            self._bytes = 0
            self._t0 = time.time()
            self._last_error = ''
            self._last_result = None
            self._stop_evt = threading.Event()
            self._q = queue.Queue(maxsize=QUEUE_MAX)
            self._active = True
            self._thread = threading.Thread(target=self._writer_loop,
                                            args=(limit_s, limit_mb),
                                            name='ros-mcap-writer', daemon=True)
            self._thread.start()
            return dict(ok=True, path=path, topics=len(channel_ids),
                        max_seconds=limit_s, max_mb=limit_mb)

    def on_message(self, topic, t_ns, data):
        """由 ROS 回调线程调用；非阻塞入队，队列满时计数丢弃。"""
        if not self._active:
            return
        cid = self._channel_ids.get(topic)
        if cid is None:
            return
        try:
            self._q.put_nowait((cid, int(t_ns), bytes(data)))
        except queue.Full:
            with self._lock:
                self._dropped += 1

    def _writer_loop(self, limit_s, limit_mb):
        reason = 'stop'
        writer = self._writer
        last_flush = time.monotonic()
        try:
            while True:
                n = 0
                while n < BATCH_MAX:
                    try:
                        cid, t_ns, data = self._q.get_nowait()
                    except queue.Empty:
                        break
                    writer.add_message(channel_id=cid, log_time=t_ns,
                                       publish_time=t_ns, data=data)
                    with self._lock:
                        self._messages += 1
                        self._bytes += len(data)
                    n += 1
                now = time.monotonic()
                if self.flush_interval > 0 and now - last_flush >= self.flush_interval:
                    writer.flush()
                    last_flush = now
                elapsed = time.time() - self._t0
                if limit_s and elapsed >= limit_s:
                    reason = 'max_seconds'
                    break
                if limit_mb and self._bytes >= limit_mb * 1024 * 1024:
                    reason = 'max_mb'
                    break
                if self._stop_evt.is_set():
                    if self._q.empty():
                        break
                    reason = 'stop'
                elif n == 0:
                    time.sleep(0.005)
            while True:
                try:
                    cid, t_ns, data = self._q.get_nowait()
                except queue.Empty:
                    break
                writer.add_message(channel_id=cid, log_time=t_ns,
                                   publish_time=t_ns, data=data)
                with self._lock:
                    self._messages += 1
                    self._bytes += len(data)
        except Exception as exc:  # noqa: BLE001
            self._last_error = repr(exc)
            reason = 'error'
        finally:
            try:
                writer.finish()
                self._file.flush()
                self._file.close()
            except Exception as exc:  # noqa: BLE001
                self._last_error = repr(exc)
            with self._lock:
                self._active = False
                self._writer = None
                self._file = None
                self._channel_ids = {}
                path = self._path
                self._last_result = dict(
                    ok=not self._last_error, path=path,
                    topics=len(self.channels), messages=int(self._messages),
                    dropped=int(self._dropped),
                    elapsed_s=round(time.time() - self._t0, 3),
                    reason=reason, error=self._last_error,
                    size_bytes=os.path.getsize(path) if os.path.exists(path) else 0)

    def stop(self):
        self._stop_evt.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=10.0)
        with self._lock:
            if self._last_result is not None:
                return dict(self._last_result)
            return dict(ok=True, path=self._path, topics=len(self.channels),
                        messages=int(self._messages), dropped=int(self._dropped),
                        elapsed_s=round(time.time() - self._t0, 3),
                        reason='stop', error=self._last_error)

    def status(self):
        with self._lock:
            path = self._path
            return dict(
                active=bool(self._active), path=path, topics=len(self.channels),
                messages=int(self._messages), dropped=int(self._dropped),
                queued=int(self._q.qsize()),
                elapsed_s=round(max(0.0, time.time() - self._t0), 3) if path else 0.0,
                size_bytes=os.path.getsize(path) if path and os.path.exists(path) else 0,
                last_error=self._last_error,
                last_result=dict(self._last_result) if self._last_result else None)
