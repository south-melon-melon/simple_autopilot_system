# -*- coding: utf-8 -*-
"""把手机录播目录按原始时序回放到桥接节点的 UDP/TCP 端口。

用法（py312）：
    python tools/replay_phone.py --dir <录播目录> [--speed 1.0] [--loop]
录播目录含 index.jsonl 与各 *.bin；index 每行给出 type、seq、t_mono_ns、file、len、offset，
对应手机桥接接收端的落盘格式。IMAGE、ROUTE、ROUTE_STEPS 走 TCP
（4 字节小端长度前缀），其余走 UDP。每秒补发一帧 PING，帧头的手机单调时钟取原始时序上的值，
回放时按播放倍率同时映射帧头采样时间和图像曝光时间，桥接用回放发送的 PING 换算到接收端时钟。
"""
import argparse
import json
import math
import os
import socket
import struct
import time
import zlib

MAGIC = 0xA55A
VERSION = 1
HEADER_LEN = 24
T_ROUTE, T_IMAGE, T_ROUTE_STEPS, T_PING = 4, 5, 9, 0x10
TCP_TYPES = {T_IMAGE, T_ROUTE, T_ROUTE_STEPS}


def make_frame(ftype, seq, t_mono_ns, payload):
    head = struct.pack('<HBBIqI', MAGIC, VERSION, ftype, seq, t_mono_ns, len(payload))
    crc = zlib.crc32(head)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return head + struct.pack('<I', crc) + payload


def load_index(d):
    items = []
    with open(os.path.join(d, 'index.jsonl'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    items.sort(key=lambda j: j['t_mono_ns'])
    return items


def retime_frame(data, start_source_ns, start_replay_ns, speed):
    _, _, kind, seq, source_ns, _ = struct.unpack_from('<HBBIqI', data)
    stamp = start_replay_ns + round((source_ns - start_source_ns) / speed)
    payload = data[HEADER_LEN:]
    if kind == T_IMAGE and len(payload) >= 33:
        exposure, = struct.unpack_from('<q', payload, 4)
        if exposure > 0:
            replay_exposure = start_replay_ns + round((exposure - start_source_ns) / speed)
            payload = payload[:4] + struct.pack('<q', replay_exposure) + payload[12:]
    return make_frame(kind, seq, stamp, payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--udp-port', type=int, default=9100)
    ap.add_argument('--tcp-port', type=int, default=9101)
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--loop', action='store_true')
    ap.add_argument('--ping-hz', type=float, default=1.0)
    ap.add_argument('--connect-wait', type=float, default=60.0,
                    help='桥接 TCP 端口尚未就绪时等待的秒数')
    args = ap.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        ap.error('--speed must be finite and positive')

    items = load_index(args.dir)
    if not items:
        raise SystemExit('index.jsonl 为空：%s' % args.dir)
    files = {}
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tcp = None
    counts = {}
    seq_ping = 0
    t0_src = int(items[0]['t_mono_ns'])

    def connect_tcp():
        """桥接进程启动需要十几秒，端口未就绪时等待，不让回放直接退出。"""
        deadline = time.monotonic() + args.connect_wait
        while True:
            try:
                return socket.create_connection((args.host, args.tcp_port), timeout=5)
            except OSError:
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.5)

    def send(data, ftype):
        nonlocal tcp
        if ftype in TCP_TYPES:
            if tcp is None:
                tcp = connect_tcp()
                if tcp is None:
                    return False
            try:
                tcp.sendall(struct.pack('<I', len(data)) + data)
            except OSError:
                tcp.close()
                tcp = None
                return False
        else:
            udp.sendto(data, (args.host, args.udp_port))
        return True

    while True:
        if tcp is None and any(int(it['type']) in TCP_TYPES for it in items):
            tcp = connect_tcp()
            if tcp is None:
                raise SystemExit('手机桥 TCP 端口未就绪')
        t0_wall = time.monotonic_ns()
        next_ping = 0.0
        for it in items:
            t_rel = (int(it['t_mono_ns']) - t0_src) / 1e9 / args.speed
            while True:
                monotonic_ns = time.monotonic_ns()
                now = (monotonic_ns - t0_wall) / 1e9
                if now >= next_ping:
                    udp.sendto(make_frame(T_PING, seq_ping, monotonic_ns, b''),
                               (args.host, args.udp_port))
                    seq_ping += 1
                    next_ping += 1.0 / max(args.ping_hz, 1e-3)
                if now >= t_rel:
                    break
                time.sleep(min(0.002, max(0.0, t_rel - now)))
            f = files.get(it['file'])
            if f is None:
                f = open(os.path.join(args.dir, it['file']), 'rb')
                files[it['file']] = f
            f.seek(int(it['offset']))
            data = f.read(int(it['len']))
            if len(data) != int(it['len']):
                continue
            ftype = int(it['type'])
            data = retime_frame(data, t0_src, t0_wall, args.speed)
            if send(data, ftype):
                counts[ftype] = counts.get(ftype, 0) + 1
        print('replayed %d frames in %.1f s: %s' % (
            sum(counts.values()), (time.monotonic_ns() - t0_wall) / 1e9,
            ', '.join('type%d=%d' % (k, v) for k, v in sorted(counts.items()))), flush=True)
        if not args.loop:
            break
    if tcp is not None:
        tcp.close()
    udp.close()
    for f in files.values():
        f.close()


if __name__ == '__main__':
    main()
