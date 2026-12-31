# -*- coding: utf-8 -*-
"""统一 Web 网关：同一端口同时提供上位机页面/接口与 Foxglove WebSocket 推流。

背景：本机 py312 环境装 foxglove-sdk 失败（安装被拒，foxglove 包不完整，缺 foxglove.websocket），
此前 Foxglove 推流不可用。本网关按 Foxglove WebSocket protocol v1 自行实现服务端，不依赖 foxglove 包：

    ws://<host>:<port>/            （或 /foxglove）  子协议 foxglove.websocket.v1
        <- {"op":"serverInfo","name":...,"capabilities":[],"sessionId":...}
        <- {"op":"advertise","channels":[{"id":1,"topic":...,"encoding":"cdr",
                                         "schemaName":...,"schema":"<ROS 2 .msg text>","schemaEncoding":"ros2msg"}]}
        -> {"op":"subscribe","subscriptions":[{"id":0,"channelId":1}]}
        -> {"op":"unsubscribe","subscriptionIds":[0]}
        <- 0x01 | uint32 订阅号 | uint64 纳秒时间戳 | CDR 载荷   （均小端）

    http://<host>:<port>/        上位机页面（hmi/index.html）
    /api/*                       状态查询、节点启停、模式与意图控制、信号曲线、原始话题、图像、日志

端口只有一个：config/system.yaml 的 viz.port（默认 8766）。
手机接入的 UDP 9100 / TCP 9101 是数据源协议，不在此统一范围内。

ROS 侧的数据由 viz_node 写入 VizStore（最新消息字典、曲线采样、JPEG 帧）；控制动作通过本对象的
actions 回调交给 viz_node 发布到 /autopilot/vehicle/ui_command 与 /autopilot/intent/request。
"""
import asyncio
import importlib
import json
import os
import threading
import time

from aiohttp import WSMsgType, web

from . import node_manager as nm
from .msg_codec import (CHANNELS, SERIES, get_defs, schema_data)

HMI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hmi')
HMI_LEASE_S = 2.0          # 上位机页面超过该时长未访问 /api/status 视为掉线
MAX_SERIES_POINTS = 900    # 每条曲线保留的点数（10 Hz 采样约 90 s）
SERIES_MIN_DT = 0.08       # 同一话题曲线采样最小间隔，s
TEXT_LIMIT = 4096


class VizStore:
    """ROS 回调线程写、HTTP 线程读的共享数据。所有访问经内部锁。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.topics = {}      # topic -> {'data': dict, 't': wall, 'count': n, 'last_t': wall}
        self.series = {s[0]: [] for s in SERIES}
        self.signals = {s[0]: None for s in SERIES}
        self.images = {}      # 'annotated' / 'bev' -> (jpeg bytes, wall)
        self.ros_record_status = None  # autopilot_viz 内 MCAP 录制状态

    def put_topic(self, topic, data, t_wall):
        with self._lock:
            cur = self.topics.get(topic)
            n = 1 if cur is None else cur['count'] + 1
            self.topics[topic] = {'data': data, 't': t_wall, 'count': n}

    def put_image(self, name, jpeg, t_wall):
        with self._lock:
            self.images[name] = (jpeg, t_wall)

    def sample(self, values, t_wall):
        """values: {series_id: float}。按 SERIES_MIN_DT 限频追加。"""
        if not values:
            return
        with self._lock:
            for sid, v in values.items():
                buf = self.series.get(sid)
                if buf is None:
                    continue
                if buf and t_wall - buf[-1][0] < SERIES_MIN_DT:
                    self.signals[sid] = v
                    continue
                buf.append([round(t_wall, 3), v])
                if len(buf) > MAX_SERIES_POINTS:
                    del buf[:len(buf) - MAX_SERIES_POINTS]
                self.signals[sid] = v

    def topic_snapshot(self, name, since=0):
        with self._lock:
            cur = self.topics.get(name)
            if cur is None:
                return None
            return {'data': cur['data'], 't': cur['t'], 'count': cur['count'],
                    'age': round(max(0.0, time.time() - cur['t']), 3)}

    def topics_summary(self):
        now = time.time()
        with self._lock:
            return {k: {'age': round(max(0.0, now - v['t']), 3), 'count': v['count']}
                    for k, v in self.topics.items()}

    def latest(self, topic):
        with self._lock:
            cur = self.topics.get(topic)
            return None if cur is None else cur['data']

    def signals_snapshot(self):
        with self._lock:
            return dict(self.signals)

    def series_snapshot(self, window):
        now = time.time()
        t0 = now - float(window)
        with self._lock:
            out = {}
            for sid, buf in self.series.items():
                pts = [p for p in buf if p[0] >= t0]
                out[sid] = pts
            return {'now': round(now, 3), 't0': round(t0, 3), 'series': out}

    def put_record_status(self, data):
        with self._lock:
            self.record_status = dict(data)

    def record_status_snapshot(self):
        with self._lock:
            return dict(self.record_status) if self.record_status else None

    def put_ros_record_status(self, data):
        with self._lock:
            self.ros_record_status = dict(data)

    def ros_record_status_snapshot(self):
        with self._lock:
            return dict(self.ros_record_status) if self.ros_record_status else None

    def frame(self, name):
        with self._lock:
            it = self.images.get(name)
            if it is None:
                return None, 0.0
            return it


class FoxClient:
    def __init__(self, ws):
        self.ws = ws
        self.queue = asyncio.Queue(maxsize=600)
        self.subs = {}      # sub_id -> channel_id
        self.dropped = 0
        self.sent = 0


class FoxgloveHub:
    """Foxglove WebSocket v1 服务端：频道广告 + 订阅分发。publish 可从任意线程调用。"""

    def __init__(self, name='autopilot_viz', channels=None):
        defs = get_defs()
        self.name = name
        self.channels = []          # [{'id','topic','schemaName','schema','encoding','schemaEncoding'}]
        self.by_id = {}
        self.by_topic = {}
        for i, (topic, msg_type) in enumerate((channels or CHANNELS).items(), start=1):
            ch = {
                'id': i,
                'topic': topic,
                'encoding': 'cdr',
                'schemaName': msg_type,
                'schema': schema_data(defs, msg_type).decode('utf-8'),
                'schemaEncoding': 'ros2msg',
            }
            self.channels.append(ch)
            self.by_id[i] = ch
            self.by_topic[topic] = ch
        self.session_id = str(int(time.time() * 1000))
        self.loop = None
        self.clients = []
        self._subs = {}             # topic -> list of (client, sub_id)
        self._lock = threading.Lock()
        self.n_published = 0
        self.n_dropped = 0

    def attach_loop(self, loop):
        self.loop = loop

    def add_client(self, client):
        with self._lock:
            self.clients.append(client)

    def remove_client(self, client):
        with self._lock:
            if client in self.clients:
                self.clients.remove(client)
            for topic, lst in list(self._subs.items()):
                self._subs[topic] = [x for x in lst if x[0] is not client]
            cid = id(client)
            for sub_id, ch_id in list(client.subs.items()):
                topic = self.by_id.get(ch_id, {}).get('topic')
                if topic:
                    self._subs[topic] = [x for x in self._subs.get(topic, [])
                                         if not (id(x[0]) == cid and x[1] == sub_id)]
            client.subs.clear()

    def subscribed_topics(self):
        with self._lock:
            return {t for t, lst in self._subs.items() if lst}

    def subscribe(self, client, sub_id, channel_id):
        ch = self.by_id.get(channel_id)
        if ch is None:
            return False
        client.subs[sub_id] = channel_id
        with self._lock:
            self._subs.setdefault(ch['topic'], []).append((client, sub_id))
        return True

    def unsubscribe(self, client, sub_id):
        ch_id = client.subs.pop(sub_id, None)
        if ch_id is None:
            return
        topic = self.by_id.get(ch_id, {}).get('topic')
        with self._lock:
            self._subs[topic] = [x for x in self._subs.get(topic, [])
                                 if not (x[0] is client and x[1] == sub_id)]

    def has_subscribers(self, topic):
        with self._lock:
            lst = self._subs.get(topic)
            return bool(lst)

    def publish(self, topic, payload, t_ns):
        """由 ROS 回调线程调用：topic 有订阅者时才投递二进制帧。"""
        if not payload:
            return
        with self._lock:
            lst = list(self._subs.get(topic) or ())
        if not lst:
            return
        self.n_published += 1
        if self.loop is None:
            return
        try:
            self.loop.call_soon_threadsafe(self._fanout, lst, payload, int(t_ns))
        except RuntimeError:
            pass

    def _fanout(self, lst, payload, t_ns):
        for client, sub_id in lst:
            try:
                frame = _bin_frame(sub_id, payload, t_ns)
                client.queue.put_nowait(frame)
            except asyncio.QueueFull:
                client.dropped += 1
                self.n_dropped += 1

    def server_info(self):
        return {
            'op': 'serverInfo',
            'name': self.name,
            'capabilities': [],
            'metadata': {'gateway': 'autopilot_system.visualization.web_gateway',
                         'protocol': 'foxglove.websocket.v1'},
            'sessionId': self.session_id,
        }

    def advertise(self):
        chans = [{k: ch[k] for k in ('id', 'topic', 'encoding', 'schemaName', 'schema',
                                     'schemaEncoding')} for ch in self.channels]
        return {'op': 'advertise', 'channels': chans}


def _bin_frame(sub_id, payload, t_ns):
    import struct
    return struct.pack('<BIQ', 0x01, int(sub_id) & 0xFFFFFFFF, int(t_ns) & 0xFFFFFFFFFFFFFFFF) + payload


class WebGateway:
    """aiohttp 应用：HMI 静态页 + /api/* + Foxglove WebSocket。在独立线程的事件循环里运行。"""

    def __init__(self, host, port, store, hub, actions=None, hmi=True, foxglove=True,
                 estop_on_hmi_close=True, config_path=None):
        self.host = host
        self.port = int(port)
        self.store = store
        self.hub = hub
        self.actions = actions or {}
        self.config_path = config_path
        self._stack_launch = {}
        self.hmi = bool(hmi)
        self.foxglove = bool(foxglove)
        self.estop_on_hmi_close = bool(estop_on_hmi_close)
        self._hmi_last = 0.0
        self._hmi_was = False
        self._lock = threading.Lock()
        self._loop = None
        self._thread = None
        self._runner = None
        self._stop_evt = None
        self.started = False
        self.error = ''
        self.job = None
        self._job_lock = threading.Lock()
        self._bind = (host, self.port)
        self.ext_status_providers = []
        self.ext_stack_hooks = []

    # ------------------------------------------------------------ 生命周期
    def start(self):
        self._thread = threading.Thread(target=self._run, name='web-gateway', daemon=True)
        self._thread.start()
        for _ in range(100):
            if self.started or self.error:
                break
            time.sleep(0.05)
        return self.started

    def _run(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._start_site())
            self.started = True
            self.hub.attach_loop(loop)
            loop.run_forever()
        except Exception as exc:  # noqa: BLE001
            self.error = repr(exc)
        finally:
            try:
                loop.run_until_complete(self._cleanup())
            except Exception:
                pass
            try:
                loop.close()
            except Exception:
                pass

    async def _start_site(self):
        app = web.Application(client_max_size=4 * 1024 * 1024)
        app.router.add_get('/', self._on_root)
        app.router.add_get('/foxglove', self._on_root)
        app.router.add_get('/static/{name}', self._on_static)
        app.router.add_get('/api/health', self._on_health)
        app.router.add_get('/api/manifest', self._on_manifest)
        app.router.add_get('/api/status', self._on_status)
        app.router.add_get('/api/series', self._on_series)
        app.router.add_get('/api/topic', self._on_topic)
        app.router.add_get('/api/frame/{name}', self._on_frame)
        app.router.add_get('/api/log', self._on_log)
        app.router.add_post('/api/control', self._on_control)
        app.router.add_post('/api/estop', self._on_estop)
        app.router.add_post('/api/intent', self._on_intent)
        app.router.add_post('/api/intent/cancel', self._on_intent_cancel)
        app.router.add_post('/api/nodes/{name}/{action}', self._on_node_action)
        app.router.add_post('/api/stack/{action}', self._on_stack)
        app.router.add_get('/api/ros/record', self._on_ros_record_get)
        app.router.add_post('/api/ros/record', self._on_ros_record_post)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        for _mod in nm.REGISTRY.get("gateway_extensions", []):
            importlib.import_module(_mod).register(self)
        site = web.TCPSite(self._runner, self._bind[0], self._bind[1])
        await site.start()

    async def _cleanup(self):
        if self._runner is not None:
            await self._runner.cleanup()

    def stop(self):
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)

    # ------------------------------------------------------------ 上位机在线租约
    def touch_hmi(self):
        with self._lock:
            self._hmi_last = time.monotonic()
            if not self._hmi_was:
                self._hmi_was = True

    def hmi_state(self):
        """'active' 在线；'dropped' 刚掉线（调用方发一次 ESTOP 并清意图）；'idle' 无上位机。"""
        with self._lock:
            now = time.monotonic()
            if now - self._hmi_last <= HMI_LEASE_S:
                return 'active'
            if self._hmi_was:
                self._hmi_was = False
                return 'dropped'
            return 'idle'

    def hmi_active(self):
        """页面在线判定：租约窗口内访问过 /api/status，或最近一次 HTTP 访问在窗口内。"""
        with self._lock:
            return time.monotonic() - self._hmi_last <= HMI_LEASE_S

    # ------------------------------------------------------------ 静态页与 WS
    async def _on_root(self, request):
        if request.headers.get('Upgrade', '').lower() == 'websocket':
            if not self.foxglove:
                return web.Response(status=404, text='foxglove disabled')
            return await self._on_ws(request)
        if not self.hmi:
            return web.Response(status=404, text='hmi disabled')
        path = os.path.join(HMI_DIR, 'index.html')
        if not os.path.exists(path):
            return web.Response(status=404, text='hmi page not found')
        with open(path, 'r', encoding='utf-8') as f:
            return web.Response(text=f.read(), content_type='text/html', charset='utf-8')

    async def _on_static(self, request):
        name = os.path.basename(request.match_info['name'])
        if name not in ('app.js', 'style.css'):
            return web.Response(status=404, text='not found')
        path = os.path.join(HMI_DIR, name)
        if not os.path.exists(path):
            return web.Response(status=404, text='not found')
        ctype = 'application/javascript' if name.endswith('.js') else 'text/css'
        with open(path, 'r', encoding='utf-8') as f:
            return web.Response(text=f.read(), content_type=ctype, charset='utf-8')

    async def _on_ws(self, request):
        ws = web.WebSocketResponse(protocols=('foxglove.websocket.v1',), max_msg_size=0)
        await ws.prepare(request)
        client = FoxClient(ws)
        self.hub.add_client(client)
        await ws.send_str(json.dumps(self.hub.server_info(), ensure_ascii=False))
        await ws.send_str(json.dumps(self.hub.advertise(), ensure_ascii=False))
        writer = asyncio.ensure_future(self._ws_writer(client))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    self._ws_text(client, msg.data)
                elif msg.type == WSMsgType.BINARY:
                    continue
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            writer.cancel()
            self.hub.remove_client(client)
        return ws

    async def _ws_writer(self, client):
        try:
            while True:
                frame = await client.queue.get()
                await client.ws.send_bytes(frame)
                client.sent += 1
        except (asyncio.CancelledError, ConnectionResetError, RuntimeError):
            return

    def _ws_text(self, client, text):
        try:
            msg = json.loads(text)
        except Exception:
            return
        op = msg.get('op')
        if op == 'subscribe':
            for s in msg.get('subscriptions') or []:
                try:
                    self.hub.subscribe(client, int(s.get('id')), int(s.get('channelId')))
                except Exception:
                    continue
        elif op == 'unsubscribe':
            for sid in msg.get('subscriptionIds') or []:
                try:
                    self.hub.unsubscribe(client, int(sid))
                except Exception:
                    continue
        elif op == 'getParameters':
            self._ws_send(client, {'op': 'parameters', 'parameters': []})
        elif op == 'ping':
            self._ws_send(client, {'op': 'pong'})

    def _ws_send(self, client, obj):
        try:
            asyncio.ensure_future(client.ws.send_str(json.dumps(obj, ensure_ascii=False)))
        except Exception:
            pass

    # ------------------------------------------------------------ 查询接口
    async def _on_health(self, request):
        return web.json_response({
            'ok': True, 'time': time.time(), 'pid': os.getpid(),
            'port': self.port, 'hmi': self.hmi, 'foxglove': self.foxglove,
            'foxglove_clients': len(self.hub.clients),
            'foxglove_subscribed': sorted(self.hub.subscribed_topics()),
            'foxglove_published': self.hub.n_published,
            'foxglove_dropped': self.hub.n_dropped,
        })

    async def _on_manifest(self, request):
        return web.json_response({
            'nodes': [dict(name=k, desc=v.get('desc', ''), ros=v.get('ros', ''),
                           module=v.get('module') or v.get('cmd', ''),
                           opts={ok: ov[0] for ok, ov in (v.get('opts') or {}).items()})
                      for k, v in nm.NODE_SPECS.items()],
            'stacks': {k: dict(label=v['label'], desc=v['desc'], nodes=v['nodes'],
                               profile=v.get('profile'))
                       for k, v in nm.STACKS.items()},
            'profiles': nm.list_profiles(),
            'series': [dict(id=s[0], topic=s[1], field=s[2], name=s[3], unit=s[4]) for s in SERIES],
            'channels': [dict(id=c['id'], topic=c['topic'], type=c['schemaName'])
                         for c in self.hub.channels],
            'topics_with_data': sorted(self.store.topics_summary().keys()),
        })

    async def _on_status(self, request):
        self.touch_hmi()
        topics = self.store.topics_summary()
        latest = {
            'ego': self.store.latest('/autopilot/ego/state'),
            'vehicle_status': self.store.latest('/autopilot/vehicle/status'),
            'vehicle_module': self.store.latest('/autopilot/vehicle/module_status'),
            'plan': self.store.latest('/autopilot/plan/state'),
            'control': self.store.latest('/autopilot/control/command'),
            'intent_support': self.store.latest('/autopilot/intent/support'),
            'intent_request': self.store.latest('/autopilot/intent/request'),
        }
        diag = self._diagnostics()
        with self._job_lock:
            job = dict(self.job) if self.job else None
        ctrl = self.actions.get('control_state')
        loop = asyncio.get_event_loop()
        # 进程表扫描放线程池：psutil 在 Windows 取命令行是阻塞调用，不能占事件循环
        nodes, stack = await loop.run_in_executor(None, self._proc_snapshot)
        payload = {
            'now': round(time.time(), 3),
            'hmi_active': True,
            'nodes': nodes,
            'stack': stack,
            'features': nm.FEATURES,
            'job': job,
            'profile': self._stack_launch.get('profile') or '',
            'topics': topics,
            'latest': latest,
            'diagnostics': diag,
            'signals': self.store.signals_snapshot(),
            'control': ctrl() if callable(ctrl) else {},
            'ros_record': self.store.ros_record_status_snapshot(),
            'gateway': {
                'port': self.port, 'foxglove_clients': len(self.hub.clients),
                'foxglove_subscribed': len(self.hub.subscribed_topics()),
                'foxglove_published': self.hub.n_published,
            },
        }
        for provider in self.ext_status_providers:
            payload.update(provider())
        return web.json_response(payload)

    def _proc_snapshot(self):
        procs = nm._scan_procs()
        return nm.list_nodes(procs=procs), nm.detect_stack(procs=procs)

    @staticmethod
    def _diag_level(ds):
        """诊断级别。diagnostic_msgs 的 level 是 byte(octet)，本机 rosidl 反序列化跨进程读出的
        octet 不可靠（写入 0/1/2/3 读回都是 b'\\xff'），改按 message 文本与键值判定：
        message 为 RUNNING/ok 判 OK，DEGRADED/受限 判 WARN，ERROR/veto/失效/stale 判 ERROR，其余 WARN。"""
        msg = str(ds.get('message', '')).strip()
        vals = {kv.get('key'): str(kv.get('value')) for kv in (ds.get('values') or [])
                if isinstance(kv, dict)}
        low = msg.lower()
        if low in ('ok', 'running') or msg == '正常':
            if vals.get('valid') == 'False' and low == 'ok':
                return 1
            return 0
        if low == 'not_implemented':
            return 1
        if low in ('error', 'failed', 'stale', 'invalid') or 'fail' in low or 'veto' in low:
            return 2
        if 'degraded' in low or '受限' in msg:
            return 1
        if vals.get('vetoed') == 'True' or vals.get('valid') == 'False':
            return 1 if low in ('ok', 'running') else 2
        return 1

    def _diagnostics(self):
        arr = self.store.latest('/autopilot/diagnostics')
        if not arr:
            return []
        out = []
        for ds in arr.get('status') or []:
            if not isinstance(ds, dict):
                continue
            vals = {}
            for kv in ds.get('values') or []:
                if isinstance(kv, dict) and 'key' in kv:
                    vals[kv['key']] = kv.get('value', '')
            out.append({'name': ds.get('name', ''), 'level': self._diag_level(ds),
                        'message': ds.get('message', ''), 'values': vals})
        return out

    async def _on_series(self, request):
        try:
            window = float(request.query.get('window', 60))
        except ValueError:
            window = 60.0
        window = max(5.0, min(window, 120.0))
        return web.json_response(self.store.series_snapshot(window))

    async def _on_topic(self, request):
        name = request.query.get('name', '')
        snap = self.store.topic_snapshot(name)
        if snap is None:
            return web.json_response({'ok': False, 'error': 'no data for topic',
                                      'topic': name}, status=404)
        snap['ok'] = True
        snap['topic'] = name
        return web.json_response(snap)

    async def _on_frame(self, request):
        name = request.match_info['name']
        if name not in ('annotated', 'bev'):
            return web.Response(status=404, text='unknown frame')
        jpeg, t = self.store.frame(name)
        if not jpeg:
            return web.Response(status=204)
        resp = web.Response(body=jpeg, content_type='image/jpeg')
        resp.headers['Cache-Control'] = 'no-store'
        resp.headers['X-Frame-Time'] = '%.3f' % t
        return resp

    async def _on_log(self, request):
        name = request.query.get('name', '')
        kind = request.query.get('kind', 'out')
        try:
            tail = int(request.query.get('tail', 200))
        except ValueError:
            tail = 200
        return web.json_response(nm.read_log(name, kind=kind, tail=max(10, min(tail, 2000))))

    # ------------------------------------------------------------ 控制接口
    async def _json_body(self, request):
        try:
            body = await request.json()
            return body if isinstance(body, dict) else {}
        except Exception:
            return {}

    async def _on_control(self, request):
        self.touch_hmi()
        body = await self._json_body(request)
        fn = self.actions.get('ui_command')
        if fn is None:
            return web.json_response({'ok': False, 'error': 'control not available'}, status=503)
        res = fn(body)
        return web.json_response(res)

    async def _on_estop(self, request):
        self.touch_hmi()
        fn = self.actions.get('ui_command')
        if fn is None:
            return web.json_response({'ok': False, 'error': 'control not available'}, status=503)
        res = fn({'mode': 'ESTOP'})
        return web.json_response(res)

    async def _on_intent(self, request):
        self.touch_hmi()
        body = await self._json_body(request)
        fn = self.actions.get('intent')
        if fn is None:
            return web.json_response({'ok': False, 'error': 'intent not available'}, status=503)
        return web.json_response(fn(body.get('kind', ''), int(body.get('dir', 0)),
                                    float(body.get('valid_s', 0.0))))

    async def _on_intent_cancel(self, request):
        self.touch_hmi()
        fn = self.actions.get('intent_cancel')
        if fn is None:
            return web.json_response({'ok': False, 'error': 'intent not available'}, status=503)
        return web.json_response(fn())

    async def _on_node_action(self, request):
        self.touch_hmi()
        name = request.match_info['name']
        action = request.match_info['action']
        body = await self._json_body(request)
        opts = body.get('opts') or {}
        launch = dict(self._stack_launch)
        stack_config = launch.pop('config', None)
        config = body.get('config') or stack_config or self.config_path
        # 单节点启动的车型档案：body.profile 优先，其次沿用当前运行栈登记的档案
        if 'profile' in body:
            launch['profile'] = str(body.get('profile') or '').strip()
        profile = str(launch.get('profile') or '')
        if profile and not any(p['name'] == profile for p in nm.list_profiles()):
            return web.json_response({'ok': False, 'error': '车型档案不存在：%s' % profile}, status=400)
        if action == 'start':
            res = await asyncio.get_event_loop().run_in_executor(
                None, lambda: nm.start_node(name, opts=opts, config=config, **launch))
        elif action == 'stop':
            res = await asyncio.get_event_loop().run_in_executor(None, nm.stop_node, name)
        elif action == 'restart':
            res = await asyncio.get_event_loop().run_in_executor(
                None, lambda: nm.restart_node(name, opts=opts, config=config, **launch))
        else:
            res = {'ok': False, 'error': 'unknown action'}
        res['node'] = name
        res['action'] = action
        return web.json_response(res)

    async def _on_stack(self, request):
        self.touch_hmi()
        action = request.match_info['action']
        body = await self._json_body(request)
        if action == 'start':
            stack = str(body.get('stack', 'full'))
            if stack not in nm.STACKS:
                return web.json_response({'ok': False, 'error': 'unknown stack'}, status=400)
            with self._job_lock:
                if self.job and self.job.get('running'):
                    return web.json_response({'ok': False, 'error': 'job running',
                                              'job': self.job})
                self.job = {'running': True, 'kind': 'stack_start', 'stack': stack,
                            'steps': [], 'message': 'queued', 't0': time.time()}
            t = threading.Thread(target=self._run_stack_start,
                                 args=(stack, body), name='stack-start', daemon=True)
            t.start()
            return web.json_response({'ok': True, 'stack': stack})
        if action == 'stop':
            stack = str(body.get('stack', '')) or (nm.detect_stack().get('stack') or '')
            if stack in ('all', '*'):
                loop = asyncio.get_event_loop()
                stopped = []
                for n in list(nm.NODE_SPECS.keys()):
                    if n == 'viz':
                        continue
                    r = await loop.run_in_executor(None, nm.stop_node, n)
                    if r.get('ok'):
                        stopped.append(n)
                return web.json_response({'ok': True, 'stack': 'all', 'stopped': stopped})
            nodes = nm.STACKS.get(stack, {}).get('nodes') or []
            loop = asyncio.get_event_loop()
            stopped = []
            for n in reversed(nodes):
                if n == 'viz':
                    continue
                r = await loop.run_in_executor(None, nm.stop_node, n)
                if r.get('ok'):
                    stopped.append(n)
            return web.json_response({'ok': True, 'stack': stack, 'stopped': stopped})
        return web.json_response({'ok': False, 'error': 'unknown action'})

    async def _on_ros_record_get(self, request):
        return web.json_response({'ok': True,
                                  'recorder': self.store.ros_record_status_snapshot(),
                                  'default_dir': 'logs/rosbag'})

    async def _on_ros_record_post(self, request):
        self.touch_hmi()
        body = await self._json_body(request)
        cmd = str(body.get('cmd') or 'start').lower()
        if cmd not in ('start', 'stop', 'status'):
            return web.json_response({'ok': False, 'error': 'unknown cmd'}, status=400)
        body['cmd'] = cmd
        fn = self.actions.get('ros_record')
        if fn is None:
            return web.json_response({'ok': False, 'error': 'ros record not available'}, status=503)
        res = fn(body)
        res['status'] = self.store.ros_record_status_snapshot()
        return web.json_response(res)

    def _job_update(self, **kw):
        with self._job_lock:
            if self.job is not None:
                self.job.update(kw)

    def _job_step(self, msg):
        with self._job_lock:
            if self.job is not None:
                self.job['message'] = msg
                self.job['steps'].append(msg)

    def _run_stack_start(self, stack, body):
        try:
            nodes = nm.STACKS[stack]['nodes']
            opts_all = body.get('opts') or {}
            opts_by_node = body.get('node_opts') or {}
            previous = self._stack_launch if self._stack_launch.get('stack') == stack else {}
            config = body.get('config') or previous.get('config') or self.config_path
            sample_vehicle = None
            if stack == 'sample':
                sample_vehicle = (opts_by_node.get('sample', {}).get('vehicle') or
                                  opts_all.get('vehicle') or
                                  previous.get('sample_vehicle') or
                                  self.actions.get('sample_vehicle', lambda: 'M18')())
            # 车型档案：body 显式给定时优先；否则沿用上次同栈的档案；最后取运行栈默认档案
            profile = body.get('profile')
            if profile is None:
                profile = previous.get('profile')
            if profile is None:
                profile = nm.stack_profile(stack, sample_vehicle)
            profile = str(profile or '').strip()
            if profile and not any(p['name'] == profile for p in nm.list_profiles()):
                self._job_step('车型档案不存在：%s' % profile)
                self._job_update(running=False, ok=False)
                return
            running = set(nm.detect_stack()['running'])
            inputs = {'vehicle', 'sample'}
            conflicts = sorted((inputs & running) - set(nodes)) if stack != 'minimal' else []
            if conflicts:
                self._job_step('已有不同运行栈的数据源，请先停止：%s' % ', '.join(conflicts))
                self._job_update(running=False, ok=False, conflicting_nodes=conflicts)
                return
            launch = dict(config=config, stack=stack, sample_vehicle=sample_vehicle,
                          profile=profile)
            if (stack != 'minimal' and self._stack_launch and launch != self._stack_launch
                    and (running & (set(nodes) - {'viz'}))):
                self._job_step('运行栈配置已变更，请先停止现有节点')
                self._job_update(running=False, ok=False)
                return
            for hook in self.ext_stack_hooks:
                hook(stack, body, self._job_step)
            started = []
            failed = {}
            for n in nodes:
                if n == 'viz':
                    continue
                st = nm.proc_status(n)
                if st['state'] in ('running', 'multi'):
                    self._job_step('%s 已在运行 pid=%s' % (n, st.get('pid')))
                    continue
                opts = dict(opts_all)
                opts.update(opts_by_node.get(n) or {})
                if n == 'sample':
                    opts['vehicle'] = sample_vehicle
                self._job_step('启动 %s%s' % (n, ('（档案 %s）' % profile) if profile else ''))
                r = nm.start_node(n, opts=opts, config=config,
                                  stack=stack, sample_vehicle=sample_vehicle, profile=profile)
                if not r.get('ok'):
                    failed[n] = r.get('error', 'spawn failed')
                    self._job_step('%s 启动失败: %s' % (n, r.get('error')))
                else:
                    started.append(n)
                time.sleep(float(body.get('step_delay_s', 0.4)))
            for n in started[:]:
                if nm.proc_status(n)['state'] not in ('running', 'multi'):
                    started.remove(n)
                    failed[n] = 'process exited during startup'
                    self._job_step('%s 启动后退出，请查看节点日志' % n)
            if started or not failed:
                self._stack_launch = launch
            self._job_step('已启动 %d 个节点，失败 %d 个' % (len(started), len(failed)))
            self._job_update(running=False, ok=not failed, started=started, failed=failed)
        except Exception as exc:  # noqa: BLE001
            self._job_step('异常: %r' % (exc,))
            self._job_update(running=False, ok=False)
