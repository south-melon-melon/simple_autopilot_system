/* 上位机页面逻辑：轮询 /api/status（同时作为上位机在线租约），渲染节点、控制、图像、曲线。
   无外部依赖。所有网络请求同源（页面由网关提供）。 */
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const api = {
    async get(path) {
      const r = await fetch(path, { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    },
    async post(path, body) {
      const r = await fetch(path, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body || {})
      });
      let data = null;
      try { data = await r.json(); } catch (e) { data = null; }
      if (!r.ok) return { ok: false, error: (data && data.error) || ('HTTP ' + r.status) };
      return data || {};
    }
  };

  let manifest = null;
  let lastStatus = null;
  let plotIds = ['ego.v', 'plan.v_ref', 'ctrl.throttle', 'ctrl.brake'];
  const plotColors = ['#0a84ff', '#30d158', '#ff9f0a', '#ff453a', '#bf5af2', '#5ac8fa', '#ffd60a', '#64d2ff'];
  const imgBusy = { annotated: false, bev: false };
  let profileManual = '';       // 用户手动选择的车型档案；空表示按运行栈自动
  const optOverrides = {};      // data-opt -> 用户修改后的值，节点表重绘时保留
  let topicAutoTimer = null;
  let statusBusy = false;
  let seriesBusy = false;
  let lastJobMsg = '';
  let txPendingUntil = 0;       // 刚切换 tx_enable 后短暂忽略轮询回写，避免开关回弹
  let currentView = 'drive';

  function esc(s) {
    return String(s === null || s === undefined ? '' : s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  }
  function fmt(v, d) {
    if (v === null || v === undefined) return '--';
    if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(d === undefined ? 2 : d);
    return String(v);
  }
  function kvHtml(pairs) {
    return pairs.map(([k, v, cls]) => `<div class="k">${esc(k)}</div><div class="v ${cls || ''}">${esc(v)}</div>`).join('');
  }

  // ---------------- 导航 ----------------
  function setView(view) {
    currentView = view;
    for (const sec of $$('.view')) {
      const on = sec.id === 'view-' + view;
      sec.hidden = !on;
      sec.classList.toggle('is-active', on);
    }
    for (const b of $$('[data-view]')) {
      b.setAttribute('aria-selected', b.dataset.view === view ? 'true' : 'false');
    }
    if (view === 'data') pollSeries();
    if (view === 'drive') pollImages();
    if (view === 'record') pollRecord();
  }

  // ---------------- 初始化 ----------------
  async function loadExtension(features) {
    if (!features || !features.private_hmi || window.privateHmi) return;
    await new Promise((resolve) => {
      const link = document.createElement('link');
      link.rel = 'stylesheet'; link.href = '/private/hmi/extension.css';
      link.onload = resolve; link.onerror = resolve;
      document.head.appendChild(link);
    });
    const html = await (await fetch('/private/hmi/extension.html')).text();
    const holder = document.createElement('div');
    holder.innerHTML = html;
    document.body.appendChild(holder);
    for (const [key, target] of [['drive','ext-drive'],['stack','ext-stack'],['record','ext-record']]) {
      const tpl = holder.querySelector('#ext-tpl-' + key);
      const slot = $(target);
      if (tpl && slot) slot.appendChild(tpl.content.cloneNode(true));
    }
    await new Promise((resolve) => {
      const sc = document.createElement('script');
      sc.src = '/private/hmi/extension.js';
      sc.onload = resolve; sc.onerror = resolve;
      document.body.appendChild(sc);
    });
    if (window.initPrivateHmi) {
      window.initPrivateHmi({ api, $, $$, esc, fmt, kvHtml, setJob, setRecordMsg, setMsg, pollStatus });
      window.privateHmi.onView(currentView);
    }
  }

  async function init() {
    try {
      manifest = await api.get('/api/manifest');
    } catch (e) {
      $('hmi-state').textContent = '网关断开';
      $('dot-hmi').className = 'dot err';
      setTimeout(init, 1000);       // 网关稍后才起来时自动重试
      return;
    }
    const sel = $('stack-select');
    sel.innerHTML = '';
    for (const [k, v] of Object.entries(manifest.stacks)) {
      const o = document.createElement('option');
      o.value = k; o.textContent = `${v.label}（${k}）`;
      sel.appendChild(o);
    }
    sel.onchange = () => { $('stack-desc').textContent = manifest.stacks[sel.value].desc; syncProfileSelect(); };
    sel.onchange();
    const ps = $('profile-select');
    ps.innerHTML = '<option value="">自动（按运行栈）</option>';
    for (const p of (manifest.profiles || [])) {
      const o = document.createElement('option');
      o.value = p.name;
      o.textContent = `${p.label}（${p.name}）${p.calibrated ? '' : '· 未实测'}`;
      ps.appendChild(o);
    }
    ps.onchange = () => { profileManual = ps.value; syncProfileSelect(); };
    const tp = $('topic-pick');
    tp.innerHTML = '';
    for (const c of manifest.channels) {
      const o = document.createElement('option'); o.value = c.topic; o.textContent = c.topic;
      tp.appendChild(o);
    }
    const lp = $('log-pick');
    lp.innerHTML = '';
    for (const n of manifest.nodes) {
      const o = document.createElement('option'); o.value = n.name;
      o.textContent = n.name; lp.appendChild(o);
    }
    const pp = $('plot-picks');
    pp.innerHTML = '';
    for (const s of manifest.series) {
      const lab = document.createElement('label');
      lab.innerHTML = `<input type="checkbox" data-series="${esc(s.id)}" ${plotIds.includes(s.id) ? 'checked' : ''}> ${esc(s.name)}`;
      pp.appendChild(lab);
    }
    pp.addEventListener('change', (e) => {
      if (e.target.dataset.series) {
        plotIds = $$('input:checked', pp).map((x) => x.dataset.series);
        pollSeries();
      }
    });
    for (const b of $$('[data-view]')) b.addEventListener('click', () => setView(b.dataset.view));
    bindButtons();
    setInterval(pollStatus, 500);
    setInterval(() => { if (currentView === 'data') pollSeries(); }, 500);
    setInterval(() => { if (currentView === 'drive') pollImages(); }, 200);
    pollStatus(); pollSeries(); pollImages();
    const first = await api.get('/api/status').catch(() => null);
    await loadExtension(first && first.features);
  }

  function setMsg(text, kind) {
    const el = $('ctrl-msg');
    if (!el) return;
    el.textContent = text || '';
    el.className = 'feedback' + (kind ? ' ' + kind : '');
  }
  function setJob(text, kind) {
    const el = $('job-msg');
    if (!el) return;
    el.textContent = text || '';
    el.className = 'feedback' + (kind ? ' ' + kind : '');
  }
  function setRecordMsg(text, kind) {
    const el = $('record-msg');
    if (!el) return;
    el.textContent = text || '';
    el.className = 'feedback' + (kind ? ' ' + kind : '');
  }
  function setRosRecordMsg(text, kind) {
    const el = $('ros-record-msg');
    if (!el) return;
    el.textContent = text || '';
    el.className = 'feedback' + (kind ? ' ' + kind : '');
  }

  function bindButtons() {
    $('btn-estop').onclick = async () => {
      if (!window.confirm('确认发送急停 ESTOP？车辆将退出接管并驻车。')) return;
      const r = await api.post('/api/estop', {});
      setMsg(r.ok ? '已发送 ESTOP' : `ESTOP 失败：${r.error}`, r.ok ? 'ok' : 'err');
      pollStatus();
    };
    // 分段控件：OFF / MANUAL / AUTO（ESTOP 只在顶栏常驻）
    for (const b of $$('.segmented [data-mode]')) {
      b.addEventListener('click', async () => {
        const mode = b.dataset.mode;
        const body = { mode };
        if (mode === 'MANUAL') {
          body.angle = +$('num-angle').value;
          body.angle_spd = +$('num-spd').value;
          body.torque = +$('num-torque').value;
        }
        const r = await api.post('/api/control', body);
        if (!r.ok) setMsg(`模式 ${mode} 请求失败：${r.error || '未知错误'}`, 'err');
        else {
          if (mode === 'MANUAL' || mode === 'AUTO') {
            // 网关进入 MANUAL/AUTO 会自动打开发送总使能，开关随之同步
            $('chk-tx').setAttribute('aria-checked', 'true');
            txPendingUntil = Date.now() + 1500;
          }
          setMsg(mode === 'MANUAL' ? '已请求 MANUAL：可在下方调整目标转角' :
            (mode === 'AUTO' ? '已请求 AUTO：由规控接管' : '已请求 OFF：退出接管'), 'ok');
        }
        pollStatus();
      });
    }
    $('chk-tx').onclick = async () => {
      const on = $('chk-tx').getAttribute('aria-checked') !== 'true';
      $('chk-tx').setAttribute('aria-checked', on ? 'true' : 'false');
      txPendingUntil = Date.now() + 1500;
      const r = await api.post('/api/control', { tx_enable: on });
      if (!r.ok) setMsg(`发送总使能设置失败：${r.error || '未知错误'}`, 'err');
      else setMsg(on ? '已打开发送总使能' : '已关闭发送总使能（模式回到 OFF）', 'ok');
      pollStatus();
    };
    $('rng-angle').oninput = () => {
      $('num-angle').value = $('rng-angle').value;
      $('angle-readout').textContent = (+$('rng-angle').value).toFixed(1) + '°';
    };
    $('num-angle').oninput = () => {
      $('rng-angle').value = $('num-angle').value;
      $('angle-readout').textContent = (+$('num-angle').value).toFixed(1) + '°';
    };
    $('btn-apply-angle').onclick = async () => {
      const r = await api.post('/api/control', {
        angle: +$('num-angle').value, angle_spd: +$('num-spd').value, torque: +$('num-torque').value, heartbeat: true
      });
      setMsg(r.ok ? '已应用手动目标' : `应用失败：${r.error || '未知错误'}`, r.ok ? 'ok' : 'err');
    };
    for (const b of $$('[data-intent]')) {
      b.addEventListener('click', async () => {
        let r;
        if (b.dataset.intent === 'roam') r = await api.post('/api/intent/cancel', {});
        else r = await api.post('/api/intent', { kind: b.dataset.intent, dir: +b.dataset.dir });
        if (!r.ok) setMsg(`意图请求失败：${r.error || '未知错误'}`, 'err');
        else setMsg(b.dataset.intent === 'roam' ? '已清除机动请求，回到沿车道行驶' : '已发送意图请求', 'ok');
        pollStatus();
      });
    }
    $('btn-intent-cancel').onclick = async () => {
      const r = await api.post('/api/intent/cancel', {});
      setMsg(r.ok ? '已取消当前请求' : `取消失败：${r.error || '未知错误'}`, r.ok ? 'ok' : 'err');
      pollStatus();
    };
    $('btn-stack-start').onclick = async () => {
      const stack = $('stack-select').value;
      const body = { stack };
      if (window.privateHmi) window.privateHmi.onStackStart(body);
      const prof = profileManual || stackAutoProfile();
      if (prof) body.profile = prof;
      const r = await api.post('/api/stack/start', body);
      lastJobMsg = r.ok ? `任务已提交：${stack}${prof ? ' · 档案 ' + prof : ''}` : `失败：${r.error || '未知错误'}`;
      setJob(lastJobMsg, r.ok ? 'ok' : 'err');
    };
    $('btn-stack-stop').onclick = async () => {
      const stack = $('stack-select').value;
      const r = await api.post('/api/stack/stop', { stack });
      lastJobMsg = r.ok ? `已停止：${(r.stopped || []).join(', ') || '无运行中节点'}` : `失败：${r.error || '未知错误'}`;
      setJob(lastJobMsg, r.ok ? 'ok' : 'err');
      pollStatus();
    };
    $('btn-refresh').onclick = pollStatus;
    $('btn-stop-all').onclick = async () => {
      if (!window.confirm('确认停止全部自动驾驶节点（保留上位机）？')) return;
      const r = await api.post('/api/stack/stop', { stack: 'all' });
      lastJobMsg = r.ok ? `已停止全部节点：${(r.stopped || []).join(', ') || '无运行中节点'}`
        : `停止失败：${r.error || '未知错误'}`;
      setJob(lastJobMsg, r.ok ? 'ok' : 'err');
      pollStatus();
    };
    $('btn-ros-rec-start').onclick = async () => {
      const body = {
        cmd: 'start',
        out_dir: $('ros-rec-out').value.trim() || 'logs/rosbag',
        max_seconds: +$('ros-rec-seconds').value || 0,
        max_mb: +$('ros-rec-mb').value || 0
      };
      const r = await api.post('/api/ros/record', body);
      setRosRecordMsg(r.ok ? `已开始录制 ${r.status && r.status.path ? r.status.path : ''}` : `开始录制失败：${r.error || '未知错误'}`, r.ok ? 'ok' : 'err');
      pollStatus();
    };
    $('btn-ros-rec-stop').onclick = async () => {
      const r = await api.post('/api/ros/record', { cmd: 'stop' });
      setRosRecordMsg(r.ok ? '已停止录制并关闭文件' : `停止录制失败：${r.error || '未知错误'}`, r.ok ? 'ok' : 'err');
      pollStatus();
    };
    $('btn-ros-rec-refresh').onclick = pollStatus;
    $('btn-plot-clear').onclick = () => { plotIds = []; for (const x of $$('#plot-picks input')) x.checked = false; pollSeries(); };
    $('plot-window').onchange = () => pollSeries();
    $('btn-topic-load').onclick = loadTopic;
    $('btn-log-load').onclick = loadLog;
    $('chk-topic-auto').onchange = () => {
      if (topicAutoTimer) { clearInterval(topicAutoTimer); topicAutoTimer = null; }
      if ($('chk-topic-auto').checked) { topicAutoTimer = setInterval(loadTopic, 1000); loadTopic(); }
    };
    // 节点列表事件委托（只绑定一次）
    const list = $('node-list');
    list.addEventListener('click', (ev) => {
      const b = ev.target.closest('[data-node-op]');
      if (!b || b.disabled) return;
      runNodeOp(b);
    });
    list.addEventListener('change', (ev) => {
      const el = ev.target.closest('[data-opt]');
      if (el) optOverrides[el.dataset.opt] = el.type === 'checkbox' ? el.checked : el.value;
    });
    list.addEventListener('input', (ev) => {
      const el = ev.target.closest('input[type=text][data-opt]');
      if (el) optOverrides[el.dataset.opt] = el.value;
    });
  }

  // ---------------- 车型档案 ----------------
  // 自动模式下不传 profile，由 /api/stack/start 按运行栈决定（sample 栈用样例车型同名档案）
  function stackAutoProfile() {
    const stack = $('stack-select').value;
    const st = manifest && manifest.stacks && manifest.stacks[stack];
    if (!st) return '';
    if (st.profile === 'auto') return '';
    return st.profile || '';
  }

  function profileLabel(name) {
    const p = (manifest && manifest.profiles || []).find((x) => x.name === name);
    return p ? `${p.label}（${p.name}）` : name;
  }

  function syncProfileSelect() {
    const ps = $('profile-select');
    if (!ps) return;
    if (profileManual && !Array.from(ps.options).some((o) => o.value === profileManual)) profileManual = '';
    ps.value = profileManual;
    const st = manifest && manifest.stacks && manifest.stacks[$('stack-select').value];
    let txt;
    if (profileManual) {
      const p = (manifest && manifest.profiles || []).find((x) => x.name === profileManual);
      txt = `生效档案：${profileLabel(profileManual)}`;
      if (p && !p.calibrated) txt += '，几何或转向参数未实测';
    } else if (st && st.profile === 'auto') {
      txt = '生效档案：随样例车型（M18 / logi / s31a 同名档案）';
    } else {
      const auto = stackAutoProfile();
      txt = auto ? `生效档案：${profileLabel(auto)}（自动）`
        : '生效档案：无（使用 config/system.yaml 基础值）';
    }
    $('profile-desc').textContent = txt;
  }

  // ---------------- 状态轮询 ----------------
  async function pollStatus() {
    if (statusBusy) return;            // 500ms 定时与按钮/事件触发的轮询不并发
    statusBusy = true;
    let s;
    try { s = await api.get('/api/status'); }
    catch (e) {
      $('hmi-state').textContent = '断开';
      $('dot-hmi').className = 'dot err';
      return;
    }
    finally { statusBusy = false; }
    lastStatus = s;
    $('hmi-state').textContent = '在线';
    $('dot-hmi').className = 'dot ok';
    renderControl(s);
    renderTelemetry(s);
    renderPlan(s);
    renderNodes(s);
    renderDiag(s);
    renderSignals(s);
    renderRosRecord(s.ros_record);
    pollRecord();
    syncProfileSelect();
  }

  // ---------------- ROS 2 MCAP 录制 ----------------
  function renderRosRecord(st) {
    const active = !!(st && st.active);
    $('btn-ros-rec-start').disabled = active;
    $('btn-ros-rec-stop').disabled = !active;
    const kv = [['通道数', st ? st.topics : '25']];
    if (st) {
      kv.push(['录制状态', active ? '录制中' : '已停止', active ? 'ok' : '']);
      kv.push(['文件', st.path || '--']);
      kv.push(['消息数 / 丢帧', `${st.messages || 0} / ${st.dropped || 0}`]);
      kv.push(['时长 / 大小', `${fmt(st.elapsed_s, 1)} s / ${st.size_bytes || 0} bytes`]);
      const last = st.last_result;
      if (last && last.reason && last.reason !== 'stop') kv.push(['上次结束原因', last.reason]);
      if (st.last_error) kv.push(['错误', st.last_error, 'err']);
    } else {
      kv.push(['录制状态', '已停止']);
    }
    $('ros-record-kv').innerHTML = kvHtml(kv);
  }

  // ---------------- 节点 ----------------
  function renderNodes(s) {
    if (window.privateHmi) window.privateHmi.onStatus(s);
    const st = s.stack && s.stack.stack;
    $('stack-detected').textContent = '推断运行栈：' + ((st && s.stack.stacks[st] && s.stack.stacks[st].label) || '未识别');

    const rows = s.nodes.map((n) => {
      const stCls = n.state === 'running' ? 'ok' : (n.state === 'multi' ? 'warn' : '');
      const stTxt = n.state === 'running' ? '运行中' : (n.state === 'multi' ? `多实例(${(n.pids || []).length})` : '已停止');
      const dis = n.module && !String(n.module).startsWith('tools/') && !String(n.module).includes('.py') && !String(n.module).includes('.ps1') ? '' : 'disabled';
      const optsHtml = n.opts && Object.keys(n.opts).length
        ? `<div class="node-opts">${Object.entries(n.opts).map(([k, v]) => {
            const key = `${n.name}.${k}`;
            const val = Object.prototype.hasOwnProperty.call(optOverrides, key) ? optOverrides[key] : v;
            return typeof v === 'boolean'
              ? `<label><input type="checkbox" data-opt="${esc(key)}" ${val ? 'checked' : ''}> ${esc(k)}</label>`
              : `<label>${esc(k)} <input type="text" size="5" class="field field--sm" data-opt="${esc(key)}" value="${esc(val)}"></label>`;
          }).join(' ')}</div>` : '';
      const ops = `<button class="btn btn--small btn--tinted" type="button" data-node-op="start" data-node="${esc(n.name)}" ${n.state !== 'stopped' || dis ? 'disabled' : ''}>启动</button>
        <button class="btn btn--small" type="button" data-node-op="stop" data-node="${esc(n.name)}" ${n.state === 'stopped' ? 'disabled' : ''}>停止</button>
        <button class="btn btn--small" type="button" data-node-op="restart" data-node="${esc(n.name)}" ${dis ? 'disabled' : ''}>重启</button>`;
      return `<div class="node-card">
        <div class="node-head">
          <span class="node-name">${esc(n.name)}</span>
          <span class="pill ${stCls}"><span class="dot"></span>${esc(stTxt)}</span>
        </div>
        <div class="node-meta" style="margin-top:4px">
          <span class="mono">${esc(n.module || '-')}</span>
          ${n.ros ? `<span class="mono">ROS ${esc(n.ros)}</span>` : ''}
          ${n.pid ? `<span class="mono">PID ${esc(n.pid)}</span>` : ''}
          ${n.uptime_s ? `<span class="mono">${n.uptime_s.toFixed(0)} s</span>` : ''}
          ${n.profile ? `<span class="mono">档案 ${esc(n.profile)}</span>` : ''}
        </div>
        <div class="node-meta" style="margin-top:2px">${esc(n.desc || '')}</div>
        ${optsHtml}
        <div class="node-ops">${ops}</div>
      </div>`;
    }).join('');
    const key = s.nodes.map((n) => [n.name, n.state, n.pid, n.module, n.profile || '', JSON.stringify(n.opts || {})].join('|')).join('\n')
      + '|' + (c.running ? (c.procs || []).length : 0) + '|' + (st || '');
    const list = $('node-list');
    const editing = list.contains(document.activeElement) && document.activeElement.tagName === 'INPUT';
    if (!editing && list._html !== key) {
      list.innerHTML = rows || '<div class="empty"><b>没有可管理的节点</b>检查运行栈配置或手动启动 viz 节点。</div>';
      list._html = key;
    }
    if (s.job) {
      const j = s.job;
      const txt = `${j.running ? '执行中' : '已完成'}：${j.message || ''}`;
      if (txt !== lastJobMsg) { lastJobMsg = txt; setJob(txt, j.running ? '' : (j.ok === false ? 'err' : 'ok')); }
    }
  }

  async function runNodeOp(b) {
    const name = b.dataset.node, op = b.dataset.nodeOp;
    const opts = {};
    $$(`[data-opt^="${name}."]`).forEach((el) => {
      const k = el.dataset.opt.slice(name.length + 1);
      opts[k] = el.type === 'checkbox' ? el.checked : el.value;
      optOverrides[el.dataset.opt] = opts[k];
    });
    const r = await api.post(`/api/nodes/${encodeURIComponent(name)}/${op}`, { opts });
    const label = { start: '启动', stop: '停止', restart: '重启' }[op] || op;
    lastJobMsg = !r.ok ? `${name} ${label}失败：${r.error || ('pid ' + (r.pid || ''))}`
      : `${name} ${label}成功 pid=${r.pid || (r.stopped || []).join(',')}`;
    setJob(lastJobMsg, r.ok ? 'ok' : 'err');
    setTimeout(pollStatus, 300);
  }

  // ---------------- 控制 ----------------
  function modeLabel(mode) {
    return { OFF: 'OFF 空闲', MANUAL: 'MANUAL 手动', AUTO: 'AUTO 接管', ESTOP: 'ESTOP 急停' }[mode] || (mode || '--');
  }

  function renderControl(s) {
    const c = s.control || {};
    const t = s.latest.vehicle;
    const curMode = (t && t.mode) || c.mode_req || 'OFF';
    // 当前模式：分段控件选中 + 顶栏徽章（文字 + 颜色，不只靠颜色）
    for (const b of $$('.segmented [data-mode]')) {
      b.setAttribute('aria-checked', b.dataset.mode === curMode ? 'true' : 'false');
    }
    const chip = $('chip-mode');
    chip.dataset.mode = curMode;
    $('veh-mode').textContent = modeLabel(curMode);
    const dot = $('dot-mode');
    dot.className = 'dot ' + (curMode === 'AUTO' ? 'ok' : curMode === 'MANUAL' ? 'warn' : curMode === 'ESTOP' ? 'err' : 'off');

    if (Date.now() > txPendingUntil) $('chk-tx').setAttribute('aria-checked', c.tx_enable ? 'true' : 'false');
    $('tx-sub').textContent = c.tx_enable ? '已使能：允许向底盘发送控制帧' : '关闭时不得进入 MANUAL / AUTO';

    // 手动参数只在 MANUAL 流程中展开（渐进披露）；聚焦中的输入框不被 500ms 轮询覆盖
    const manual = $('manual-panel');
    manual.hidden = curMode !== 'MANUAL';
    if (document.activeElement !== $('num-spd')) $('num-spd').value = c.angle_spd || 100;
    if (document.activeElement !== $('num-torque')) $('num-torque').value = c.torque === undefined ? 100 : c.torque;
    const ae = document.activeElement;
    if (ae !== $('num-angle') && ae !== $('rng-angle')) {
      $('num-angle').value = c.angle || 0;
      $('rng-angle').value = c.angle || 0;
    }
    $('angle-readout').textContent = (+$('num-angle').value || 0).toFixed(1) + '°';

    // 意图状态（文字说明当前请求）
    const req = c.intent;
    const p = s.latest.plan;
    const stEl = $('intent-state');
    const stTxt = $('intent-state-text');
    if (req) {
      const dirTxt = req.kind === 'JUNCTION' ? ({ 1: '左转', 0: '直行', '-1': '右转' }[req.dir] || '') : (req.dir > 0 ? '左' : '右');
      const active = p && p.intent_state === 'ACTIVE' && Number(p.intent_id) === Number(req.intent_id);
      stEl.className = 'intent-state ' + (active ? 'ok' : 'warn');
      stTxt.textContent = `${req.kind} ${dirTxt}（id=${req.intent_id}）` + (active ? '执行中' : '等待规划响应');
    } else if (p && p.intent_state && p.intent_state !== 'NONE') {
      const cls = p.intent_state === 'COMPLETED' ? 'ok' : (p.intent_state === 'REJECTED' ? 'err' : 'warn');
      stEl.className = 'intent-state ' + cls;
      stTxt.textContent = `最近意图 id=${p.intent_id}：${p.intent_state}` + (p.intent_reason ? `（${p.intent_reason}）` : '');
    } else {
      stEl.className = 'intent-state';
      stTxt.textContent = '当前无机动请求：默认沿车道行驶';
    }
    const kv = [];
    kv.push(['上位机模式要求', c.mode_req || '(空)']);
    kv.push(['仲裁模式', curMode || '(未知)']);
    kv.push(['发送总使能', c.tx_enable ? 'true' : 'false']);
    kv.push(['手动目标', `${fmt(c.angle, 1)}°  spd=${fmt(c.angle_spd, 0)}°/s  torque=${fmt(c.torque, 0)}%`]);
    kv.push(['活动意图', req ? `${req.kind} dir=${req.dir} id=${req.intent_id}` : '无']);
    $('intent-kv').innerHTML = kvHtml(kv);
  }

  function renderTelemetry(s) {
    const t = s.latest.vehicle;
    const e = s.latest.ego;
    const vm = s.latest.vehicle_module;
    const kv = [];
    if (t) {
      const modeCls = t.mode === 'AUTO' ? 'ok' : (t.mode === 'ESTOP' ? 'err' : (t.mode === 'MANUAL' ? 'warn' : ''));
      kv.push(['仲裁模式', modeLabel(t.mode), modeCls]);
      kv.push(['控制中', t.control_active ? '是' : '否', t.control_active ? 'ok' : '']);
      kv.push(['原因', t.reason || '-']);
      kv.push(['发送总使能', t.tx_enable ? 'true' : 'false']);
      kv.push(['方向盘转角（遥测）', t.steer_valid ? fmt(t.steer_deg, 1) + '°' : '无效']);
      kv.push(['目标转角 / 角速度 / 力矩', `${fmt(t.target_angle_deg, 1)}° / ${fmt(t.angle_spd_deg_s, 0)}°/s / ${fmt(t.torque_pct, 0)}%`]);
      kv.push(['发送 / 接收 / 失败 / 冲突', `${t.tx_frames} / ${t.rx_frames} / ${t.tx_fail} / ${t.rx_conflict}`]);
      kv.push(['拒绝 / 退出（看门狗 / 指令）', `${t.reject} / ${t.exit_watchdog} / ${t.exit_cmd}`]);
      kv.push(['来源', `${t.source_id}  session=${t.session_id}`]);
    } else {
      kv.push(['遥测', '无 /autopilot/vehicle/telemetry（车辆接口未运行）', 'warn']);
    }
    if (e) {
      kv.push(['车速 v_long / 横摆率', `${fmt(e.v_long)} m/s / ${fmt(e.yaw_rate, 3)} rad/s`]);
      kv.push(['位姿 x, y, heading', `${fmt(e.x)} , ${fmt(e.y)} , ${fmt(e.heading, 3)} rad`]);
      kv.push(['前轮转角 / 有效', `${fmt(e.steer_deg, 2)}° / ${e.valid ? '是' : '否'}`, e.valid ? '' : 'warn']);
      kv.push(['来源 / 帧号', `${e.source_id} / ${e.frame_index}`]);
    } else {
      kv.push(['自车状态', '无 /autopilot/ego/state', 'warn']);
    }
    if (vm) {
      kv.push(['车辆模块状态', `${vm.status} ${vm.reason || ''}`, vm.status === 'RUNNING' ? 'ok' : 'warn']);
      if (vm.detail) kv.push(['detail', vm.detail]);
    }
    $('veh-v').textContent = e ? fmt(e.v_long) : '--';
    $('vehicle-kv').innerHTML = kvHtml(kv);
  }

  function renderPlan(s) {
    const p = s.latest.plan;
    const c = s.latest.control;
    const sup = s.latest.intent_support;
    $('plan-behavior').textContent = p ? p.behavior : '--';
    $('plan-perm').textContent = p ? p.permission : '--';
    const pkv = [];
    if (p) {
      const modeTxt = ['正常', '受限', '失效'][p.mode] || String(p.mode);
      pkv.push(['行为 / 权限', `${p.behavior} / ${p.permission}`, p.permission === 'ALLOW' ? 'ok' : (p.permission === 'REFUSE' || p.permission === 'FAILED' ? 'err' : 'warn')]);
      pkv.push(['状态 / 规划模式', `${p.state} / ${modeTxt}`, p.mode === 0 ? 'ok' : (p.mode === 1 ? 'warn' : 'err')]);
      pkv.push(['mode_reasons', p.mode_reasons || '-']);
      pkv.push(['v_ref / v_set / v_curve', `${fmt(p.v_ref)} / ${fmt(p.v_set)} / ${fmt(p.v_curve)}`]);
      pkv.push(['v_ref_reason', p.v_ref_reason || '-']);
      pkv.push(['curve_active / emg / hold', `${p.curve_active} / ${p.emg} / ${p.hold}`]);
      pkv.push(['最大曲率 kappa_max', `${fmt(p.kappa_max, 4)} 1/m`]);
      pkv.push(['gap / gap_des / s_rem', `${fmt(p.gap)} / ${fmt(p.gap_des)} / ${fmt(p.s_rem)}`]);
      pkv.push(['lat_target / target_kind', `${fmt(p.lat_target)} / ${p.target_kind || '-'}`]);
      pkv.push(['stale / valid / obs_age', `${p.stale} / ${p.valid} / ${fmt(p.obs_age, 3)}`]);
      pkv.push(['lc_phase / lc_w', `${p.lc_phase || '-'} / ${fmt(p.lc_w, 3)}`]);
      pkv.push(['意图 id / 状态 / 原因', `${p.intent_id} / ${p.intent_state} / ${p.intent_reason || '-'}`,
        p.intent_state === 'ACTIVE' ? 'ok' : (p.intent_state === 'REJECTED' ? 'err' : '')]);
      pkv.push(['reject_reasons', String(p.reject_reasons || '-').slice(0, 300)]);
      pkv.push(['compute_ms / 轨迹点数', `${fmt(p.compute_ms, 2)} ms / ${(p.traj_x || []).length}`]);
    } else {
      pkv.push(['规划', '无 /autopilot/plan/state（plan 节点未运行？）', 'warn']);
    }
    if (sup) {
      pkv.push(['意图支撑', `rear_obs=${sup.rear_obs_available} front_gap=${sup.has_front_gap ? fmt(sup.front_gap) : '无'} rear_gap=${sup.has_rear_gap ? fmt(sup.rear_gap) : '无'} permit=${sup.junction_permit} exit=${sup.exit_available ? sup.exit_key : '无'}`]);
    }
    $('plan-kv').innerHTML = kvHtml(pkv);
    const ckv = [];
    if (c) {
      ckv.push(['steer / delta_deg', `${fmt(c.steer, 3)} / ${fmt(c.delta_deg, 2)}°`]);
      ckv.push(['throttle / brake', `${fmt(c.throttle, 3)} / ${fmt(c.brake, 3)}`]);
      ckv.push(['a_cmd / v_err', `${fmt(c.a_cmd, 3)} m/s² / ${fmt(c.v_err, 3)}`]);
      ckv.push(['vetoed / 原因', `${c.vetoed} / ${c.veto_reason || '-'}`, c.vetoed ? 'err' : 'ok']);
      ckv.push(['plan_frame / 会话', `${c.plan_frame} / ${c.plan_session_id}`]);
      ckv.push(['plan_age / obs_age', `${fmt(c.plan_age, 3)} / ${fmt(c.obs_age, 3)} s`]);
      ckv.push(['steer_raw / delta_raw', `${fmt(c.steer_raw, 3)} / ${fmt(c.delta_raw_deg, 2)}°`]);
      ckv.push(['compute_ms', `${fmt(c.compute_ms, 2)} ms`]);
      ckv.push(['source_id', c.source_id || '-']);
    } else {
      ckv.push(['控制', '无 /autopilot/control/command（control 节点未运行？）', 'warn']);
    }
    $('ctrl-kv').innerHTML = kvHtml(ckv);
  }

  // ---------------- 诊断 ----------------
  const LEVEL = ['OK', 'WARN', 'ERROR', 'STALE'];
  const LEVEL_CLS = ['ok', 'warn', 'err', 'warn'];
  function renderDiag(s) {
    const list = $('diag-list');
    const rows = (s.diagnostics || []).map((d) => {
      const lv = LEVEL[d.level] || String(d.level);
      const cls = LEVEL_CLS[d.level] || 'err';
      const kv = Object.entries(d.values || {}).map(([k, v]) => `${k}=${v}`).join('  ');
      return `<div class="diag-item">
        <div class="diag-main">
          <div class="diag-name">${esc(d.name)}</div>
          <div class="diag-msg">${esc(d.message)}</div>
          ${kv ? `<div class="diag-kv">${esc(kv).slice(0, 400)}</div>` : ''}
        </div>
        <span class="pill ${cls}"><span class="dot"></span>${esc(lv)}</span>
      </div>`;
    });
    list.innerHTML = rows.join('') || '<div class="empty"><b>暂无诊断数据</b>启动 diagnostic_node 后此处显示各模块健康状态。</div>';
  }

  // ---------------- 信号表 ----------------
  function renderSignals(s) {
    const tb = document.querySelector('#signal-table tbody');
    if (!manifest) return;
    const rows = manifest.series.map((sr) => {
      const v = (s.signals || {})[sr.id];
      const empty = v === null || v === undefined;
      return `<tr><td class="mono">${esc(sr.id)}</td><td>${esc(sr.name)}</td><td class="t-secondary">${esc(sr.unit || '-')}</td>
        <td class="num ${empty ? 't-secondary' : ''}">${empty ? '--' : fmt(v, 4)}</td></tr>`;
    });
    tb.innerHTML = rows.join('');
  }

  // ---------------- 图像 ----------------
  // 同一张图上一帧加载完成才发下一帧，避免 200ms 定时在慢链路/大图时堆积请求与解码。
  // 用离屏 Image 预载，加载成功才替换页面上的图，204/失败时保留上一帧并显示空状态提示。
  function pollImages() {
    for (const name of ['annotated', 'bev']) {
      if (imgBusy[name]) continue;
      const im = new Image();
      imgBusy[name] = true;
      im.onload = () => {
        imgBusy[name] = false;
        const el = $('img-' + name), empty = $('empty-' + name);
        if (el) { el.src = im.src; el.hidden = false; }
        if (empty) empty.hidden = true;
      };
      im.onerror = () => { imgBusy[name] = false; };
      im.src = `/api/frame/${name}?t=${Date.now()}`;
    }
  }

  // ---------------- 曲线 ----------------
  async function pollSeries() {
    if (seriesBusy || !manifest) return;
    seriesBusy = true;
    try {
      const w = $('plot-window').value;
      const data = await api.get('/api/series?window=' + w);
      paintPlot(data);
    } catch (e) { /* ignore */ }
    finally { seriesBusy = false; }
  }

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function paintPlot(data) {
    const cv = $('plot');
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth || 600, H = 260;
    const bw = Math.round(W * dpr), bh = Math.round(H * dpr);
    // 宽高都要判断：窗口缩放、切换视图或 DPR 变化后都可能与画布像素尺寸不一致
    if (cv.width !== bw || cv.height !== bh) { cv.width = bw; cv.height = bh; }
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const sep = cssVar('--separator', 'rgba(60,60,67,0.29)');
    const label2 = cssVar('--label-2', 'rgba(60,60,67,0.73)');
    const pad = { l: 46, r: 12, t: 10, b: 22 };
    const t0 = data.t0, t1 = data.now;
    const sel = plotIds.filter((id) => data.series[id] && data.series[id].length);
    let lo = Infinity, hi = -Infinity;
    if (sel.length) {
      for (const id of sel) for (const p of data.series[id]) { if (p[1] < lo) lo = p[1]; if (p[1] > hi) hi = p[1]; }
      if (hi - lo < 1e-6) { hi += 1; lo -= 1; }
      const m = (hi - lo) * 0.08; lo -= m; hi += m;
    } else { lo = 0; hi = 1; }
    const X = (t) => pad.l + (t - t0) / Math.max(1e-6, t1 - t0) * (W - pad.l - pad.r);
    const Y = (v) => H - pad.b - (v - lo) / (hi - lo) * (H - pad.t - pad.b);
    g.strokeStyle = sep; g.lineWidth = 1;
    g.fillStyle = label2; g.font = '11px ui-monospace, Consolas, monospace';
    for (let i = 0; i <= 4; i++) {
      const v = lo + (hi - lo) * i / 4; const y = Y(v);
      g.beginPath(); g.moveTo(pad.l, y); g.lineTo(W - pad.r, y); g.stroke();
      g.fillText(v.toFixed(Math.abs(hi - lo) < 10 ? 2 : 1), 4, y + 3);
    }
    for (let i = 0; i <= 5; i++) {
      // 横轴为过去时间：左旧右新，0s = 当前，左侧为 -窗口秒数
      const t = t0 + (t1 - t0) * i / 5; const x = X(t);
      g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, H - pad.b); g.stroke();
      const sec = Math.round(t - t1);
      const lab = sec === 0 ? '0s' : (sec + 's');
      const lx = Math.max(pad.l, Math.min(W - pad.r - 28, x - 10));
      g.fillText(lab, lx, H - 6);
    }
    const legend = [];
    sel.forEach((id, k) => {
      const color = plotColors[k % plotColors.length];
      g.strokeStyle = color; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath();
      const pts = data.series[id];
      pts.forEach((p, i) => { const x = X(p[0]), y = Y(p[1]); if (i === 0) g.moveTo(x, y); else g.lineTo(x, y); });
      g.stroke();
      const sr = manifest.series.find((x) => x.id === id);
      legend.push(`<span><span class="swatch" style="background:${color}"></span>${esc(sr ? sr.name : id)}</span>`);
    });
    $('plot-legend').innerHTML = legend.join('') || '<span class="t-secondary">未选择信号：在上方勾选要绘制的信号。</span>';
  }

  // ---------------- 原始话题与日志 ----------------
  async function loadTopic() {
    const name = $('topic-pick').value;
    try {
      const r = await api.get('/api/topic?name=' + encodeURIComponent(name));
      $('topic-json').textContent = JSON.stringify(r.data, null, 1);
    } catch (e) {
      $('topic-json').textContent = `暂无数据：${name}（对应节点未运行或尚未发布）`;
    }
  }
  async function loadLog() {
    const name = $('log-pick').value;
    try {
      const r = await api.get(`/api/log?name=${encodeURIComponent(name)}&kind=out&tail=200`);
      const r2 = await api.get(`/api/log?name=${encodeURIComponent(name)}&kind=err&tail=80`);
      $('log-text').textContent = `--- ${name}_out.txt ---\n${r.text || r.error || '(空)'}\n--- ${name}_err.txt ---\n${r2.text || r2.error || '(空)'}`;
    } catch (e) {
      $('log-text').textContent = `日志读取失败：${name}`;
    }
  }

  window.addEventListener('DOMContentLoaded', init);
})();
