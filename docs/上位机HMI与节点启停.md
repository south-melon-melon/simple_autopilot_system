# 上位机 HMI 与节点启停

本文说明如何启动本工程节点、如何打开并使用 Web 上位机，以及两者之间的对应关系。所有命令在工程根目录执行，Python 解释器为 conda `py312`。

## 一、全貌

| 项目 | 当前实现 | 对应代码或配置 |
| --- | --- | --- |
| 环境加载 | `. .\env\setup_env.ps1`，设置 `PYTHONPATH`、`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`、日志输出流 | `env/setup_env.ps1` |
| 消息编译 | `tools\build.ps1 -Packages autopilot_msgs`，改动 `.msg` 后需重跑 | `tools/build.ps1` |
| 整体启动与停止 | `tools\start_all.ps1`、`tools\run_sample.ps1`、`tools\stop_all.ps1`；根目录 `start_hmi.ps1`、`stop_all.ps1`、`stop_ros2_daemon.ps1` | `tools/` 与工程根目录 |
| 单节点启动 | `tools\nodes\start_<节点>.ps1` 或 `tools\run_node_env.ps1 <模块> [参数]` | `tools/nodes/`、`tools/run_node_env.ps1` |
| Web 上位机 | 由 `autopilot_viz` 进程内置的统一 Web 网关提供，默认随各启动脚本启动；`-NoViz` 关闭；单独启动用根目录 `start_hmi.ps1`，只拉起 `autopilot_viz` 一个进程 | `start_hmi.ps1`、`visualization/viz_node.py`、`visualization/web_gateway.py` |
| 访问地址 | `http://127.0.0.1:8766/`，同端口 `ws://127.0.0.1:8766/` 提供 Foxglove WebSocket | `config/system.yaml` 的 `viz.host`、`viz.port` |
| 进程管理 | 按命令行中的 `autopilot_nodes.<模块>` 路径识别 `python.exe`；上位机自启节点写入 `logs/pids.json` | `visualization/node_manager.py`、`tools/nodes/common.ps1` |
| 旧控制界面 | `vehicle_interface.vehicle_ui`（tkinter），可选 `-VehicleUi` 启动；Web 上位机可替代它 | `vehicle_interface/vehicle_ui.py` |

所有节点宿主进程均为 `python.exe`，PID 每轮启动都会变化。启动脚本和上位机按模块路径匹配进程，不写死 PID。

## 二、节点启动方法

### 2.1 环境与编译

在新开的 PowerShell 终端先加载环境：

```powershell
. .\env\setup_env.ps1
```

脚本把 `C:\dev\ros2_lyrical`、`logs\rosdeps`、`install\autopilot_msgs`、`phone_msgs` 加入 `PYTHONPATH`，把 ROS 的 INFO/WARN 转到标准输出（`RCUTILS_LOGGING_USE_STDOUT=1`），使 `logs\<节点名>_err.txt` 只保留 Python 异常。RMW 固定为 `rmw_fastrtps_cpp`，与本工程各进程的 DDS 实现一致；`bootstrap.py` 在导入 `rclpy` 之前由每个节点导入。

仅当改动 `src/autopilot_msgs/msg/*.msg` 后需要重新编译：

```powershell
powershell -ExecutionPolicy Bypass -File tools\build.ps1 -Packages autopilot_msgs
```

本机已验证该命令可以生成 `install\autopilot_msgs\lib\site-packages`。

### 2.2 一键启动

```powershell
# 仅启动 Web 上位机，不拉起其他自动驾驶节点
powershell -ExecutionPolicy Bypass -File start_hmi.ps1

# 样例数据 + 面板录制（20 s，输出视频）
powershell -ExecutionPolicy Bypass -File tools\run_sample.ps1 -Vehicle s31a -Seconds 20 -Video

# 手机桥接 + 录播回放
powershell -ExecutionPolicy Bypass -File tools\start_all.ps1 -Bridge -Loop -Replay <录播目录>



# 停止全部节点与上位机（根目录 stop_all.ps1 调用 tools\stop_all.ps1）
powershell -ExecutionPolicy Bypass -File stop_all.ps1

# 停止 ros2cli daemon（ros2 命令行查询残留进程）
powershell -ExecutionPolicy Bypass -File stop_ros2_daemon.ps1
```

`start_all.ps1` 常用参数：`-Bridge` 启动手机桥接，`-Replay <目录>` 回放录播，`-Loop` 循环回放，`-Sample <车型>` 走样例数据，`-PerceptionWait <秒>` 设置感知模型加载等待（默认 15 s），`-NoViz` 不启动 Web 网关。`-Viz` 为兼容旧脚本保留，无实际作用，因为 `viz` 默认启动。


`stop_all.ps1` 先按 `logs/pids.json` 停止脚本登记的节点，再按命令行中的 `autopilot_nodes.`、`ros2_bridge.py`、`replay_phone.py` 匹配清理残余 `python.exe` 子节点。

### 2.3 单节点启动

```powershell
# 方式一：独立脚本，登记 PID 到 logs\pids.json
powershell -ExecutionPolicy Bypass -File tools\nodes\start_plan.ps1

# 方式二：在当前已加载环境的控制台直接运行，便于看实时输出
powershell -ExecutionPolicy Bypass -File tools\run_node_env.ps1 planning.plan_node
& $env:AP_PYTHON -m autopilot_nodes.planning.plan_node
```

模块路径相对 `python -m autopilot_nodes.`。`start_hmi.ps1` 位于工程根目录，`tools\nodes\` 下另有 `start_bridge.ps1`、`start_replay.ps1` 两个数据源脚本。完整节点名、模块路径和启动脚本对应表见 `README.md` 的「节点与入口」。日志写入 `logs\<节点名>_out.txt` 与 `_err.txt`；上位机拉起节点时额外保留上一次的 `_out.prev.txt`、`_err.prev.txt`。

### 2.4 HMI 内的运行栈启停

「诊断」视图提供运行栈下拉框与启动、停止、刷新按钮，适合在 Web 页面内补齐或重建节点组合。`node_manager.py` 定义了五种运行栈：

| 运行栈 | 包含节点 | 车型档案 | 用途 |
| --- | --- | --- | --- |
| `full`（实车/手机回传） | camera、ego、perception、world_model、prediction、diagnostics、plan、control、vehicle、viz | 无 | 手机桥接或录播 + 视觉模型 + mock 车辆接口 |
| `sample`（样例数据） | ego、perception、world_model、prediction、diagnostics、plan、control、sample、viz | 同名档案 | 样例回放，不启动车辆接口与相机 |
| `minimal`（仅可视化） | viz | 无 | 仅启动 Web 网关，观察已有话题 |

「停止全部节点」按 `NODE_SPECS` 逐一停止除 `viz` 外的全部节点，包含由外部脚本启动的 `bridge` 与 `replay`，上位机页面保持运行。需要与 `start_hmi.ps1` 配套把上位机一并关闭时，在终端执行根目录 `stop_all.ps1`。

运行栈卡片还带车型档案下拉框。默认「自动（按运行栈）」：`sample` 取当前样例车型同名档案，`full` 与 `minimal` 不叠加档案。选定档案后点「启动运行栈」，档案名随 `/api/stack/start` 的 `profile` 字段下发，写入每个节点子进程的 `AP_PROFILE`，节点启动时读取 `config/vehicles/<档案名>.yaml` 叠加到 `config/system.yaml`。档案名在拉起前校验，不存在时返回错误、不回退到基础配置。节点卡片上显示该进程实际生效的档案（读自进程环境变量，读不到时用 `logs/pids.json` 的登记值），下拉框下方一行提示生效档案与是否已实测。切换档案要求先停止现有节点：运行栈的 `config`、`stack`、`sample_vehicle`、`profile` 任一项变化时，`_run_stack_start` 会拒绝在节点运行中启动。

## 三、Web 上位机使用说明

### 3.1 打开页面

启动任一包含 `viz` 节点的方式后，浏览器访问 `http://127.0.0.1:8766/`。端口由 `config/system.yaml` 的 `viz.port` 决定（默认 `8766`），`viz.enabled` 为 `false` 时不启动网关，`viz.hmi` 为 `false` 时页面返回 404，`viz.foxglove` 为 `false` 时关闭 WebSocket 推流。Foxglove Studio 连接同一端口的 `ws://127.0.0.1:8766/`（子协议 `foxglove.websocket.v1`），网关共发布 25 个通道：2 路合成图、2 路标准导航消息和 21 路正式话题。

页面在宽屏（≥900 px）显示左侧四个导航项（侧栏宽 210 px），窄屏切换为底部标签栏，内容分为四个视图：驾驶、诊断、数据、录制。工具栏常驻显示上位机在线状态、车辆模式、车速、规划行为与许可，右上角常驻「急停 ESTOP」按钮。

### 3.2 驾驶视图

介入与发送使能按以下顺序操作：

1. 打开「发送总使能」开关（对应 `tx_enable`）。关闭时不得进入 MANUAL 或 AUTO。
2. 在「介入模式」分段控件中选择 `OFF 空闲`、`MANUAL 手动` 或 `AUTO 接管`。
3. 选择 `MANUAL` 时展开手动参数区，可调整目标转角滑杆或数值（−470° 到 470°）、目标车速与目标扭矩，点「应用转角」下发。
4. 任何时刻点右上角「急停 ESTOP」发送 `ESTOP`，退出接管并驻车；按钮需二次确认。


「底盘与仲裁状态」显示车辆接口回传的模式、有效性与握手状态；「规划与控制摘要」显示规划行为、许可、拒绝原因与控制指令。

「驾驶意图」提供以下按钮，点击后向 `/autopilot/intent/request` 发布 `DrivingIntent`：

| 按钮 | 意图 | 说明 |
| --- | --- | --- |
| 左变道、右变道 | `LANE_CHANGE`，`dir=+1` / `−1` | `dir=+1` 为自车坐标系左方（y 正），`-1` 为右方 |
| 左转、直行、右转 | `JUNCTION`，`dir=+1` / `0` / `−1` | 需车辆侧提供路口出口与许可证据；非终态拒绝持续超过 `junction.prepare_max_s`（默认 8 s）后自动清除请求，不永久停车 |
| 沿车道行驶、取消请求 | 取消当前意图 | 清除机动请求，回到常规车道保持 |

按钮下方显示当前意图状态（`PENDING`、`ACTIVE`、`COMPLETED`、`REJECTED`）、拒绝原因和换道进度。页面刷新或编辑输入不会覆盖正在输入的数值。

画面与指令面板合并在「驾驶」视图内：宽屏（≥900 px）左栏显示两路 JPEG 图像——`/api/frame/annotated` 前视叠加画面和 `/api/frame/bev` 鸟瞰图，右栏为介入模式、驾驶意图、手动参数（MANUAL 时展开）及可折叠的底盘/规划/控制状态面板，便于边看画面边下发指令；窄屏（<900 px）按画面在上、控制在下排列。启动相机后前视图像自动刷新；视觉节点收到 BEV 栅格后鸟瞰图自动刷新。

### 3.3 诊断视图

- 运行栈选择与启动、停止、刷新；启动后显示作业步骤与状态。
- 运行栈检测与「补全运行栈」按钮，按当前存活进程与所选栈的节点列表比对。
- 节点列表（显示各节点的存活状态与操作）与 `/autopilot/diagnostics` 汇总列表。

### 3.4 数据视图

- 信号表：实时显示 `viz_node` 采样的各路关键信号。
- 话题读取：从下拉框选择话题并点「读取话题」，可勾选每秒自动刷新，原始消息以 JSON 展示。
- 曲线图：勾选多个信号、选择时间窗后绘制曲线，可清空曲线；每条序列最多保留 900 点（10 Hz 采样约 90 s）。
- 日志查看：选择节点后读取 `logs\<节点名>_out.txt` 与 `_err.txt`。

### 3.5 录制视图

页面含两块独立录制：

- ROS 2 MCAP 录制：录制 `viz_node` 已订阅的全部通道（含前视叠加图与 BEV 图），由 `autopilot_viz` 进程内的落盘线程写 `logs/rosbag/ros2_<时间>.mcap`。支持最大时长与最大文件体积上限，状态区显示通道数、消息数、丢帧数、时长与文件大小，停止或节点退出时显式关闭文件。schema 以 `ros2msg` 写入，消息为 `cdr`，可由 `ros2 bag` 与 Foxglove 读取。图像已为 JPEG，默认 `compression: none`，配置见 `config/system.yaml` 的 `ros_record` 段。

### 3.6 在线租约与掉线保护

页面通过周期性访问 `/api/status` 维持在线租约，超时窗口为 `HMI_LEASE_S=2.0 s`。租约过期时 `viz_node` 发送一次 `ESTOP` 并取消当前意图，防止页面关闭或网络中断后车辆继续按旧指令行驶。因此页面不是纯被动监视器：打开页面即接管在线租约，关闭页面即触发保护。

### 3.7 后端 API

Web 网关在同一端口提供以下接口，供页面调试或外部脚本使用：

| 方法与路径 | 作用 |
| --- | --- |
| `GET /`、`GET /static/{name}` | 上位机页面与静态资源 |
| `GET /api/health`、`/api/manifest`、`/api/status` | 网关健康状态、节点与运行栈清单（含 `profiles` 车型档案）、综合状态（同时续租） |
| `GET /api/series`、`/api/topic`、`/api/frame/{name}`、`/api/log` | 曲线、原始话题、图像、日志 |
| `POST /api/control`、`/api/estop` | 下发 `VehicleUiCommand`（模式、总使能、手动参数）与紧急停车 |
| `POST /api/intent`、`/api/intent/cancel` | 下发与取消 `DrivingIntent` |
| `POST /api/nodes/{name}/{action}` | 单节点 `start`/`stop`/`restart`；可选 `{"opts":{...},"profile":"s31a"}` |
| `POST /api/stack/{action}` | 运行栈 `start`（可带 `{"profile":"s31a"}`）/`stop`；`stop` 传 `{"stack":"all"}` 时停止除 `viz` 外全部节点 |
| `GET /api/ros/record`、`POST /api/ros/record` | 查询 MCAP 录制状态（也随 `/api/status` 的 `ros_record` 返回）；下发 `{"cmd":"start","out_dir":"logs/rosbag","max_seconds":0,"max_mb":0}`、`{"cmd":"stop"}` 或 `{"cmd":"status"}` |

## 四、常见问题

1. 访问 `http://127.0.0.1:8766/` 失败：检查 `autopilot_viz` 是否存活（`logs/viz_err.txt` 中的「Web 网关启动失败」通常表示端口被占用），以及 `config/system.yaml` 中 `viz.enabled`、`viz.host`、`viz.port`。
2. ROS 节点报 `ImportError: cannot import name 'EgoState' from 'autopilot_msgs.msg'`：当前终端未执行 `. .\env\setup_env.ps1`，或改动 `.msg` 后未重跑 `tools\build.ps1 -Packages autopilot_msgs`。
3. 页面显示「上位机掉线，已发送 ESTOP 并取消意图」：2 s 租约过期后网关主动保护。重新打开页面后可再打开发送总使能并切回所需模式。
4. 启动 HMI 运行栈后部分节点未起：在「诊断」视图查看节点列表与 `logs\<节点名>_err.txt`。
