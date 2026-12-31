# autopilot_system

公开版本：0.1.0（2026-12-31）。版本号见根目录 `VERSION`，对应 Git 标签 `v0.1.0`。

基于 ROS 2 的自动驾驶工程。覆盖前视单目感知、多候选规划、纵横向控制与 mock 车辆接口。

## 文档索引

| 想要了解 | 文档 |
| --- | --- |
| 系统结构、节点职责、模型与算法、坐标与话题 | [技术架构](docs/技术架构.md) 第 1 至 8 节 |
| 时序感知、环境模型、多候选规划与坐标约定 | [技术架构](docs/技术架构.md) 第 11、12 节 |
| 进程边界、world 快照、故障恢复、实施状态与约束 | [技术架构](docs/技术架构.md) 第 13 节 |
| 实测时延、参数来源、样例回放、面板版式、感知离线统计、当前验证状态与已知缺口 | [技术架构](docs/技术架构.md) 第 14 节 |
| 场景规则、判据与放行口径 | [单前视时序感知与局部规划验证 Spec](docs/单前视时序感知与局部规划验证_Spec.md) |
| 无导航时的选路、靠右、绕障与压线请求 | [道路级漫游模式功能定义](docs/道路级漫游模式功能定义.md) |
| 节点启动方法、Web 上位机 HMI 使用说明与运行栈管理 | [上位机 HMI 与节点启停](docs/上位机HMI与节点启停.md) |

## 架构总览

```text
数据源                  传感器桥               感知                世界模型           规划            控制                 车辆接口
┌──────────────┐   ┌──────────────┐   ┌────────────┐   ┌──────────┐   ┌────────┐   ┌──────────┐   ┌──────────────────────┐
│ 手机桥接/录播 │──►│ camera_node  │──►│ perception │──►│ world_   │──►│ plan   │──►│ control  │──►│ vehicle_mock_node    │
│ sample_node  │──►│ /sample      │   │ _node      │   │ model_   │   │ _node  │   │ _node    │   │ vehicle_mock_node    │
└──────────────┘   └──────────────┘   └────────────┘   │ node     │   └────────┘   └──────────┘   └──────────────────────┘
                          │                             └──────────┘                                    │
                          └────────────► ego_node ──► /autopilot/ego/state ◄────────────────────────┤
                                                           prediction_node（占位）  diagnostics、visualization（旁路）
```

- 每个节点为独立 Python 进程，使用 `autopilot_msgs` 中的消息定义进行通信。
- 节点间不做自动重启；上游停止时下游依据输入时间失效并降级，人工重启后由 `session_id` 变化触发下游复位。
- 车辆接口启动 `vehicle_mock_node`，发布 `/autopilot/ego/vehicle` 与 `/autopilot/vehicle/status`。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `src/autopilot_msgs` | 自定义消息包，由 colcon 编译，包含节点间通信的消息定义（感知、世界模型、规划、控制、意图与上位机指令） |
| `src/autopilot_nodes` | 节点与算法，按模块分 12 个子包：`common`、`localization`、`perception`、`world_model`、`prediction`、`planning`、`control`、`safety`、`vehicle_interface`、`sensor_bridge`、`visualization`、`diagnostics`；`bootstrap.py` 在包根目录 |
| `src/autopilot_nodes/vehicle_interface/arbitrator.py` | 通用模式仲裁（OFF/MANUAL/AUTO/ESTOP） |
| `src/autopilot_msgs/msg/DrivingIntent.msg`、`IntentSupport.msg` | UI 意图请求与车辆侧执行支撑证据 |
| `config/system.yaml` | 全部运行参数；随车型变化的几何与转向参数可被 `config/vehicles/` 下的档案覆盖 |
| `config/vehicles/` | 车型档案：`s31a`、`m18`、`logi`，按 `AP_PROFILE` 叠加 |
| `env/setup_env.ps1` | 加载 ROS 2、phone_msgs 与本工程，设置 RMW、日志目录与日志输出流 |
| `tools/build.ps1` | colcon 编译消息包 |
| `tools/start_all.ps1`、`tools/stop_all.ps1` | 按依赖顺序调用单节点脚本启动全部进程，以及停止全部进程 |
| `start_hmi.ps1`、`stop_all.ps1`、`stop_ros2_daemon.ps1` | 根目录入口：仅启动上位机、停止全部节点与上位机、停止 ros2cli daemon |
| `tools/nodes/` | 每个节点一个独立启动脚本 `start_<节点>.ps1`，共用 `common.ps1`；仅上位机的 `start_hmi.ps1` 放在根目录 |
| `tools/run_sample.ps1` | 样例数据一键启动、录制面板与停止 |
| `tools/export_models.py` | 模型引擎导出 |
| `tools/run_node_env.ps1` | 在已加载环境的当前终端运行单个节点 |
| `weights/` | 检测、红绿灯权重与 TensorRT 引擎 |
| `docs/` | 技术架构、Spec 与各专题文档 |
| `logs/`、`output/` | 运行日志与产物，不入库 |

## 快速开始

```powershell
# 环境（每个新终端执行一次）
. .\env\setup_env.ps1

# 编译消息包（改过 .msg 后执行）
powershell -ExecutionPolicy Bypass -File tools\build.ps1

# 仅启动 Web 上位机，不拉起其他自动驾驶节点
powershell -ExecutionPolicy Bypass -File start_hmi.ps1

# 样例数据 + 面板录制
powershell -ExecutionPolicy Bypass -File tools\run_sample.ps1 -Vehicle s31a -Seconds 20 -Video

# 手机桥接 + 录播回放
powershell -ExecutionPolicy Bypass -File tools\start_all.ps1 -Bridge -Loop -Replay <录播目录>



# 停止全部节点与上位机
powershell -ExecutionPolicy Bypass -File stop_all.ps1

# 停止 ros2cli daemon（ros2 命令行查询残留进程）
powershell -ExecutionPolicy Bypass -File stop_ros2_daemon.ps1
```

`start_all.ps1` 的常用参数：`-Bridge` 启动手机桥接，`-Replay <目录>` 回放录播，`-Loop` 循环回放，`-Viz` 保留兼容但无实际作用，`-NoViz` 关闭 Web 上位机与 Foxglove 网关（默认启动），`-NoVehicle` 不启动车辆接口，`-Sample <车型>` 走样例数据，`-PerceptionWait <秒>` 为感知模型加载等待（默认 15 s）。日志写入 `logs\<进程名>_out.txt` 与 `_err.txt`；`env\setup_env.ps1` 已设 `RCUTILS_LOGGING_USE_STDOUT=1`，ROS 的 INFO/WARN 进入 `_out.txt`，`_err.txt` 只记 Python 异常。

车辆参数按运行方式自动切换。`-Sample <车型>` 用同名档案（`M18`、`logi`、`s31a`），其余方式只读 `config/system.yaml`。脚本把档案名写入环境变量 `AP_PROFILE`，各节点启动时读取 `config/vehicles/<名>.yaml` 叠加到基础配置上；单节点也可用 `--profile <名>` 指定。`-Profile <名>` 可覆盖自动选择，`-Profile ''` 表示不叠加。档案只放随车型变化的键（车头 `ego_half_len`、车尾 `rear_overhang`、半宽 `ego_half_width`、轴距 `wheelbase`、转向表与轮距记录），未写的键沿用 `config/system.yaml`；档案的 `meta.calibrated` 为 `false` 表示几何或转向参数尚未全部实测。

单节点启动：`powershell -ExecutionPolicy Bypass -File tools\nodes\start_<节点>.ps1`，或用 `& $env:AP_PYTHON -m autopilot_nodes.<子包>.<模块>`；`start_hmi.ps1` 位于根目录。节点脚本会登记 `logs\pids.json`，`stop_all.ps1` 据此与模块路径停止；PID 每轮启动变化，脚本按模块路径识别进程，不写死 PID。

可在加载环境前用 `AP_PYTHON`、`AP_ROS2_PREFIX`、`AP_PHONE_MSGS_SITE` 指定 Python、ROS 2 和已编译的手机消息包位置。

离线回归可运行 `& $env:AP_PYTHON -m pytest -q tools`。故障恢复脚本需要 ROS 2、模型和样例数据，通过 `tools/test_arch_fault_recovery.py` 单独运行。可用 `AP_FAULT_OUTPUT_DIR` 为本次验收指定独立输出目录。

## 前视相机输入

手机与车机桥都把可换算到接收端时钟的曝光时间写入 `image_capture` 的消息头。`image_raw` 用于预览，曝光时间不可用时可以使用接收时间。主工程检查采样时间是否有效、`frame_id` 是否匹配标定、尺寸及 `bgr8` 数据布局是否一致。样例数据使用其对应的标定。

| 运行方式 | 相机输入 |
| --- | --- |
| 默认 `legacy` | 相机节点消费手机 `/phone/camera/front/image_capture`，发布主工程图像与 `CameraInfo` |
| `-CameraSource phone -Bridge` | 感知直接订阅手机 `/phone/camera/front/image_capture`，可用 `-CameraCalib` 指定装机标定 |
| `-CameraSource yipai` | 先在 `vehicle_capture` 启动 `ros_bridge.py --synced-clocks`，再用 `-CameraTopic /yipai/camera/cam_<ID>/image_capture -CameraCalib <标定文件>` 指定前视输入 |

车机模式需要确认两端墙钟已对齐。标定文件中的 `frame_id` 必须与前视相机的 `yipai_cam_<ID>` 一致，`width` 和 `height` 对应实际输出尺寸。带原厂 HUD 的历史录像标定只对应当时的录像图像。标记为 `calibrated: false` 的参数只供调试。手机定位模式下，IMU 和 INS 使用与相机相同的时钟换算口径。

## Web 上位机

`autopilot_viz` 进程内置统一 Web 网关，同一端口提供页面与 Foxglove WebSocket：`http://127.0.0.1:8766/` 与 `ws://127.0.0.1:8766/`（端口取自 `config/system.yaml` 的 `viz.port`）。根目录 `start_hmi.ps1` 只启动 `autopilot_viz` 一个节点（宿主 `python.exe`），不拉起感知、规划、控制或车辆接口等其他节点；其他节点的启动与停止由页面「诊断」视图控制，包含单节点启停、运行栈启停和「停止全部节点」（保留上位机）。根目录 `stop_all.ps1` 则停止全部节点并关闭上位机。

录制页提供 ROS 2 全话题 MCAP 录制（由 `autopilot_viz` 落盘，25 个通道含前视叠加图与 BEV 图，不依赖车辆接口）。页面含驾驶（含前视叠加画面与 BEV）、诊断、数据、录制四个视图，支持模式切换（OFF/MANUAL/AUTO）、发送总使能、手动转角、变道与路口意图、节点与运行栈启停、信号曲线与日志查看，并常驻急停按钮。页面超过 2 s 未访问 `/api/status` 视为掉线，网关自动发送 ESTOP 并取消意图。启动参数、视图操作与 API 见 [上位机 HMI 与节点启停](docs/上位机HMI与节点启停.md)。

## 节点与入口

| 节点（ROS 名） | 模块路径 | 独立脚本 | 作用 |
| --- | --- | --- | --- |
| `autopilot_camera` | `sensor_bridge.camera_node` | `start_camera.ps1` | 手机图像接入 |
| `autopilot_sample` | `sensor_bridge.sample_node` | `start_sample.ps1` | 样例数据回放 |
| `autopilot_ego` | `localization.ego_node` | `start_ego.ps1` | 统一自车状态 |
| `autopilot_perception` | `perception.perception_node` | `start_perception.ps1` | 检测、车道、可行驶、红绿灯 |
| `autopilot_world_model` | `world_model.world_model_node` | `start_world_model.ps1` | 时序车道与环境融合 |
| `autopilot_prediction` | `prediction.prediction_node` | `start_prediction.ps1` | 占位预测 |
| `autopilot_diagnostics` | `diagnostics.diagnostic_node` | `start_diagnostics.ps1` | 诊断汇总 |
| `autopilot_plan` | `planning.plan_node` | `start_plan.ps1` | 多候选规划与安全监控 |
| `autopilot_control` | `control.control_node` | `start_control.ps1` | 纵横向控制与独立否决 |
| `autopilot_vehicle_mock` | `vehicle_interface.vehicle_mock_node` | `start_vehicle_mock.ps1` | mock 车辆模型 |
| `autopilot_viz` | `visualization.viz_node` | 根目录 `start_hmi.ps1` | Web 上位机与 Foxglove 推流 |
| `autopilot_panel` | `visualization.panel_node` | `start_panel.ps1` | 面板写盘 |

模块路径都相对 `python -m autopilot_nodes.`。`tools\nodes\` 另有 `start_bridge.ps1`、`start_replay.ps1` 两个数据源脚本。

## 话题速查

| 话题 | 发布者 | 订阅者 |
| --- | --- | --- |
| `/autopilot/ego/vehicle`、`/autopilot/vehicle/status` | 车辆接口或 `sample_node` | `ego_node`、`viz_node` |
| `/autopilot/ego/state` | `ego_node` | 感知、世界模型、规划、控制等 |
| `/autopilot/perception/{objects,lanes,bev,traffic_lights}` | `perception_node` | `world_model_node` 等 |
| `/autopilot/world/{objects,lanes,bev,status}` | `world_model_node` | `plan_node`、`viz_node` |
| `/autopilot/plan/state`、`/autopilot/safety/status` | `plan_node` | `control_node`、`diagnostic_node`、`viz_node` |
| `/autopilot/control/command` | `control_node` | 车辆接口、`diagnostic_node`、`viz_node` |
| `/autopilot/vehicle/ui_command`、`module_status` | 车辆接口 | 见 [技术架构](docs/技术架构.md) 第 7 节 |
| `/autopilot/intent/request` | 上位机或测试工具 | `plan_node` |
| `/autopilot/intent/support` | 车辆接口 | `plan_node` |
| `/autopilot/diagnostics` | `diagnostic_node` | `viz_node` |

完整话题、频率、消息定义与实测时延见 [技术架构](docs/技术架构.md) 第 7、14.1 节。

## 约定

- 自车坐标系（ego）为 FLU：x 前、y 左、z 上，原点为后轴中心地面投影；世界系：X 东、Y 北，heading 自 +X 逆时针；规划系与自车系同轴同向、原点取规划时刻自车位置。车身尺寸从后轴中心量起（`plan.ego_half_len` 到前保险杠，`plan.rear_overhang` 到后保险杠），取值由当前车型档案决定：`config/system.yaml` 为 3.898 m 与 0.893 m（车长 4.791 m，车宽 2.164 m），样例数据档案为 s31a 3.3415 m 与 0.6785 m（车长 4.020 m，车宽 1.800 m）、M18 3.871 m 与 1.116 m（车长 4.987 m，车宽 2.010 m）、logi 8.450 m 与 2.550 m（车长 11.000 m，车宽 2.550 m）。
- 感知消息 `header.stamp` 为图像曝光时刻，坐标为曝光时刻车体系。
- 节点用 py312 解释器，rclpy 来自 `C:\dev\ros2_lyrical`；RMW 必须为 `rmw_fastrtps_cpp`。所有节点导入 `rclpy` 前先 `from autopilot_nodes import bootstrap`。
- 详细坐标换算、时间戳与参数来源见 [技术架构](docs/技术架构.md) 第 6、14.2 节。

## 当前状态

- 样例与录播链路、离线 O1–O6 的结论按基线提交 `6c81837` 归档；离线指标与已知缺口见 [技术架构](docs/技术架构.md) 第 14.5 节。
- 实车未接通：`vehicle_mock_node` 是默认车辆接口。
- 当前验证状态与已知缺口完整清单见 [技术架构](docs/技术架构.md) 第 14.5 节。
