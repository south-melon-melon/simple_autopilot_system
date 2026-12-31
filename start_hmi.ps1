# 只启动 autopilot_viz（visualization.viz_node）：Web 上位机与 Foxglove 网关。
# 不启动感知、规划、控制、车辆接口等其他节点；这些节点可在上位机「诊断」视图中启停。
#
# 用法：powershell -ExecutionPolicy Bypass -File start_hmi.ps1 [-Config <配置文件路径>]
#   -Config：传给节点的 --config 参数；省略时使用 config/system.yaml（或环境变量 AP_CONFIG 指定的路径）。
#
# 访问地址：http://127.0.0.1:8766/（上位机页面），ws://127.0.0.1:8766/（Foxglove WebSocket）。
#   默认端口 8766 取自 config/system.yaml 的 viz.port，host 取自 viz.host。
# 启动后 PID 写入 logs\pids.json，标准输出与错误分别写入 logs\viz_out.txt、logs\viz_err.txt。
# 停止：根目录 stop_all.ps1 停止全部节点并关闭上位机；页面「诊断」视图的「停止全部节点」保留上位机。
param([string]$Config = '')
$ErrorActionPreference = 'Stop'
# 加载公共启动函数 Start-ApNode；其中 dot-source env\setup_env.ps1 设置 Python 解释器与环境变量。
. (Join-Path $PSScriptRoot 'tools\nodes\common.ps1')
# 以隐藏窗口启动 viz 节点（宿主 python.exe），并在 logs\viz_out.txt 打印上位机地址。
Start-ApNode -Name 'viz' -Module 'visualization.viz_node' -Config $Config
