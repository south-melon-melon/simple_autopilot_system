# Start autopilot_camera (sensor_bridge.camera_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_camera.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'camera' -Module 'sensor_bridge.camera_node' -Config $Config
