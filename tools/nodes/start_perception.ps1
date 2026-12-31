# Start autopilot_perception (perception.perception_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_perception.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'perception' -Module 'perception.perception_node' -Config $Config
