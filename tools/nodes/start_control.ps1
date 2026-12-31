# Start autopilot_control (control.control_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_control.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'control' -Module 'control.control_node' -Config $Config
