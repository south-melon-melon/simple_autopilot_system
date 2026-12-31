# Start autopilot_ego (localization.ego_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_ego.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'ego' -Module 'localization.ego_node' -Config $Config
