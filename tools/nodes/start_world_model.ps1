# Start autopilot_world_model (world_model.world_model_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_world_model.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'world_model' -Module 'world_model.world_model_node' -Config $Config
