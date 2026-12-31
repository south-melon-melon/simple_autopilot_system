# Start autopilot_plan (planning.plan_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_plan.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'plan' -Module 'planning.plan_node' -Config $Config
