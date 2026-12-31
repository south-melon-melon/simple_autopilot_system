# Start autopilot_diagnostics (diagnostics.diagnostic_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_diagnostics.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'diagnostics' -Module 'diagnostics.diagnostic_node' -Config $Config
