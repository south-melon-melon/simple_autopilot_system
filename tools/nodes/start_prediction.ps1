# Start autopilot_prediction (prediction.prediction_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_prediction.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'prediction' -Module 'prediction.prediction_node' -Config $Config
