# Start autopilot_vehicle_mock (vehicle_interface.vehicle_mock_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_vehicle_mock.ps1 [-Config <path>]
param([string]$Config = '')
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApNode -Name 'vehicle' -Module 'vehicle_interface.vehicle_mock_node' -Config $Config
