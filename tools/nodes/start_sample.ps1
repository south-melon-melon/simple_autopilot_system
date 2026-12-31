# Start autopilot_sample (sensor_bridge.sample_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_sample.ps1 [-Config <path>]
#        [-Vehicle M18|logi|s31a] [-Clip <name>] [-Fps 5]
param([string]$Config = '', [string]$Vehicle = '', [string]$Clip = '', [double]$Fps = 5.0)
. (Join-Path $PSScriptRoot 'common.ps1')
$extra = @()
if ($Vehicle) { $extra += @('--vehicle', $Vehicle) }
if ($Clip) { $extra += @('--clip', $Clip) }
$extra += @('--fps', $Fps)
Start-ApNode -Name 'sample' -Module 'sensor_bridge.sample_node' -Config $Config -Extra $extra
