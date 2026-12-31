# Start autopilot_panel (visualization.panel_node).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_panel.ps1 [-Config <path>] [-Out <dir>] [-Label <tag>]
param([string]$Config = '', [string]$Out = '', [string]$Label = '')
. (Join-Path $PSScriptRoot 'common.ps1')
$extra = @()
if ($Out) { $extra += @('--out', $Out) }
if ($Label) { $extra += @('--label', $Label) }
Start-ApNode -Name 'panel' -Module 'visualization.panel_node' -Config $Config -Extra $extra
