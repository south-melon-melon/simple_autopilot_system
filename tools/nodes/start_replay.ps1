# Start phone recording replay (tools\replay_phone.py).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_replay.ps1 -Dir <dir> [-Loop] [-WaitSeconds 2]
param([string]$Dir, [switch]$Loop, [int]$WaitSeconds = 2)
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApReplay -Dir $Dir -Loop:$Loop | Out-Null
if ($WaitSeconds -gt 0) { Start-Sleep -Seconds $WaitSeconds }
