# Stop the processes started by tools\start_all.ps1.
# Usage: powershell -ExecutionPolicy Bypass -File tools\stop_all.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root 'logs\pids.json'
if (Test-Path $pidFile) {
    foreach ($e in (Get-Content $pidFile -Raw | ConvertFrom-Json)) {
        if (Get-Process -Id $e.pid -ErrorAction SilentlyContinue) {
            Stop-Process -Id $e.pid -Force
            Write-Host ("stopped {0} pid={1}" -f $e.name, $e.pid)
        }
    }
    Remove-Item $pidFile -Force
}
# Stop all python.exe nodes by module path in the command line, never by hardcoded PID
# (PID changes at every launch).
Get-CimInstance Win32_Process |
    Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'autopilot_nodes\.|ros2_bridge\.py|replay_phone\.py' } |
    ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force
        Write-Host ("stopped python pid={0}" -f $_.ProcessId)
    }
