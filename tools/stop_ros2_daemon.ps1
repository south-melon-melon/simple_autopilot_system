# Stop the ros2cli daemon spawned by ros2 CLI queries.
# Usage: powershell -ExecutionPolicy Bypass -File tools\stop_ros2_daemon.ps1
$ErrorActionPreference = 'Stop'
$ros2Dir = 'C:\dev\ros2_lyrical'
if (Test-Path "$ros2Dir\local_setup.ps1") {
    . "$ros2Dir\local_setup.ps1"
    & "$ros2Dir\Scripts\ros2.exe" daemon stop 2>&1 | Out-Null
}
$procs = @(Get-CimInstance Win32_Process |
    Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match '--name ros2-daemon' })
foreach ($p in $procs) {
    Stop-Process -Id $p.ProcessId -Force
    Write-Host ("stopped ros2-daemon pid={0}" -f $p.ProcessId)
}
if ($procs.Count -eq 0) { Write-Host 'ros2-daemon not running' }
