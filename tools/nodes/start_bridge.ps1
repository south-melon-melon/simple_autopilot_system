# Start the phone bridge ($env:AP_PHONE_APP_DIR\tools\start_ros2.ps1).
# Usage: powershell -ExecutionPolicy Bypass -File tools\nodes\start_bridge.ps1 [-WaitSeconds 10]
param([int]$WaitSeconds = 10)
. (Join-Path $PSScriptRoot 'common.ps1')
Start-ApBridge | Out-Null
if ($WaitSeconds -gt 0) { Start-Sleep -Seconds $WaitSeconds }
