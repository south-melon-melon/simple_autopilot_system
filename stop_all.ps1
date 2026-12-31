# Stop all autopilot nodes and the Web HMI (autopilot_viz).
# Usage: powershell -ExecutionPolicy Bypass -File stop_all.ps1
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'tools\stop_all.ps1')
