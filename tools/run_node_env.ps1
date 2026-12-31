# Launch one autopilot node in the current console with env\setup_env.ps1 loaded.
# Usage: powershell -ExecutionPolicy Bypass -File tools\run_node_env.ps1 <module> [args...]
# Example: tools\run_node_env.ps1 vehicle_interface.vehicle_mock_node
param([Parameter(Mandatory=$true)][string]$Module, [Parameter(ValueFromRemainingArguments=$true)][string[]]$NodeArgs)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $root 'env\setup_env.ps1')
& $env:AP_PYTHON -m ("autopilot_nodes." + $Module) @NodeArgs
