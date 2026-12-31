# Entry point: delegate to the local extension when present, otherwise use the public launcher.
$root = Split-Path -Parent $PSScriptRoot
$ext = Join-Path $root 'private\scripts\start_all.ps1'
if (Test-Path $ext) { & $ext @args; exit $LASTEXITCODE }
& (Join-Path $PSScriptRoot 'start_all_public.ps1') @args
exit $LASTEXITCODE
