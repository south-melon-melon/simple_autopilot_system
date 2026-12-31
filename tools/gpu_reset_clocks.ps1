$ErrorActionPreference = 'Stop'
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction Stop
& $nvidiaSmi.Source -rgc
if ($LASTEXITCODE -ne 0) {
    throw "nvidia-smi failed to reset GPU clock lock (exit $LASTEXITCODE)."
}
Write-Host 'GPU graphics clock lock cleared; driver dynamic clocking restored.'
& $nvidiaSmi.Source --query-gpu=clocks.current.graphics,temperature.gpu --format=csv,noheader
