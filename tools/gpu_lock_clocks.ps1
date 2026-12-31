param(
    [ValidateRange(300, 3105)]
    [int]$ClockMHz = 1890
)

$ErrorActionPreference = 'Stop'
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction Stop
& $nvidiaSmi.Source -lgc "$ClockMHz,$ClockMHz"
if ($LASTEXITCODE -ne 0) {
    throw "nvidia-smi failed to lock GPU clocks at ${ClockMHz} MHz (exit $LASTEXITCODE)."
}
Write-Host "Requested fixed GPU graphics clock: ${ClockMHz} MHz"
& $nvidiaSmi.Source --query-gpu=clocks.current.graphics,temperature.gpu --format=csv,noheader
