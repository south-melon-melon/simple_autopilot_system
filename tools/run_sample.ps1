# Run the autopilot system on one of the three sample datasets (M18 / logi / s31a) and save
# visualization panels like experiment Z: front image with 3D boxes and lane lines, plus a BEV
# grid with drivable area, obstacles and lane lines.
# Usage: powershell -ExecutionPolicy Bypass -File tools\run_sample.ps1 [-Vehicle M18|logi|s31a]
#        [-Clip <name>] [-Seconds 20] [-Fps 5] [-NoViz] [-Video]
# viz (web HMI + Foxglove on one port) is started by default; -NoViz skips it.
# Panels are written to output\panels\<Vehicle>_<timestamp>\panel_NNNN.jpg.
# Perception loads three models first (about 40-55 s); the script waits for the first panel,
# then records for -Seconds. -Video assembles panel.mp4 from the saved JPG after stopping.
param(
    [string]$Vehicle = 'M18',
    [string]$Clip = '',
    [int]$Seconds = 20,
    [double]$Fps = 5.0,
    [int]$LoadTimeout = 180,
    [switch]$NoViz,
    [switch]$Video
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$outDir = Join-Path $root ("output\panels\{0}_{1}" -f $Vehicle, $stamp)
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$startParams = @{
    Sample    = $Vehicle
    SampleFps = $Fps
    Panels    = $outDir
}
if ($Clip) { $startParams['SampleClip'] = $Clip }
if ($NoViz) { $startParams['NoViz'] = $true }
& (Join-Path $PSScriptRoot 'start_all.ps1') @startParams

$waited = 0
while ($waited -lt $LoadTimeout) {
    $first = @(Get-ChildItem $outDir -Filter *.jpg -ErrorAction SilentlyContinue).Count
    if ($first -gt 0) { break }
    Start-Sleep -Seconds 1
    $waited += 1
}
if ($waited -ge $LoadTimeout) {
    Write-Host ("no panel appeared within {0} s" -f $LoadTimeout)
}
Write-Host ("first panel after {0} s, recording {1} s" -f $waited, $Seconds)
Start-Sleep -Seconds $Seconds
& (Join-Path $PSScriptRoot 'stop_all.ps1')

$n = @(Get-ChildItem $outDir -Filter *.jpg -ErrorAction SilentlyContinue).Count
if ($Video -and $n -gt 0) {
    $py = if ($env:AP_PYTHON) { $env:AP_PYTHON } else { Join-Path $env:USERPROFILE 'miniconda3\envs\py312\python.exe' }
    & $py (Join-Path $PSScriptRoot 'make_video.py') $outDir
}
$mp4 = Join-Path $outDir 'panel.mp4'
if (Test-Path $mp4) {
    Write-Host ("panels: {0} ({1} jpg, panel.mp4 {2} bytes)" -f $outDir, $n, (Get-Item $mp4).Length)
} else {
    Write-Host ("panels: {0} ({1} jpg)" -f $outDir, $n)
}
