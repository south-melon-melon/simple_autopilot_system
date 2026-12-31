# Start the autopilot system nodes in dependency order by calling the single-node
# scripts under tools\nodes\. Each node can also be started on its own.
# Usage:
#   powershell -ExecutionPolicy Bypass -File tools\start_all.ps1 [-Bridge] [-Replay <dir>] [-Loop] [-NoViz] [-NoVehicle]
#   powershell -ExecutionPolicy Bypass -File tools\start_all.ps1 -CameraSource phone -Bridge
#   powershell -ExecutionPolicy Bypass -File tools\start_all.ps1 -CameraSource yipai -CameraTopic <topic> -CameraCalib <path>
#   powershell -ExecutionPolicy Bypass -File tools\start_all.ps1 -Sample M18 [-SampleClip <name>] [-SampleFps 5] [-Panels <dir>]
param(
    [switch]$Bridge,
    [string]$Replay = '',
    [switch]$Loop,
    [switch]$NoViz,
    [switch]$Viz,
    [switch]$NoVehicle,
    [string]$Sample = '',
    [string]$SampleClip = '',
    [double]$SampleFps = 5.0,
    [string]$Panels = '',
    [string]$Config = '',
    [string]$Profile = '__auto__',
    [int]$PerceptionWait = 15,
    [ValidateSet('legacy', 'phone', 'yipai')]
    [string]$CameraSource,
    [string]$CameraTopic = '',
    [string]$CameraCalib = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $root 'env\setup_env.ps1')
$logDir = Join-Path $root 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$pidFile = Join-Path $logDir 'pids.json'
if (Test-Path $pidFile) { Remove-Item $pidFile -Force }
. (Join-Path $PSScriptRoot 'nodes\common.ps1')

function Call-Node($name, $params = @{}) {
    $p = @{}
    if ($Config) { $p['Config'] = $Config }
    foreach ($k in $params.Keys) { $p[$k] = $params[$k] }
    if ($name -eq 'viz') {
        & (Join-Path $root 'start_hmi.ps1') @p
    } else {
        Invoke-NodeScript -name $name -params $p
    }
}

function Set-VehicleProfile([string]$name) {
    if ($name -eq '__auto__') { return }
    if (-not $name) {
        Remove-Item Env:AP_PROFILE -ErrorAction SilentlyContinue
        Write-Host 'vehicle profile: (none, config\system.yaml only)'
        return
    }
    $path = Join-Path $root ('config\vehicles\' + $name + '.yaml')
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        $avail = @(Get-ChildItem -LiteralPath (Join-Path $root 'config\vehicles') -Filter *.yaml -ErrorAction SilentlyContinue |
            ForEach-Object { $_.BaseName }) -join ', '
        throw "vehicle profile not found: $name (config\vehicles, available: $avail)"
    }
    $env:AP_PROFILE = $name
    Write-Host ("vehicle profile: {0} ({1})" -f $name, $path)
}

if ($Sample) {
    $env:AP_DATA_SOURCE = 'sample'
    $env:AP_SAMPLE_VEHICLE = $Sample
    $env:AP_SAMPLE_FPS = [string]$SampleFps
    $sampleProfile = $(if ($Profile -ne '__auto__') { $Profile } else { $Sample.ToLower() })
    Set-VehicleProfile $sampleProfile
    if ($SampleClip) { $env:AP_SAMPLE_CLIP = $SampleClip }
    else { Remove-Item Env:AP_SAMPLE_CLIP -ErrorAction SilentlyContinue }
    Call-Node 'ego'
    Call-Node 'perception'
    if ($PerceptionWait -gt 0) { Start-Sleep -Seconds $PerceptionWait }
    Call-Node 'world_model'
    Call-Node 'prediction'
    Call-Node 'diagnostics'
    Call-Node 'plan'
    Call-Node 'control'
    if (-not $NoViz) { Call-Node 'viz' }
    if ($Panels) { Call-Node 'panel' @{ Out = $Panels; Label = $Sample } }
    $sp = @{ Vehicle = $Sample; Fps = $SampleFps }
    if ($SampleClip) { $sp['Clip'] = $SampleClip }
    Call-Node 'sample' $sp
} else {
    Set-VehicleProfile ($(if ($Profile -ne '__auto__') { $Profile } else { '' }))
    if ($CameraSource) { $env:AP_CAMERA_SOURCE = $CameraSource }
    if ($CameraTopic) { $env:AP_CAMERA_TOPIC = $CameraTopic }
    if ($CameraCalib) { $env:AP_CAMERA_CALIB = (Resolve-Path -LiteralPath $CameraCalib).Path }
    $cameraArgs = @()
    if ($Config) { $cameraArgs = @('--config', (Resolve-Path -LiteralPath $Config).Path) }
    $cameraMode = & $env:AP_PYTHON -c 'from autopilot_nodes.common import config; args, _ = config.parse_args(); cfg = config.load_config(args.config); print(config.camera_source(cfg))' @cameraArgs
    if ($LASTEXITCODE -ne 0) { throw 'Could not load the camera input configuration.' }
    $env:AP_CAMERA_SOURCE = $cameraMode
    if ($Bridge) { & (Join-Path $PSScriptRoot 'nodes\start_bridge.ps1') }
    if ($Replay) {
        $rp = @{ Dir = $Replay }
        if ($Loop) { $rp['Loop'] = $true }
        & (Join-Path $PSScriptRoot 'nodes\start_replay.ps1') @rp
    }
    if ($cameraMode -eq 'legacy') { Call-Node 'camera' }
    Call-Node 'ego'
    Call-Node 'perception'
    if ($PerceptionWait -gt 0) { Start-Sleep -Seconds $PerceptionWait }
    Call-Node 'world_model'
    Call-Node 'prediction'
    Call-Node 'diagnostics'
    Call-Node 'plan'
    Call-Node 'control'
    if (-not $NoVehicle) { Call-Node 'vehicle_mock' }
    if (-not $NoViz) { Call-Node 'viz' }
}

Write-Host ("logs in {0}" -f $logDir)
if (-not $NoViz) {
    Write-Host "web HMI: http://127.0.0.1:8766/   Foxglove WS: ws://127.0.0.1:8766/  (port is viz.port in config\system.yaml)"
}
