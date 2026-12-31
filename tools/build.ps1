# Build message packages with colcon.
# Usage: powershell -ExecutionPolicy Bypass -File tools\build.ps1 [-Packages autopilot_msgs]
#        -Workspace <dir> builds another workspace (default: autopilot_system root)
param(
    [string[]]$Packages = @(),
    [string]$Workspace = '',
    [switch]$NoVs
)
$ErrorActionPreference = 'Stop'
$root = if ($Workspace) { $Workspace } else { Split-Path -Parent $PSScriptRoot }
$py = if ($env:AP_PYTHON) { $env:AP_PYTHON } else { Join-Path $env:USERPROFILE 'miniconda3\envs\py312\python.exe' }
$ros2Dir = if ($env:AP_ROS2_PREFIX) { $env:AP_ROS2_PREFIX } else { 'C:\dev\ros2_lyrical' }
$vsDir = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'

if (-not $NoVs) {
    $devShell = Join-Path $vsDir 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
    if (-not (Test-Path $devShell)) { throw "VS 2022 BuildTools not found: $devShell" }
    Import-Module $devShell
    Enter-VsDevShell -VsInstallPath $vsDir -DevCmdArguments '-arch=x64 -host_arch=x64' -SkipAutomaticLocation
}

$env:COLCON_PYTHON_EXECUTABLE = $py
$env:CONDA_PREFIX = Split-Path -Parent $py
$sysPath = ($env:PATH -split ';' | Where-Object { $_ -and $_ -notmatch 'miniconda|ros2_lyrical' }) -join ';'
$env:PATH = ((@("$ros2Dir\bin", "$ros2Dir\Scripts") + @($sysPath)) -join ';')
. "$ros2Dir\local_setup.ps1"

$msgManifest = Join-Path $root 'private\can\msg\manifest.json'
if (Test-Path $msgManifest) {
    Get-Content -LiteralPath $msgManifest -Raw | ConvertFrom-Json | ForEach-Object {
        Copy-Item -LiteralPath (Join-Path $root $_.src) -Destination (Join-Path $root $_.dst) -Force
    }
}

$appDir = if ($env:AP_PHONE_APP_DIR) { $env:AP_PHONE_APP_DIR } else { Join-Path (Split-Path -Parent $root) 'phone_bridge' }
$phoneSetup = Join-Path $appDir 'ros2_ws\install\local_setup.ps1'
if (Test-Path $phoneSetup) { . $phoneSetup }

$colcon = $py
$colconArgs = @('-c', 'from colcon_core.command import main; main()', 'build')
if ($Packages.Count -gt 0) { $colconArgs += '--packages-select'; $colconArgs += $Packages }
Push-Location $root
try {
    & $colcon @colconArgs
    if ($LASTEXITCODE -ne 0) { throw "colcon build failed, exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
