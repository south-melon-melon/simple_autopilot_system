# Shared launcher for single-node scripts under tools\nodes\.
# Dot-source env\setup_env.ps1 only once per process; start_all.ps1 loads it first.
# Vehicle profile is not a per-node option: every node of a run must use the same one, so it is
# passed by the environment variable AP_PROFILE (set by start_all.ps1 or the Web HMI), which
# the child process inherits here.
$ErrorActionPreference = 'Stop'
$nodesDir = $PSScriptRoot
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if ($env:AP_ROOT -ne $root -or -not $env:PYTHONPATH) {
    . (Join-Path $root 'env\setup_env.ps1')
}
$logDir = Join-Path $root 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$pidFile = Join-Path $logDir 'pids.json'

function Add-ApPid($name, $pidValue) {
    $items = @()
    if (Test-Path $pidFile) {
        try {
            $old = Get-Content $pidFile -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
            if ($old) { $items = @($old) }
        } catch {
            $items = @()
        }
    }
    $items = @($items | Where-Object { $_.name -ne $name })
    $items += [pscustomobject]@{ name = $name; pid = [int]$pidValue }
    $items | ConvertTo-Json -Depth 3 | Set-Content -Path $pidFile -Encoding UTF8
}

function Start-ApNode($name, $module, $extra = @(), $config = '') {
    $nodeArgs = @('-m', ('autopilot_nodes.' + $module))
    if ($config) {
        $configPath = (Resolve-Path -LiteralPath $config).Path
        $nodeArgs += @('--config', ('"' + $configPath + '"'))
    }
    $nodeArgs += $extra
    $p = Start-Process -FilePath $env:AP_PYTHON -ArgumentList $nodeArgs `
        -WorkingDirectory $root -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDir ($name + '_out.txt')) `
        -RedirectStandardError (Join-Path $logDir ($name + '_err.txt'))
    Add-ApPid $name $p.Id
    Write-Host ("started {0} pid={1}" -f $name, $p.Id)
}

function Start-ApBridge {
    $appDir = if ($env:AP_PHONE_APP_DIR) { $env:AP_PHONE_APP_DIR } else { Join-Path (Split-Path -Parent $root) 'phone_bridge' }
    $p = Start-Process -FilePath 'powershell' `
        -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $appDir 'tools\start_ros2.ps1') `
        -WorkingDirectory $appDir -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDir 'bridge_out.txt') `
        -RedirectStandardError (Join-Path $logDir 'bridge_err.txt')
    Add-ApPid 'bridge' $p.Id
    Write-Host ("started bridge pid={0}" -f $p.Id)
}

function Start-ApReplay($dir, [switch]$Loop) {
    $replayArgs = @((Join-Path $root 'tools\replay_phone.py'), '--dir', $dir)
    if ($Loop) { $replayArgs += '--loop' }
    $p = Start-Process -FilePath $env:AP_PYTHON -ArgumentList $replayArgs `
        -WorkingDirectory $root -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDir 'replay_out.txt') `
        -RedirectStandardError (Join-Path $logDir 'replay_err.txt')
    Add-ApPid 'replay' $p.Id
    Write-Host ("started replay pid={0}" -f $p.Id)
}

function Start-ApPrivateNode($name, $module, $extra = @(), $config = '') {
    $nodeArgs = @('-m', $module)
    if ($config) {
        $configPath = (Resolve-Path -LiteralPath $config).Path
        $nodeArgs += @('--config', ('"' + $configPath + '"'))
    }
    $nodeArgs += $extra
    $p = Start-Process -FilePath $env:AP_PYTHON -ArgumentList $nodeArgs `
        -WorkingDirectory $root -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDir ($name + '_out.txt')) `
        -RedirectStandardError (Join-Path $logDir ($name + '_err.txt'))
    Add-ApPid $name $p.Id
    Write-Host ("started {0} pid={1}" -f $name, $p.Id)
}

function Invoke-NodeScript($name, $params = @{}) {
    $script = Join-Path $nodesDir ('start_' + $name + '.ps1')
    if (-not (Test-Path $script)) { throw "node script not found: $script" }
    if ($params.Count -gt 0) { & $script @params }
    else { & $script }
}
