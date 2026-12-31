# Load ROS 2, phone_msgs and autopilot_system into the current PowerShell session.
# Usage: . .\env\setup_env.ps1
$ErrorActionPreference = 'Stop'
$ros2Dir = if ($env:AP_ROS2_PREFIX) { $env:AP_ROS2_PREFIX } else { 'C:\dev\ros2_lyrical' }
$root = Split-Path -Parent $PSScriptRoot
if (Test-Path (Join-Path $root 'private\scripts\env_private.ps1')) { . (Join-Path $root 'private\scripts\env_private.ps1') }
$apPy = if ($env:AP_PYTHON) { $env:AP_PYTHON } else {
    Join-Path $env:USERPROFILE 'miniconda3\envs\py312\python.exe'
}
if (-not (Test-Path -LiteralPath $apPy -PathType Leaf)) { throw "Python interpreter not found: $apPy (set AP_PYTHON)" }
if (-not (Test-Path -LiteralPath "$ros2Dir\local_setup.ps1" -PathType Leaf)) {
    throw "ROS 2 setup not found: $ros2Dir (set AP_ROS2_PREFIX)"
}
$apPy = (Resolve-Path -LiteralPath $apPy).Path
$ros2Dir = (Resolve-Path -LiteralPath $ros2Dir).Path
$env:AP_ROS2_PREFIX = $ros2Dir
# local_setup.ps1 runs _local_setup_util_ps1.py with this interpreter.
$env:COLCON_PYTHON_EXECUTABLE = $apPy
$env:CONDA_PREFIX = Split-Path -Parent $apPy
$sysPath = ($env:PATH -split ';' | Where-Object { $_ -and $_ -notmatch 'miniconda|ros2_lyrical' }) -join ';'
$extra = @("$ros2Dir\bin", "$root\logs\rosdeps") | Where-Object { Test-Path $_ }
$env:PATH = (($extra + @($sysPath)) -join ';')
. "$ros2Dir\local_setup.ps1"

$phoneSite = if ($env:AP_PHONE_MSGS_SITE) { $env:AP_PHONE_MSGS_SITE } elseif ($env:AP_PHONE_APP_DIR) {
    Join-Path $env:AP_PHONE_APP_DIR 'ros2_ws\install\phone_msgs\lib\site-packages'
} else {
    Join-Path (Split-Path -Parent $root) 'phone_bridge\ros2_ws\install\phone_msgs\lib\site-packages'
}
if (-not (Test-Path $phoneSite)) { throw "phone_msgs workspace not built: $phoneSite" }
$phoneSite = (Resolve-Path -LiteralPath $phoneSite).Path
$env:AP_PHONE_MSGS_SITE = $phoneSite

$apSite = Join-Path $root 'install\autopilot_msgs\lib\site-packages'
if (-not (Test-Path $apSite)) { throw "autopilot_msgs not built: $apSite (run tools\build.ps1 -Packages autopilot_msgs)" }
$apBin = Join-Path $root 'install\autopilot_msgs\bin'
if (Test-Path $apBin) { $env:PATH = "$apBin;$env:PATH" }

# Nodes run on the py312 interpreter (torch, cv2, ultralytics); rclpy comes from the
# ROS 2 prefix's site-packages (bootstrap.py appends it), so the two environments must
# not be mixed by PATH order.
$env:AP_PYTHON = $apPy
$env:AP_ROOT = $root
# Python nodes are run from source: python -m autopilot_nodes.<module>
$env:PYTHONPATH = "$root;$root\src;$apSite;$phoneSite;$ros2Dir\Lib\site-packages;$root\logs\rospy;$env:PYTHONPATH"
# The bridge and the nodes must use the same RMW. The default rmw_zenoh_cpp needs a router
# and delivers nothing between processes without one; rmw_fastrtps_cpp works out of the box.
$env:RMW_IMPLEMENTATION = 'rmw_fastrtps_cpp'
# Keep rclpy log files inside the project; the default %USERPROFILE%\.ros\log is not always writable.
$env:ROS_LOG_DIR = Join-Path $root 'logs\ros'
New-Item -ItemType Directory -Force -Path $env:ROS_LOG_DIR | Out-Null
# rclpy writes INFO/WARN logs to stderr by default, so a healthy node fills logs\<node>_err.txt.
# Send the console stream to stdout (unbuffered) so *_err.txt only carries real Python errors.
$env:RCUTILS_LOGGING_USE_STDOUT = '1'
$env:RCUTILS_LOGGING_BUFFERED_STREAM = '0'
