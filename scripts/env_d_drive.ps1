# EV Tariff Optimization - Remastered
#
# Points every temp folder and tool cache at D:\DEV_CACHE for the CURRENT
# PowerShell process only. It never writes to the registry or to the User or
# Machine environment.
#
# Usage (note the leading dot, which loads the variables into this shell):
#   . .\scripts\env_d_drive.ps1
#   . .\scripts\env_d_drive.ps1 -Quiet

param(
    [string]$CacheRoot = 'D:\DEV_CACHE',
    [switch]$Quiet
)

if ($CacheRoot -notmatch '^[D-Zd-z]:\\') {
    throw "CacheRoot must be on a data drive, not on C: (got '$CacheRoot')."
}

$evTariffCacheDirs = [ordered]@{
    TEMP                  = 'tmp'
    TMP                   = 'tmp'
    TMPDIR                = 'tmp'
    PIP_CACHE_DIR         = 'pip'
    UV_CACHE_DIR          = 'uv'
    UV_PYTHON_INSTALL_DIR = 'uv-python'
    UV_TOOL_DIR           = 'uv-tools'
    CONDA_PKGS_DIRS       = 'conda-pkgs'
    MPLCONFIGDIR          = 'matplotlib'
    RUFF_CACHE_DIR        = 'ruff'
    MYPY_CACHE_DIR        = 'mypy'
    PYTHONPYCACHEPREFIX   = 'pycache'
    JOBLIB_TEMP_FOLDER    = 'joblib'
    TORCH_HOME            = 'torch'
    HF_HOME               = 'hf'
    XDG_CACHE_HOME        = 'xdg'   # the GitHub CLI keeps downloaded CI logs here
}

foreach ($entry in $evTariffCacheDirs.GetEnumerator()) {
    $dir = Join-Path $CacheRoot $entry.Value
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    Set-Item -Path "Env:$($entry.Key)" -Value $dir
}

# pytest has no cache variable of its own, so its folder is passed as an option.
$pytestCache = Join-Path $CacheRoot 'pytest'
if (-not (Test-Path -LiteralPath $pytestCache)) {
    New-Item -ItemType Directory -Path $pytestCache -Force | Out-Null
}
$env:PYTEST_ADDOPTS = "-o cache_dir=$($pytestCache -replace '\\', '/')"

# uv must use the interpreter we give it and never download its own.
$env:UV_PYTHON_PREFERENCE = 'only-system'
$env:UV_PYTHON_DOWNLOADS = 'never'
$env:UV_LINK_MODE = 'hardlink'

# Keep packages from the per-user site folder on C: out of every environment,
# and make UTF-8 the default for all file access.
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'

if (-not $Quiet) {
    Write-Output "OK: temp and caches point to $CacheRoot (this PowerShell process only)"
    foreach ($name in $evTariffCacheDirs.Keys) {
        Write-Output ("  {0,-22} {1}" -f $name, (Get-Item -Path "Env:$name").Value)
    }
}
