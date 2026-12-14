param([switch]$MotionOnly)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    python -m venv .venv
    & '.venv/Scripts/python.exe' -m pip install -e .
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
}
if ($MotionOnly) {
    & '.venv/Scripts/pythonw.exe' -m tactile_atlas.grid_remote --detect
} else {
    & '.venv/Scripts/pythonw.exe' -m tactile_atlas.app
}
