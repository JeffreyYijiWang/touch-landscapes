param([ValidateSet('TactileAtlas','TactileAtlasScan')][string]$AppName = 'TactileAtlas')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
& '.venv/Scripts/python.exe' -m pip install -e '.[dev]'
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
$buildPath = $env:PATH
try {
    # Other applications (e.g. Poppler) may expose an incompatible icuuc.dll on PATH.
    # Let dependency analysis resolve Windows ICU from System32, not those tools.
    $env:PATH = "$env:WINDIR\System32;$env:WINDIR"
    & '.venv/Scripts/python.exe' -m PyInstaller --clean --noconfirm --windowed --name $AppName --add-data 'vendor;vendor' --add-data 'LICENSE;.' --collect-all PySide6.QtWebEngineCore run_desktop.py
}
finally {
    $env:PATH = $buildPath
}
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
New-Item -ItemType Directory -Force -Path "dist/$AppName/source/tactile_atlas" | Out-Null
Get-ChildItem -LiteralPath 'tactile_atlas' -Filter '*.py' | Copy-Item -Destination "dist/$AppName/source/tactile_atlas"
Copy-Item -LiteralPath 'README.md','THIRD_PARTY_NOTICES.md','LICENSE' -Destination "dist/$AppName"
New-Item -ItemType Directory -Force -Path "dist/$AppName/docs" | Out-Null
Copy-Item -LiteralPath 'docs/morph-windows.md','docs/scan-workflow.md' -Destination "dist/$AppName/docs"
Copy-Item -LiteralPath 'pyproject.toml','run_desktop.py' -Destination "dist/$AppName/source"
Write-Output "Application: dist/$AppName/$AppName.exe (keep the entire folder together)"
