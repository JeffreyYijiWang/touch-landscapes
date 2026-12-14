@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Run launch.ps1 once to install the application dependencies.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m tactile_atlas.alignment_editor %*
