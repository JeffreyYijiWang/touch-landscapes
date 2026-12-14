@echo off
setlocal
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m tactile_atlas.touch_library_app --live
