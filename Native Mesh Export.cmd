@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\pythonw.exe" -m tactile_atlas.mesh_export_app
