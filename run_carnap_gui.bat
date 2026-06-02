@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" carnap_gui.py
) else (
    python carnap_gui.py
)
