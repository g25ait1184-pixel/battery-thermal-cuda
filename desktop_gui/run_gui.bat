@echo off
cd /d "%~dp0.."
py -3 -m pip install -r desktop_gui\requirements-gui.txt
if errorlevel 1 pause & exit /b 1
py -3 desktop_gui\app.py
pause
