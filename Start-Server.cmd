@echo off
rem Double-click launcher: opens the interactive menu of Start-Server.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Server.ps1" %*
pause
