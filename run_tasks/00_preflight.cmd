@echo off
chcp 65001 >nul
title PCB formal rerun - 00_preflight
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "00_preflight"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 00_preflight finished with exit code %RC%
pause
exit /b %RC%
