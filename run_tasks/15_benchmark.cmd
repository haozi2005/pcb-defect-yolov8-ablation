@echo off
chcp 65001 >nul
title PCB formal rerun - 15_benchmark
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "15_benchmark"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 15_benchmark finished with exit code %RC%
pause
exit /b %RC%
