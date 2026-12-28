@echo off
chcp 65001 >nul
title PCB formal rerun - 01_prepare_dataset
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "01_prepare_dataset"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 01_prepare_dataset finished with exit code %RC%
pause
exit /b %RC%
