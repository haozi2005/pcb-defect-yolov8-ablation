@echo off
chcp 65001 >nul
title PCB formal rerun - 04_train_E1
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "04_train_E1"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 04_train_E1 finished with exit code %RC%
pause
exit /b %RC%
