@echo off
chcp 65001 >nul
title PCB formal rerun - 05_train_E2
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "05_train_E2"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 05_train_E2 finished with exit code %RC%
pause
exit /b %RC%
