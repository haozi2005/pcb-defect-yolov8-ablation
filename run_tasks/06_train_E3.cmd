@echo off
chcp 65001 >nul
title PCB formal rerun - 06_train_E3
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "06_train_E3"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 06_train_E3 finished with exit code %RC%
pause
exit /b %RC%
