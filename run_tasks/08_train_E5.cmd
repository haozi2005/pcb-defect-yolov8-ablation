@echo off
chcp 65001 >nul
title PCB formal rerun - 08_train_E5
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "08_train_E5"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 08_train_E5 finished with exit code %RC%
pause
exit /b %RC%
