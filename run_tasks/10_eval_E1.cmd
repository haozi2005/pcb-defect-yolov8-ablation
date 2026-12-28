@echo off
chcp 65001 >nul
title PCB formal rerun - 10_eval_E1
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "10_eval_E1"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 10_eval_E1 finished with exit code %RC%
pause
exit /b %RC%
