@echo off
chcp 65001 >nul
title PCB formal rerun - 09_eval_E0
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "09_eval_E0"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 09_eval_E0 finished with exit code %RC%
pause
exit /b %RC%
