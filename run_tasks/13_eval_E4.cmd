@echo off
chcp 65001 >nul
title PCB formal rerun - 13_eval_E4
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "13_eval_E4"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 13_eval_E4 finished with exit code %RC%
pause
exit /b %RC%
