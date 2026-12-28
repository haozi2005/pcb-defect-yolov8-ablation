@echo off
chcp 65001 >nul
title PCB formal rerun - 02_make_splits
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "02_make_splits"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 02_make_splits finished with exit code %RC%
pause
exit /b %RC%
