@echo off
chcp 65001 >nul
title PCB formal rerun - 16_build_formal_assets
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "16_build_formal_assets"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] task 16_build_formal_assets finished with exit code %RC%
pause
exit /b %RC%
