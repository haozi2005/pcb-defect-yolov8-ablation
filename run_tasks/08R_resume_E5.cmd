@echo off
chcp 65001 >nul
title PCB formal rerun - RESUME E5 from last.pt
echo Resume E5 from its native checkpoint: optimizer + EMA + scaler + epoch state.
echo Keep this window visible and in foreground. Do NOT run 08_train_E5.cmd again.
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_task.ps1" -Task "08R_resume_E5"
set "RC=%ERRORLEVEL%"
echo.
echo [launcher] resume task finished with exit code %RC%
pause
exit /b %RC%
