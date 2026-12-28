@echo off
chcp 65001 >nul
title PCB formal rerun status
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0show_status.ps1"
pause
