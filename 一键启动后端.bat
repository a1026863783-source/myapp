@echo off
chcp 65001 > nul
title DDZ Backend One-Click Launcher

echo [INFO] Starting backend stack in WSL...

wsl.exe -e bash -lc "cd /mnt/d/myapp && ./scripts/run_all_backends_wsl.sh"

echo.
echo [INFO] Backend process exited.
pause
