@echo off
chcp 65001 > nul
echo [INFO] 正在通过 WSL 启动 PerfectDou 后端 (端口 5000)...
echo [INFO] 按 Ctrl+C 可停止后端

wsl -d Ubuntu-22.04 -- bash -c "cd /mnt/d/myapp && python3.7 backend/perfectdou_server.py --host 0.0.0.0 --port 5000"

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] 后端退出，错误码: %errorlevel%
    echo [INFO] 请确认 WSL Ubuntu-22.04 已安装且可用
    pause
)
