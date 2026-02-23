@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo 正在启动斗地主自动化控制台...

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

python ui/app.py

if %errorlevel% neq 0 (
    echo 程序异常退出，请检查日志。
    pause
)
