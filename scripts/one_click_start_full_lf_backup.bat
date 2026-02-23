@echo off
chcp 65001 > nul
setlocal

set "ROOT=D:\myapp"
set "KEEP_OPEN=1"
if defined SKIP_PAUSE set "KEEP_OPEN=0"

if not exist "%ROOT%\config.json" (
    echo [ERROR] 未找到项目目录: %ROOT%
    echo [INFO] 请确认项目位于 D:\myapp
    if "%KEEP_OPEN%"=="1" pause
    exit /b 1
)

cd /d "%ROOT%"
echo [INFO] 项目目录: %CD%
echo [INFO] 正在一键启动: 后端 + UI
if not exist "%ROOT%\run_backend.bat" (
    echo [ERROR] 缺少文件: %ROOT%\run_backend.bat
    if "%KEEP_OPEN%"=="1" pause
    exit /b 1
)
if not exist "%ROOT%\run_ui.bat" (
    echo [ERROR] 缺少文件: %ROOT%\run_ui.bat
    if "%KEEP_OPEN%"=="1" pause
    exit /b 1
)

echo [INFO] 启动后端窗口...
start "PerfectDou Backend" cmd.exe /k "cd /d \"%ROOT%\" && call \"%ROOT%\run_backend.bat\""

timeout /t 2 /nobreak > nul

echo [INFO] 启动UI窗口...
start "DouDiZhu UI" cmd.exe /k "cd /d \"%ROOT%\" && call \"%ROOT%\run_ui.bat\""

echo [OK] 已发起启动，请查看新打开的两个窗口。
echo [INFO] 如果没有弹出窗口，请手动双击:
echo        %ROOT%\run_backend.bat
echo        %ROOT%\run_ui.bat
if "%KEEP_OPEN%"=="1" pause
exit /b 0
