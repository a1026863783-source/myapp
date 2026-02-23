@echo off
setlocal

set "ROOT=D:\myapp"
set "LOG=%USERPROFILE%\Desktop\oneclick_start.log"
set "KEEP_OPEN=1"
if /I "%SKIP_PAUSE%"=="1" set "KEEP_OPEN=0"

> "%LOG%" echo ===== OneClick Start %DATE% %TIME% =====
>>"%LOG%" echo ROOT=%ROOT%

if not exist "%ROOT%\config.json" (
    echo [ERROR] Project folder not found: %ROOT%
    >>"%LOG%" echo [ERROR] Missing %ROOT%\config.json
    goto :fail
)

if not exist "%ROOT%\run_backend.bat" (
    echo [ERROR] Missing file: %ROOT%\run_backend.bat
    >>"%LOG%" echo [ERROR] Missing run_backend.bat
    goto :fail
)

if not exist "%ROOT%\run_ui.bat" (
    echo [ERROR] Missing file: %ROOT%\run_ui.bat
    >>"%LOG%" echo [ERROR] Missing run_ui.bat
    goto :fail
)

cd /d "%ROOT%"
echo [INFO] ROOT=%CD%
echo [INFO] Starting backend and UI...
>>"%LOG%" echo [INFO] Launch backend window
start "PerfectDou Backend" "%ROOT%\run_backend.bat"
if errorlevel 1 (
    >>"%LOG%" echo [WARN] Failed to create backend window
)

timeout /t 2 /nobreak >nul

>>"%LOG%" echo [INFO] Launch UI window
start "DouDiZhu UI" "%ROOT%\run_ui.bat"
if errorlevel 1 (
    >>"%LOG%" echo [WARN] Failed to create UI window
)

echo [OK] Launch command sent.
echo [INFO] Log: %LOG%
if "%KEEP_OPEN%"=="1" pause
exit /b 0

:fail
echo [INFO] Log: %LOG%
if "%KEEP_OPEN%"=="1" pause
exit /b 1
