@echo off
chcp 65001 > nul
set "PROJECT_DIR=%~dp0The-Project-Folder"
if "%~dp0"=="%USERPROFILE%\Desktop\" (
    set "PROJECT_DIR=d:\myapp"
) else (
    set "PROJECT_DIR=%~dp0"
)

cd /d "%PROJECT_DIR%"

:MENU
cls
echo ==========================================
echo       底牌(Dipai) 专用 CNN 训练工具
echo ==========================================
echo.
echo  1. [采集] 收集底牌样本 (按 'c' 抓拍, 'q' 退出)
echo  2. [标注] 标注样本 (按 3-9,0,J,Q,K,A,2,X,D)
echo  3. [训练] 训练模型 (生成 dipai_cnn.pth)
echo  4. 退出
echo.
set /p choice=请输入选项(1-4): 

if "%choice%"=="1" (
    python tools/train_bottom_cnn.py collect
    pause
    goto MENU
)
if "%choice%"=="2" (
    python tools/train_bottom_cnn.py label
    pause
    goto MENU
)
if "%choice%"=="3" (
    python tools/train_bottom_cnn.py train
    pause
    goto MENU
)
if "%choice%"=="4" (
    exit
)
goto MENU
