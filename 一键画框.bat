@echo off
cd /d "d:\myapp"
call .venv\Scripts\activate.bat
python tools/region_selector.py
pause
