@echo off
cd /d "%~dp0.."
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo === Tao moi truong Python cho fraud-stream ===

where python >nul 2>nul || (echo [LOI] Chua cai Python 3.11/3.12 & pause & exit /b 1)

if not exist ".venv" python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

if not exist "external\fraud-detection-handbook" (
  git clone https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook external\fraud-detection-handbook
)

echo.
echo === Chay test ===
pytest
echo.
powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1
pause
